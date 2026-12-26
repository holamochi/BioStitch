import argparse
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
from torch.utils.data import DataLoader
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from biostitch.dataset import load_splits
from biostitch.metrics import compute_metrics, write_results_csv
from biostitch.models.alignment_head import DeltaClassifierHead
from biostitch.models.dna_llm import DNALLMModel
from biostitch.processing.processor import DLProcessor


def decode_generation_continuations(
    processor: DLProcessor,
    generated: torch.Tensor,
    prompt_input_ids: torch.Tensor,
    *,
    skip_special_tokens: bool = False,
) -> List[str]:

    if generated.ndim != 2 or prompt_input_ids.ndim != 2:
        raise ValueError("generated and prompt_input_ids must be rank-2 tensors")

    prompt_len = prompt_input_ids.shape[1]
    decode_ids = generated

    if generated.shape[1] >= prompt_len:
        generated_prefix = generated[:, :prompt_len]
        if torch.equal(generated_prefix.to(prompt_input_ids.device), prompt_input_ids):
            decode_ids = generated[:, prompt_len:]

    return processor.batch_decode(decode_ids, skip_special_tokens=skip_special_tokens)


def build_collate_fn(
    processor: DLProcessor,
    max_length_text: int,
    max_length_dna: int,
    assistant_start: str,
    assistant_end: str,
    return_answer: bool = False,
    for_generation: bool = False,
    stage1: bool = False,
    labels_to_idx: Optional[Dict[str, int]] = None,
):

    if stage1:
        for_generation = True
        if labels_to_idx is None:
            raise ValueError("stage1=True requires labels_to_idx")

    def _find_marker(ids: torch.Tensor, marker: torch.Tensor) -> List[int]:

        m_len, positions = len(marker), []
        for pos in range(len(ids) - m_len + 1):
            if torch.all(ids[pos : pos + m_len] == marker):
                positions.append(pos)
        return positions

    def collate(examples: List[Dict[str, Any]]) -> Dict[str, Any]:

        prompts_text = [
            processor.tokenizer.apply_chat_template(
                [m for m in ex["prompt"] if m.get("role") != "assistant"]
                if for_generation
                else ex["prompt"],
                tokenize=False,
                add_generation_prompt=for_generation,
            )
            for ex in examples
        ]

        batch_dna = [ex["dna_sequence"] for ex in examples]
        batch_dna_ref = None
        batch_dna_alt = None
        if all("dna_reference_sequence" in ex and "dna_mutated_sequence" in ex for ex in examples):
            batch_dna_ref = [ex["dna_reference_sequence"] for ex in examples]
            batch_dna_alt = [ex["dna_mutated_sequence"] for ex in examples]
        else:
            raise ValueError(
                "BioStitch DNA requires every example to "
                "contain dna_reference_sequence and dna_mutated_sequence."
            )

        batch = processor(
            text=prompts_text,
            dna_sequences=batch_dna,
            dna_ref_sequences=batch_dna_ref,
            dna_alt_sequences=batch_dna_alt,
            max_length_text=max_length_text,
            max_length_dna=max_length_dna,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )

        if return_answer:
            batch["answer"] = [ex.get("label", ex["answer"]).strip().lower() for ex in examples]
            batch["example_index"] = [ex.get("example_index", i) for i, ex in enumerate(examples)]

        if stage1:
            label_ids = []
            for ex in examples:
                label = ex["label"].strip().lower()
                if label not in labels_to_idx:
                    raise KeyError(
                        f"Unknown stage1 label {label!r}; known labels: {sorted(labels_to_idx)}"
                    )
                label_ids.append(labels_to_idx[label])
            batch["label_id"] = torch.tensor(label_ids, dtype=torch.long)
            return batch

        if for_generation:
            return batch

        labels = torch.full_like(batch["input_ids"], -100)

        start_ids = processor.tokenizer.encode(assistant_start, add_special_tokens=False)
        end_ids = processor.tokenizer.encode(assistant_end, add_special_tokens=False)
        start_t = torch.tensor(start_ids)
        end_t = torch.tensor(end_ids)
        s_len = len(start_ids)
        e_len = len(end_ids)

        for i in range(batch["input_ids"].shape[0]):
            ids = batch["input_ids"][i]
            seq_len = ids.size(0)

            starts = [p + s_len for p in _find_marker(ids, start_t)]
            ends = [p for p in _find_marker(ids, end_t)]

            for start_pos in starts:
                valid_ends = [p for p in ends if p > start_pos]
                if valid_ends:
                    end_pos = min(min(valid_ends) + e_len, seq_len)
                else:
                    end_pos = seq_len
                if start_pos < end_pos:
                    labels[i, start_pos:end_pos] = ids[start_pos:end_pos]

        labels[batch["input_ids"] == processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels

        return batch

    return collate


class DNALLMLightning(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        if isinstance(hparams, dict):
            hparams = argparse.Namespace(**hparams)

        self.save_hyperparameters(hparams)
        self.hp = hparams

        dna_fusion_mode = self.hp.dna_fusion_mode

        self.model = DNALLMModel(
            text_model_name=hparams.text_model_name,
            dna_model_name=hparams.dna_model_name,
            cross_attn_dropout=hparams.cross_attn_dropout,
            cache_dir=hparams.cache_dir,
            max_length_dna=hparams.max_length_dna,
            max_length_text=hparams.max_length_text,
            use_lora=hparams.use_lora,
            lora_r=hparams.lora_r,
            lora_alpha=hparams.lora_alpha,
            lora_dropout=hparams.lora_dropout,
            dna_model_finetune=hparams.dna_model_finetune,
            dna_model_type=getattr(hparams, "dna_model_type", "nt"),
            dna_fusion_mode=dna_fusion_mode,
            gate_init=getattr(hparams, "gate_init", 0.0),
            dna_scale_init=getattr(hparams, "dna_scale_init", 1.0),
            single_dna_source=getattr(hparams, "single_dna_source", "mid"),
        )
        self._print_cross_attn_diagnostics("init")

        if getattr(hparams, "stage", 2) == 1:
            self.model.freeze_text_only()
        else:
            self.model.unfreeze_text_lora()

        self.processor = self.model.processor
        self.assistant_start = self.model.assistant_start
        self.assistant_end = self.model.assistant_end

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.labels = None
        self.delta_classifier = None

        self._test_results: List[Dict] = []
        self._val_results: List[Dict] = []

    def _print_cross_attn_diagnostics(
        self,
        prefix: str,
        norm_stats: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        if int(os.environ.get("LOCAL_RANK", "0")) != 0:
            return
        gate_clamp = getattr(self.hp, "gate_clamp", None)
        for line in self.model.format_cross_attn_diagnostics(
            prefix,
            norm_stats=norm_stats,
            gate_clamp=gate_clamp,
        ):
            print(line, flush=True)

    def setup(self, stage: Optional[str] = None):
        if self.train_dataset is not None:
            return

        self.train_dataset, self.val_dataset, self.test_dataset, self.labels = load_splits(
            self.hp.dataset_type, self.hp.dataset_path, self.hp.truncate_dna_per_side
        )
        self.labels = [label.strip().lower() for label in self.labels]
        self.val_dataset = self.val_dataset.map(
            lambda example, idx: {"example_index": idx},
            with_indices=True,
        )
        self.test_dataset = self.test_dataset.map(
            lambda example, idx: {"example_index": idx},
            with_indices=True,
        )
        if getattr(self.hp, "stage", 2) == 1 and self.delta_classifier is None:
            text_hidden = self.model.text_hidden
            self.delta_classifier = DeltaClassifierHead(text_hidden, len(self.labels))

    def _make_collate(self, for_generation: bool = False, stage1: bool = False):
        labels_to_idx = None
        if stage1:
            labels_to_idx = {label: i for i, label in enumerate(self.labels)}
        return build_collate_fn(
            processor=self.processor,
            max_length_text=self.hp.max_length_text,
            max_length_dna=self.hp.max_length_dna,
            assistant_start=self.assistant_start,
            assistant_end=self.assistant_end,
            return_answer=for_generation,
            for_generation=for_generation,
            stage1=stage1,
            labels_to_idx=labels_to_idx,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.hp.batch_size,
            shuffle=True,
            num_workers=self.hp.num_workers,
            collate_fn=self._make_collate(
                for_generation=False,
                stage1=getattr(self.hp, "stage", 2) == 1,
            ),
        )

    def val_dataloader(self):
        generation_loader = DataLoader(
            self.val_dataset,
            batch_size=self.hp.eval_batch_size,
            shuffle=False,
            num_workers=self.hp.num_workers,
            collate_fn=self._make_collate(for_generation=True),
        )
        if getattr(self.hp, "stage", 2) == 1:
            return generation_loader
        loss_loader = DataLoader(
            self.val_dataset,
            batch_size=self.hp.eval_batch_size,
            shuffle=False,
            num_workers=self.hp.num_workers,
            collate_fn=self._make_collate(for_generation=False),
        )
        return [loss_loader, generation_loader]

    def test_dataloader(self):

        return DataLoader(
            self.test_dataset,
            batch_size=self.hp.eval_batch_size,
            shuffle=False,
            num_workers=self.hp.num_workers,
            collate_fn=self._make_collate(for_generation=True),
        )

    def training_step(self, batch: Dict[str, Any], batch_idx: int):
        if getattr(self.hp, "stage", 2) == 1:
            return self._stage1_step(batch)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            dna_tokenized=batch.get("dna_tokenized"),
            dna_ref_tokenized=batch.get("dna_ref_tokenized"),
            dna_alt_tokenized=batch.get("dna_alt_tokenized"),
            labels=batch["labels"],
        )
        loss = outputs.loss
        aux_weight = getattr(self.hp, "aux_loss_weight", 0.0)
        aux_type = getattr(self.hp, "aux_loss_type", "none")
        if aux_weight > 0 and aux_type == "ablation_margin":
            aux_loss = self._ablation_margin_loss(batch, outputs.logits)
            loss = loss + aux_weight * aux_loss
            self.log("train/aux_loss", aux_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def _stage1_step(self, batch: Dict[str, Any]):
        if self.delta_classifier is None:
            raise RuntimeError("delta_classifier is not initialized")
        feats = self.model.forward_for_stage1(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            dna_tokenized=batch.get("dna_tokenized"),
            dna_ref_tokenized=batch.get("dna_ref_tokenized"),
            dna_alt_tokenized=batch.get("dna_alt_tokenized"),
        )
        labels = batch["label_id"].to(self.device)
        losses = []
        mask = batch["attention_mask"].to(self.device).unsqueeze(-1)
        for level in self.model.fusion_levels:
            feat = feats[level]
            mask_for_feat = mask.to(device=feat.device, dtype=feat.dtype)
            denom = mask_for_feat.sum(dim=1).clamp_min(1.0)
            pooled = (feat * mask_for_feat).sum(dim=1) / denom
            logits = self.delta_classifier(pooled)
            losses.append(F.cross_entropy(logits, labels))
        loss = sum(losses) / len(losses)
        self.log("train/stage1_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("stage1_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        for level, level_loss in zip(self.model.fusion_levels, losses, strict=True):
            self.log(
                f"train/stage1_loss_{level}",
                level_loss,
                on_step=False,
                on_epoch=True,
            )
        return loss

    def _validation_loss_step(self, batch: Dict[str, Any]) -> torch.Tensor:
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            dna_tokenized=batch.get("dna_tokenized"),
            dna_ref_tokenized=batch.get("dna_ref_tokenized"),
            dna_alt_tokenized=batch.get("dna_alt_tokenized"),
            labels=batch["labels"],
        )
        loss = outputs.loss
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
            add_dataloader_idx=False,
        )
        self.log(
            "val_loss_epoch",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            add_dataloader_idx=False,
        )
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=True,
            add_dataloader_idx=False,
        )
        return loss

    def _sequence_log_probs(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:].to(logits.device)
        mask = shift_labels.ne(-100)
        safe_labels = shift_labels.masked_fill(~mask, 0)
        token_logp = (
            F.log_softmax(shift_logits, dim=-1)
            .gather(
                dim=-1,
                index=safe_labels.unsqueeze(-1),
            )
            .squeeze(-1)
        )
        token_logp = token_logp * mask.to(token_logp.dtype)
        denom = mask.sum(dim=1).clamp_min(1).to(token_logp.dtype)
        return token_logp.sum(dim=1) / denom

    def _ablation_margin_loss(self, batch: Dict[str, Any], full_logits: torch.Tensor) -> torch.Tensor:
        labels = batch["labels"].to(full_logits.device)
        log_p_full = self._sequence_log_probs(full_logits, labels)
        with torch.no_grad():
            baseline_outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                dna_tokenized=batch.get("dna_tokenized"),
                dna_ref_tokenized=batch.get("dna_ref_tokenized"),
                dna_alt_tokenized=batch.get("dna_ref_tokenized"),
                labels=None,
            )
            baseline_logits = baseline_outputs.logits
            log_p_baseline = self._sequence_log_probs(baseline_logits, labels)
        margin = getattr(self.hp, "aux_margin", 0.5)
        return F.relu(margin - (log_p_full - log_p_baseline)).mean()

    def _run_generation(self, batch: Dict[str, Any]) -> List[str]:
        greedy = self.hp.dataset_type == "kegg"
        if greedy:
            gen_kwargs = dict(do_sample=False, max_new_tokens=self.hp.max_new_tokens)
        else:
            gen_kwargs = dict(
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_new_tokens=self.hp.max_new_tokens,
            )

        input_ids = batch["input_ids"].to(self.device)
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"].to(self.device),
            dna_tokenized={
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch["dna_tokenized"].items()
            }
            if batch.get("dna_tokenized") is not None
            else None,
            dna_ref_tokenized={
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch["dna_ref_tokenized"].items()
            }
            if batch.get("dna_ref_tokenized") is not None
            else None,
            dna_alt_tokenized={
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch["dna_alt_tokenized"].items()
            }
            if batch.get("dna_alt_tokenized") is not None
            else None,
            **gen_kwargs,
        )
        return decode_generation_continuations(
            self.processor,
            generated,
            input_ids,
            skip_special_tokens=False,
        )

    def _append_generation_results(
        self,
        sink: List[Dict],
        generations: List[str],
        batch: Dict[str, Any],
    ):
        example_indices = batch.get("example_index") or list(range(len(generations)))
        for i, (gen, gt) in enumerate(zip(generations, batch["answer"], strict=True)):
            sink.append(
                {
                    "example_index": example_indices[i],
                    "gt": gt,
                    "gen": gen,
                }
            )

    def validation_step(self, batch: Dict[str, Any], batch_idx: int, dataloader_idx: int = 0):
        if getattr(self.hp, "stage", 2) == 1:
            return None
        if dataloader_idx == 0:
            return self._validation_loss_step(batch)
        generations = self._run_generation(batch)
        self._append_generation_results(self._val_results, generations, batch)

    def on_validation_epoch_start(self):
        self.model.enable_norm_stats(True)

    def on_validation_epoch_end(self):
        for level in self.model.fusion_levels:
            g = self.model.cross_attn[level].gate.detach().float().cpu()
            gate_raw = g.item()
            gate_tanh = torch.tanh(g).item()
            self.log(f"val/gate_{level}_raw", gate_raw)
            self.log(f"val/gate_{level}_tanh", gate_tanh)
            scale = self.model.cross_attn[level].dna_scale.detach().float().cpu().item()
            self.log(f"val/dna_scale_{level}", scale)
        norm_stats = self.model.get_norm_stats()
        for level in self.model.fusion_levels:
            stats = norm_stats.get(level)
            if stats is None:
                continue
            hidden_norm = stats["hidden_norm"]
            variant_ctx_norm = stats["variant_ctx_norm"]
            influence_ratio = stats["influence_ratio"]
            self.log(f"val/hidden_norm_{level}", hidden_norm)
            self.log(f"val/variant_ctx_norm_{level}", variant_ctx_norm)
            self.log(f"val/influence_ratio_{level}", influence_ratio)
        self.model.enable_norm_stats(False)
        self.model.reset_norm_stats()
        if self.trainer.is_global_zero:
            self._print_cross_attn_diagnostics(
                f"val epoch {self.current_epoch} end",
                norm_stats=norm_stats,
            )
        self._log_metrics("val", self._val_results)
        self._val_results.clear()

    def test_step(self, batch: Dict[str, Any], batch_idx: int):
        generations = self._run_generation(batch)
        self._append_generation_results(self._test_results, generations, batch)

    def on_test_epoch_start(self):
        self.model.enable_norm_stats(True)

    def on_test_epoch_end(self):
        norm_stats = self.model.get_norm_stats()
        self.model.enable_norm_stats(False)
        self.model.reset_norm_stats()
        _, metric_results = self._log_metrics("test", self._test_results)
        if len(metric_results) != len(self.test_dataset):
            raise RuntimeError("Test predictions do not cover the complete evaluation split")
        self._write_test_results_csv(metric_results)
        if self.trainer.is_global_zero:
            self._print_cross_attn_diagnostics("test end", norm_stats=norm_stats)
        self._test_results.clear()

    def on_fit_end(self):
        if self.trainer.is_global_zero:
            self._print_cross_attn_diagnostics("fit end")

    def on_train_batch_end(self, outputs, batch, batch_idx):
        clamp = getattr(self.hp, "gate_clamp", 0.0)
        if clamp <= 0:
            return
        with torch.no_grad():
            for level in self.model.fusion_levels:
                self.model.cross_attn[level].gate.clamp_(-clamp, clamp)

    def _gather_results(self, results: List[Dict]) -> List[Dict]:
        if self.trainer.world_size > 1:
            import torch.distributed as dist

            gathered: List[List[Dict]] = [None] * self.trainer.world_size
            dist.all_gather_object(gathered, results)
            return [r for chunk in gathered for r in chunk]
        return results

    def _deduplicate_by_example_index(self, results: List[Dict]) -> List[Dict]:
        seen = set()
        deduped = []
        for result in sorted(results, key=lambda r: r.get("example_index", 0)):
            example_index = result.get("example_index")
            if example_index in seen:
                continue
            seen.add(example_index)
            deduped.append(result)
        return deduped

    def _log_metrics(self, prefix: str, results: List[Dict]):

        metric_results = self._gather_results(results)
        if prefix in ("val", "test"):
            metric_results = self._deduplicate_by_example_index(metric_results)
        if not metric_results:
            return None, []

        metrics = compute_metrics(metric_results, self.hp.dataset_type == "kegg")

        self.log(f"{prefix}/accuracy", metrics["accuracy"], prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{prefix}/precision", metrics["precision"], on_step=False, on_epoch=True)
        self.log(f"{prefix}/recall", metrics["recall"], on_step=False, on_epoch=True)
        self.log(f"{prefix}/f1", metrics["f1"], prog_bar=True, on_step=False, on_epoch=True)

        if "macro_f1" in metrics:
            for avg in ("macro", "weighted", "micro"):
                self.log(
                    f"{prefix}/{avg}_precision",
                    metrics[f"{avg}_precision"],
                    on_step=False,
                    on_epoch=True,
                )
                self.log(
                    f"{prefix}/{avg}_recall", metrics[f"{avg}_recall"], on_step=False, on_epoch=True
                )
                self.log(f"{prefix}/{avg}_f1", metrics[f"{avg}_f1"], on_step=False, on_epoch=True)

        if self.trainer.is_global_zero:
            if "macro_f1" in metrics:
                print(
                    f"\n[{prefix.upper()}] {metrics['num_classes']}-class one-vs-rest substring  "
                    f"accuracy={metrics['accuracy']:.4f}  "
                    f"(n={metrics['total']}, no_answer={metrics['no_answer']})"
                )
                print(
                    f"  Macro    : P={metrics['macro_precision']:.4f}  "
                    f"R={metrics['macro_recall']:.4f}  F1={metrics['macro_f1']:.4f}"
                )
                print(
                    f"  Weighted : P={metrics['weighted_precision']:.4f}  "
                    f"R={metrics['weighted_recall']:.4f}  F1={metrics['weighted_f1']:.4f}"
                )
                print(
                    f"  Micro    : P={metrics['micro_precision']:.4f}  "
                    f"R={metrics['micro_recall']:.4f}  F1={metrics['micro_f1']:.4f}"
                )
            else:
                print(
                    f"\n[{prefix.upper()}] accuracy={metrics['accuracy']:.4f}  "
                    f"precision={metrics['precision']:.4f}  "
                    f"recall={metrics['recall']:.4f}  "
                    f"f1={metrics['f1']:.4f}  "
                    f"(n={metrics['total']}, no_answer={metrics['no_answer']})"
                )
        return metrics, metric_results

    def _write_test_results_csv(self, metric_results: List[Dict]):
        if not self.trainer.is_global_zero or not metric_results:
            return
        output_csv = getattr(self.hp, "test_output_csv", None)
        if not output_csv:
            output_csv = os.path.join(self.hp.output_dir, "test_results.csv")

        write_results_csv(output_csv, metric_results)
        print(f"[test] per-example CSV saved to {output_csv}", flush=True)

    def configure_optimizers(self):
        fast_keywords = (
            "cross_attn",
            "dual_fusion",
            "dna_scale",
            "delta_classifier",
        )
        fast_params = []
        base_params = []
        named_params = list(self.model.named_parameters())
        if self.delta_classifier is not None:
            named_params.extend(
                (f"delta_classifier.{name}", param)
                for name, param in self.delta_classifier.named_parameters()
            )
        for name, param in named_params:
            if not param.requires_grad:
                continue
            if any(keyword in name for keyword in fast_keywords):
                fast_params.append(param)
            elif getattr(self.hp, "stage", 2) == 2:
                base_params.append(param)

        param_groups = []
        if base_params:
            param_groups.append(
                {
                    "params": base_params,
                    "lr": self.hp.lr,
                    "weight_decay": self.hp.weight_decay,
                }
            )
        if fast_params:
            param_groups.append(
                {
                    "params": fast_params,
                    "lr": self.hp.lr * getattr(self.hp, "cross_attn_lr_mult", 1.0),
                    "weight_decay": self.hp.weight_decay,
                }
            )
        if not param_groups:
            raise RuntimeError("No trainable parameters found")

        optimizer = torch.optim.AdamW(param_groups)

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(total_steps * self.hp.warmup_ratio)
        schedule_name = getattr(self.hp, "lr_schedule", "cosine")
        if schedule_name == "linear":
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        elif schedule_name == "cosine":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        else:
            raise ValueError(f"Unknown lr_schedule: {schedule_name}")
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
