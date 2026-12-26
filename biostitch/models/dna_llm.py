import contextlib
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
)

from biostitch.models.chat_templates import get_assistant_markers, get_chat_template
from biostitch.processing.processor import DLProcessor


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        text_hidden: int,
        dna_hidden: int,
        num_heads: int,
        dropout: float = 0.0,
        gate_init: float = 0.0,
        dna_scale_init: float = 1.0,
    ):
        super().__init__()
        self.q_ln = nn.LayerNorm(text_hidden)
        self.kv_ln = nn.LayerNorm(dna_hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=text_hidden,
            num_heads=num_heads,
            kdim=dna_hidden,
            vdim=dna_hidden,
            dropout=dropout,
            batch_first=True,
        )
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        self.dna_scale = nn.Parameter(torch.full((1,), float(dna_scale_init)))

    def forward(
        self,
        text_hidden: torch.Tensor,
        dna_hidden: torch.Tensor,
        dna_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.q_ln(text_hidden)
        kv = self.kv_ln(dna_hidden) * self.dna_scale
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=dna_key_padding_mask,
            need_weights=False,
        )
        return text_hidden + torch.tanh(self.gate) * attn_out

    def attend(
        self,
        text_hidden: torch.Tensor,
        dna_hidden: torch.Tensor,
        dna_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        q = self.q_ln(text_hidden)
        kv = self.kv_ln(dna_hidden) * self.dna_scale
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=dna_key_padding_mask,
            need_weights=False,
        )
        return attn_out


_FUSION_LEVELS = ("low", "mid", "high")
_FUSION_RATIOS = (0.2, 0.5, 0.8)
_EVO2_FIXED_ATTN_BLOCKS = (3, 10, 17)


def _ratio_layer_indices(num_layers: int) -> Tuple[int, int, int]:

    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    return tuple(
        max(1, min(num_layers, int(math.floor(num_layers * ratio + 0.5)))) for ratio in _FUSION_RATIOS
    )


def _fixed_evo2_block_names(num_blocks: int) -> Tuple[str, str, str]:

    if num_blocks <= max(_EVO2_FIXED_ATTN_BLOCKS):
        raise ValueError(
            f"Evo2 model exposes only {num_blocks} blocks, but fixed attention "
            f"blocks {_EVO2_FIXED_ATTN_BLOCKS} were requested."
        )
    return tuple(f"blocks.{idx}.mlp.l3" for idx in _EVO2_FIXED_ATTN_BLOCKS)


class DNALLMModel(nn.Module):
    def __init__(
        self,
        text_model_name: str,
        dna_model_name: str,
        layer_pair: Optional[Tuple[Optional[int], int]] = None,
        cross_attn_dropout: float = 0.0,
        cache_dir: Optional[str] = None,
        max_length_dna: int = 2048,
        max_length_text: int = 512,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        dna_model_finetune: bool = False,
        dna_model_type: str = "nt",
        dna_layer_name: Optional[str] = None,
        dna_fusion_mode: str = "dual_delta",
        gate_init: float = 0.0,
        dna_scale_init: float = 1.0,
        single_dna_source: str = "mid",
        device: str = "cuda",
    ):
        super().__init__()
        if single_dna_source not in _FUSION_LEVELS:
            raise ValueError(
                f"single_dna_source must be one of {_FUSION_LEVELS}, got {single_dna_source!r}"
            )
        self.single_dna_source = single_dna_source

        if dna_model_type not in ("nt", "evo2"):
            raise ValueError(f"dna_model_type must be 'nt' or 'evo2', got {dna_model_type!r}")
        if dna_fusion_mode != "dual_delta":
            raise ValueError(
                f"BioStitch DNA only supports dna_fusion_mode='dual_delta', got {dna_fusion_mode!r}."
            )
        if dna_model_type == "evo2":
            if dna_model_finetune:
                raise NotImplementedError(
                    "dna_model_finetune=True is not supported for Evo2: its "
                    "return_embeddings hook detaches the captured activation, "
                    "so DNA gradients cannot flow. Patch evo2.models.Evo2 to "
                    "remove .detach() from the hook if you really need this."
                )

        self.text_model_name = text_model_name
        self.max_length_dna = max_length_dna
        self.max_length_text = max_length_text
        self.layer_pair = tuple(layer_pair) if layer_pair is not None else None
        self.use_lora = use_lora
        self.dna_model_finetune = dna_model_finetune
        self.dna_model_type = dna_model_type
        self.dna_layer_name = dna_layer_name
        self.dna_fusion_mode = dna_fusion_mode
        self.fusion_levels = _FUSION_LEVELS

        local_rank = os.environ.get("LOCAL_RANK")
        if torch.cuda.is_available():
            if local_rank is not None:
                local_rank = int(local_rank)
                torch.cuda.set_device(local_rank)
                self.device = torch.device(f"cuda:{local_rank}")
            else:
                self.device = torch.device(device)
        else:
            self.device = torch.device("cpu")

        self.text_model = AutoModelForCausalLM.from_pretrained(
            text_model_name,
            local_files_only=True,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
        )
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            text_model_name,
            local_files_only=True,
            cache_dir=cache_dir,
        )

        self.text_tokenizer.chat_template = get_chat_template(text_model_name)
        if self.text_tokenizer.pad_token is None:
            self.text_tokenizer.pad_token = self.text_tokenizer.eos_token

        text_hidden = self.text_model.config.hidden_size
        text_num_heads = self.text_model.config.num_attention_heads
        num_text_layers = self.text_model.config.num_hidden_layers
        self.text_hidden = text_hidden

        if use_lora:
            self.text_model = prepare_model_for_kbit_training(self.text_model)

            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=self._get_lora_target_modules(),
                init_lora_weights="gaussian",
                bias="none",
            )
            self.text_model = get_peft_model(self.text_model, lora_cfg)
            self.text_model.print_trainable_parameters()

        if dna_model_type == "evo2":
            from evo2 import Evo2

            from biostitch.models.evo2_tokenizer import Evo2Tokenizer

            if torch.cuda.is_available():
                _cc = torch.cuda.get_device_capability(torch.cuda.current_device())
                if _cc < (8, 9):
                    import transformer_engine.pytorch as _te_pt

                    @contextlib.contextmanager
                    def _fp8_autocast_noop(*args, **kwargs):
                        yield

                    _te_pt.fp8_autocast = _fp8_autocast_noop

            local_path = os.environ.get("EVO2_LOCAL_PATH")
            if not local_path or not os.path.isfile(local_path):
                raise FileNotFoundError("Set EVO2_LOCAL_PATH to the local Evo2-1B base checkpoint")
            self.dna_model = Evo2(dna_model_name, local_path=local_path)

            if torch.cuda.is_available():
                self.dna_model.model.to(self.device)
                if hasattr(self.dna_model.model, "block_idx_to_device"):
                    target_device = str(self.device)
                    self.dna_model.model.block_idx_to_device = {
                        idx: target_device for idx in self.dna_model.model.block_idx_to_device
                    }

            disable_fp8_inputs = os.environ.get("EVO2_DISABLE_FP8") == "1"
            if not disable_fp8_inputs and torch.cuda.is_available():
                disable_fp8_inputs = torch.cuda.get_device_capability(self.device) < (8, 9)
            if disable_fp8_inputs:
                if hasattr(self.dna_model.model, "config"):
                    self.dna_model.model.config.use_fp8_input_projections = False
                for module in self.dna_model.model.modules():
                    if hasattr(module, "use_fp8_input_projections"):
                        module.use_fp8_input_projections = False
                    if hasattr(module, "config") and hasattr(module.config, "use_fp8_input_projections"):
                        module.config.use_fp8_input_projections = False

            self.dna_tokenizer = Evo2Tokenizer(self.dna_model.tokenizer)

            dna_config = self.dna_model.model.config
        else:
            self.dna_model = AutoModelForMaskedLM.from_pretrained(
                dna_model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.dna_tokenizer = AutoTokenizer.from_pretrained(
                dna_model_name,
                cache_dir=cache_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
            dna_config = self.dna_model.config

        if not dna_model_finetune or dna_model_type == "evo2":
            dna_module = self.dna_model.model if dna_model_type == "evo2" else self.dna_model
            for param in dna_module.parameters():
                param.requires_grad = False

        dna_hidden = dna_config.hidden_size

        self.text_layer_indices = _ratio_layer_indices(num_text_layers)

        if len(set(self.text_layer_indices)) != 3:
            raise ValueError(
                f"text_layer_indices collision: {self.text_layer_indices}; "
                f"num_text_layers={num_text_layers} is too small for the "
                f"20/50/80% layout."
            )
        if dna_model_type == "nt":
            num_dna_layers = dna_config.num_hidden_layers
            self.dna_layer_indices = _ratio_layer_indices(num_dna_layers)
            self.dna_layer_names = None
        else:
            num_evo2_blocks = len(self.dna_model.model.blocks)
            self.dna_layer_names = _fixed_evo2_block_names(num_evo2_blocks)
            self.dna_layer_indices = tuple(
                int(layer_name.split(".")[1]) for layer_name in self.dna_layer_names
            )

        self.fusion_specs = {
            level: {
                "dna": (
                    self.dna_layer_names[i]
                    if self.dna_model_type == "evo2"
                    else self.dna_layer_indices[i]
                ),
                "text": self.text_layer_indices[i],
            }
            for i, level in enumerate(self.fusion_levels)
        }

        self.cross_attn = nn.ModuleDict(
            {
                level: CrossAttentionBlock(
                    text_hidden=text_hidden,
                    dna_hidden=dna_hidden,
                    num_heads=text_num_heads,
                    dropout=cross_attn_dropout,
                    gate_init=gate_init,
                    dna_scale_init=dna_scale_init,
                )
                for level in self.fusion_levels
            }
        )

        self.dual_fusion = nn.ModuleDict(
            {
                level: nn.Sequential(
                    nn.LayerNorm(text_hidden * 3),
                    nn.Linear(text_hidden * 3, text_hidden),
                )
                for level in self.fusion_levels
            }
        )

        self._dna_ref_hidden_cache: Dict[str, torch.Tensor] = {}
        self._dna_ref_mask_cache: Optional[torch.Tensor] = None
        self._dna_alt_hidden_cache: Dict[str, torch.Tensor] = {}
        self._dna_alt_mask_cache: Optional[torch.Tensor] = None
        self._stage1_capture = False
        self._stage1_feats: Dict[str, torch.Tensor] = {}
        self._collect_norm_stats = False
        self._norm_stats: Dict[str, Dict[str, float]] = {}

        for level, text_idx in zip(self.fusion_levels, self.text_layer_indices, strict=True):
            self._install_cross_attn_hook(level, text_idx - 1)

        self.processor = DLProcessor(
            tokenizer=self.text_tokenizer,
            dna_tokenizer=self.dna_tokenizer,
        )

        self.assistant_start, self.assistant_end = get_assistant_markers(text_model_name)

    def _get_lora_target_modules(self) -> List[str]:

        seen, modules = set(), []
        for name, mod in self.text_model.named_modules():
            if isinstance(mod, nn.Linear):
                leaf = name.split(".")[-1]
                if leaf != "lm_head" and leaf not in seen:
                    modules.append(leaf)
                    seen.add(leaf)
        return modules

    def _get_text_layers(self) -> nn.ModuleList:

        base = self.text_model

        if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
            base = base.base_model.model
        if hasattr(base, "model") and hasattr(base.model, "layers"):
            return base.model.layers
        raise AttributeError(
            "Could not locate transformer layer list on the text model "
            "(expected .model.layers for Qwen3)."
        )

    def get_cross_attn_diagnostics(self) -> Dict[str, Any]:
        gates = {}
        for level in self.fusion_levels:
            block = self.cross_attn[level]
            gate_raw = block.gate.detach().float().cpu().item()
            gates[level] = {
                "gate_raw": gate_raw,
                "gate_tanh": math.tanh(gate_raw),
                "dna_scale": block.dna_scale.detach().float().cpu().item(),
            }
        return {
            "levels": list(self.fusion_levels),
            "gates": gates,
            "dna_layers": {level: self.fusion_specs[level]["dna"] for level in self.fusion_levels},
            "text_layers": {level: self.fusion_specs[level]["text"] for level in self.fusion_levels},
        }

    def format_cross_attn_diagnostics(
        self,
        prefix: str,
        norm_stats: Optional[Dict[str, Dict[str, float]]] = None,
        gate_clamp: Optional[float] = None,
    ) -> List[str]:
        diag = self.get_cross_attn_diagnostics()
        levels = diag["levels"]

        lines = [
            f"[{prefix}] route_mode=single (all text levels <- DNA-"
            f"{self.single_dna_source}; no learnable routing)",
        ]
        gate_parts = []
        for level in levels:
            gate = diag["gates"][level]
            gate_parts.append(
                f"{level}: raw={gate['gate_raw']:+.6f} "
                f"tanh/add_back_coef={gate['gate_tanh']:+.6f} "
                f"dna_scale={gate['dna_scale']:+.6f}"
            )
        clamp_text = ""
        if gate_clamp is not None and gate_clamp > 0:
            clamp_text = f" gate_clamp=[-{gate_clamp:.6g}, +{gate_clamp:.6g}]"
        lines.append(f"[{prefix}] cross_attn_add_back_gates:{clamp_text} " + "; ".join(gate_parts))

        if norm_stats:
            norm_parts = []
            for level in levels:
                stats = norm_stats.get(level)
                if not stats:
                    continue
                norm_parts.append(
                    f"{level}: hidden_norm={stats['hidden_norm']:.6f} "
                    f"variant_ctx_norm={stats['variant_ctx_norm']:.6f} "
                    f"add_back_ratio={stats['influence_ratio']:.6f}"
                )
            if norm_parts:
                lines.append(f"[{prefix}] cross_attn_add_back_norms: " + "; ".join(norm_parts))

        dna_desc = ", ".join(f"{level}={diag['dna_layers'][level]}" for level in levels)
        text_desc = ", ".join(f"{level}={diag['text_layers'][level]}" for level in levels)
        lines.append(f"[{prefix}] cross_attn_layers: dna[{dna_desc}] text[{text_desc}]")
        return lines

    def reset_norm_stats(self):
        self._norm_stats = {
            level: {
                "hidden_norm": 0.0,
                "variant_ctx_norm": 0.0,
                "influence_ratio": 0.0,
                "count": 0.0,
            }
            for level in self.fusion_levels
        }

    def enable_norm_stats(self, enabled: bool = True):
        self._collect_norm_stats = enabled
        if enabled:
            self.reset_norm_stats()

    def get_norm_stats(self) -> Dict[str, Dict[str, float]]:
        averaged = {}
        for level, stats in self._norm_stats.items():
            count = stats.get("count", 0.0)
            if count <= 0:
                continue
            averaged[level] = {
                "hidden_norm": stats["hidden_norm"] / count,
                "variant_ctx_norm": stats["variant_ctx_norm"] / count,
                "influence_ratio": stats["influence_ratio"] / count,
            }
        return averaged

    def _update_norm_stats(
        self,
        level: str,
        hidden: torch.Tensor,
        variant_ctx: torch.Tensor,
        stage_feat: torch.Tensor,
    ):
        if not self._collect_norm_stats:
            return
        with torch.no_grad():
            hidden_norm = hidden.detach().float().norm(dim=-1)
            variant_norm = variant_ctx.detach().float().norm(dim=-1)
            stage_norm = stage_feat.detach().float().norm(dim=-1)
            ratio = stage_norm / hidden_norm.clamp_min(1e-6)
            stats = self._norm_stats.setdefault(
                level,
                {
                    "hidden_norm": 0.0,
                    "variant_ctx_norm": 0.0,
                    "influence_ratio": 0.0,
                    "count": 0.0,
                },
            )
            stats["hidden_norm"] += hidden_norm.sum().item()
            stats["variant_ctx_norm"] += variant_norm.sum().item()
            stats["influence_ratio"] += ratio.sum().item()
            stats["count"] += float(hidden_norm.numel())

    def _mix_dna_hidden_for_text_level(
        self,
        hidden_cache: Dict[str, torch.Tensor],
        target_level: str,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:

        if self.single_dna_source not in hidden_cache:
            return None
        return hidden_cache[self.single_dna_source].to(dtype=dtype, device=device)

    def _install_cross_attn_hook(self, level: str, layer_idx: int):

        layers = self._get_text_layers()
        target = layers[layer_idx]
        orig_forward = target.forward

        cross_attn_ref = self.cross_attn[level]
        dual_fusion_ref = self.dual_fusion[level]
        model_ref = self

        def wrapped_forward(*args, **kwargs):
            out = orig_forward(*args, **kwargs)
            if not model_ref._dna_ref_hidden_cache or not model_ref._dna_alt_hidden_cache:
                return out

            is_tuple = isinstance(out, tuple)
            hidden = out[0] if is_tuple else out

            ref_dna_hidden = model_ref._mix_dna_hidden_for_text_level(
                model_ref._dna_ref_hidden_cache,
                level,
                dtype=hidden.dtype,
                device=hidden.device,
            )
            alt_dna_hidden = model_ref._mix_dna_hidden_for_text_level(
                model_ref._dna_alt_hidden_cache,
                level,
                dtype=hidden.dtype,
                device=hidden.device,
            )
            if ref_dna_hidden is None or alt_dna_hidden is None:
                return out

            ref_kpm = model_ref._dna_ref_mask_cache
            alt_kpm = model_ref._dna_alt_mask_cache
            if ref_kpm is not None:
                ref_kpm = ref_kpm.to(device=hidden.device)
            if alt_kpm is not None:
                alt_kpm = alt_kpm.to(device=hidden.device)

            ctx_ref = cross_attn_ref.attend(hidden, ref_dna_hidden, ref_kpm)
            ctx_alt = cross_attn_ref.attend(hidden, alt_dna_hidden, alt_kpm)
            fused = torch.cat([ctx_alt, ctx_ref, ctx_alt - ctx_ref], dim=-1)
            variant_ctx = dual_fusion_ref(fused)
            stage_feat = torch.tanh(cross_attn_ref.gate) * variant_ctx
            if model_ref._stage1_capture:
                model_ref._stage1_feats[level] = stage_feat
            model_ref._update_norm_stats(level, hidden, variant_ctx, stage_feat)
            hidden = hidden + stage_feat
            return (hidden,) + out[1:] if is_tuple else hidden

        target.forward = wrapped_forward

    def _extract_dna_hidden(
        self,
        dna_tokenized: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:

        if self.dna_model_type == "evo2":
            dna_device = next(self.dna_model.model.parameters()).device
        else:
            dna_device = next(self.dna_model.parameters()).device
        dna_tok = {
            k: v.to(dna_device) if isinstance(v, torch.Tensor) else v for k, v in dna_tokenized.items()
        }

        if self.dna_model_type == "evo2":
            input_ids = dna_tok["input_ids"]
            layer_names = list(self.dna_layer_names)
            with torch.no_grad():
                hidden_lists = {level: [] for level in self.fusion_levels}
                for i in range(input_ids.shape[0]):
                    _, embeddings = self.dna_model(
                        input_ids[i : i + 1],
                        return_embeddings=True,
                        layer_names=layer_names,
                    )
                    for level, layer_name in zip(self.fusion_levels, layer_names, strict=True):
                        hidden_lists[level].append(embeddings[layer_name])
            hidden_by_level = {
                level: torch.cat(hidden_lists[level], dim=0) for level in self.fusion_levels
            }
        else:
            ctx = contextlib.nullcontext() if self.dna_model_finetune else torch.no_grad()
            with ctx:
                outputs = self.dna_model(
                    input_ids=dna_tok["input_ids"],
                    attention_mask=dna_tok["attention_mask"],
                    output_hidden_states=True,
                )
                hidden_by_level = {
                    level: outputs.hidden_states[dna_idx]
                    for level, dna_idx in zip(self.fusion_levels, self.dna_layer_indices, strict=True)
                }

        kpm = dna_tok["attention_mask"] == 0
        return hidden_by_level, kpm

    def _set_dual_dna_cache(
        self,
        dna_ref_tokenized: Dict[str, torch.Tensor],
        dna_alt_tokenized: Dict[str, torch.Tensor],
    ):
        ref_hidden, ref_kpm = self._extract_dna_hidden(dna_ref_tokenized)
        alt_hidden, alt_kpm = self._extract_dna_hidden(dna_alt_tokenized)
        self._dna_ref_hidden_cache = ref_hidden
        self._dna_ref_mask_cache = ref_kpm
        self._dna_alt_hidden_cache = alt_hidden
        self._dna_alt_mask_cache = alt_kpm

    def _clear_dna_cache(self):
        self._dna_ref_hidden_cache = {}
        self._dna_ref_mask_cache = None
        self._dna_alt_hidden_cache = {}
        self._dna_alt_mask_cache = None

    def freeze_text_only(self):
        for param in self.text_model.parameters():
            param.requires_grad = False
        dna_module = self.dna_model.model if self.dna_model_type == "evo2" else self.dna_model
        for param in dna_module.parameters():
            param.requires_grad = False
        for module in (self.cross_attn, self.dual_fusion):
            for param in module.parameters():
                param.requires_grad = True

    def unfreeze_text_lora(self):
        if self.use_lora:
            for name, param in self.text_model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            for param in self.text_model.parameters():
                param.requires_grad = True
        dna_module = self.dna_model.model if self.dna_model_type == "evo2" else self.dna_model
        if self.dna_model_type == "evo2" or not self.dna_model_finetune:
            for param in dna_module.parameters():
                param.requires_grad = False
        else:
            for param in dna_module.parameters():
                param.requires_grad = True
        for module in (self.cross_attn, self.dual_fusion):
            for param in module.parameters():
                param.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_ref_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_alt_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):

        if dna_ref_tokenized is None or dna_alt_tokenized is None:
            raise ValueError(
                "BioStitch DNA requires dna_ref_tokenized and dna_alt_tokenized in every batch."
            )
        self._set_dual_dna_cache(dna_ref_tokenized, dna_alt_tokenized)

        try:
            return self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs,
            )
        finally:
            self._clear_dna_cache()

    def forward_for_stage1(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_ref_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_alt_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        if dna_ref_tokenized is None or dna_alt_tokenized is None:
            raise ValueError("Stage 1 requires dna_ref_tokenized and dna_alt_tokenized.")
        self._set_dual_dna_cache(dna_ref_tokenized, dna_alt_tokenized)
        self._stage1_feats = {}
        self._stage1_capture = True
        try:
            self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None,
                **kwargs,
            )
            missing = [level for level in self.fusion_levels if level not in self._stage1_feats]
            if missing:
                raise RuntimeError(f"Stage 1 did not capture levels: {missing}")
            return dict(self._stage1_feats)
        finally:
            self._stage1_capture = False
            self._stage1_feats = {}
            self._clear_dna_cache()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_ref_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        dna_alt_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        **generation_kwargs,
    ) -> torch.Tensor:
        if dna_ref_tokenized is None or dna_alt_tokenized is None:
            raise ValueError(
                "BioStitch DNA requires dna_ref_tokenized and dna_alt_tokenized in every batch."
            )
        self._set_dual_dna_cache(dna_ref_tokenized, dna_alt_tokenized)

        if "eos_token_id" not in generation_kwargs:
            ids = []
            base_eos = self.text_tokenizer.eos_token_id
            if base_eos is not None:
                ids.append(base_eos)
            asst_end_id = self.text_tokenizer.convert_tokens_to_ids(self.assistant_end)
            if (
                asst_end_id is not None
                and asst_end_id != self.text_tokenizer.unk_token_id
                and asst_end_id not in ids
            ):
                ids.append(asst_end_id)
            if ids:
                generation_kwargs["eos_token_id"] = ids
        generation_kwargs.setdefault("pad_token_id", self.text_tokenizer.pad_token_id)

        try:
            return self.text_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
        finally:
            self._clear_dna_cache()

    def summarize_cross_attn(self) -> str:
        return " | ".join(self.format_cross_attn_diagnostics("cross_attn"))
