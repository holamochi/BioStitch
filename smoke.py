import argparse
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    sys.modules["deepspeed"] = None

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import disable_progress_bars
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    BertConfig,
    BertForMaskedLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from biostitch.config import settings
from biostitch.engine import evaluate, train_stage
from biostitch.metrics import count_results, read_predictions, summarize
from biostitch.weights import read_adapter, select


def make_models(root):
    words = [
        "[PAD]",
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "assistant",
        "user",
        "Answer",
        ":",
        "A",
        "T",
        "C",
        "G",
        "benign",
        "pathogenic",
        "question",
        "alpha",
        "beta",
        "gamma",
        "example",
    ]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
    )
    for folder in (root / "qwen", root / "encoder"):
        tok.save_pretrained(folder)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
            eos_token_id=3,
            bos_token_id=2,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
    ).save_pretrained(root / "qwen")

    BertForMaskedLM(
        BertConfig(
            vocab_size=len(tok),
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=128,
        )
    ).save_pretrained(root / "encoder")


def make_inputs(path, task):
    path.mkdir()
    for part in ("train", "val", "test"):
        rows = []
        for i in range(4):
            label = "benign" if i % 2 else "pathogenic"
            row = {"question": "example question", "reference_sequence": "A C T G", "answer": label}
            if task == "non_snv":
                row.update(
                    mutated_sequence="A T G", answer=label + "; ['example']", cleaned_pathogenicity=label
                )
            else:
                row["variant_sequence"] = "A G T G"
                if task == "kegg":
                    row.update(reasoning="example", answer=["alpha", "beta", "gamma"][i % 3])
                else:
                    row["ID"] = f"{part}-{i}"
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows), path / f"{part}.parquet")


def dry_settings(root, task, stage):
    params = settings(f"{task}-nt-1.7b", stage)
    params.update(
        text_model_name=str(root / "qwen"),
        dna_model_name=str(root / "encoder"),
        dataset_path=str(root / "datasets" / task),
        output_dir=str(root / "runs" / task),
        accelerator="cpu",
        devices=1,
        precision="32-true",
        strategy="auto",
        max_epochs=1,
        max_length_dna=16,
        max_length_text=96,
        max_new_tokens=3,
        lora_r=2,
        lora_alpha=4,
        batch_size=2,
        eval_batch_size=2,
        grad_accum=1,
        num_workers=0,
        num_sanity_val_steps=0,
        save_top_k=1,
    )
    return params


def exercise(root, task):
    folder = root / "runs" / task
    folder.mkdir()
    make_inputs(root / "datasets" / task, task)
    warmup = dry_settings(root, task, 1)
    tuned = dry_settings(root, task, 2)
    train_stage(warmup)
    train_stage(tuned)
    adapter = folder / "adapter.safetensors"
    values = read_adapter(adapter, tuned["case"], 2)
    selected = json.loads((folder / "selected.json").read_text())
    if (task != "kegg") != (selected["checkpoint"] == "last.ckpt"):
        raise RuntimeError("The chosen checkpoint does not follow the task protocol")
    original = torch.load(
        folder / "stage2" / selected["checkpoint"], map_location="cpu", weights_only=True
    )
    expected_state = select(original["state_dict"], 2)
    if values.keys() != expected_state.keys() or any(
        not torch.equal(values[k], value) for k, value in expected_state.items()
    ):
        raise RuntimeError("Saved adapter differs from the chosen checkpoint")
    if not any("lora_B" in name and torch.any(t != 0) for name, t in values.items()):
        raise RuntimeError("No LoRA update")
    earlier = read_adapter(folder / "warmup.safetensors", tuned["case"], 1)
    if not any(not torch.equal(values[k], v) for k, v in earlier.items()):
        raise RuntimeError("No connector update")
    output = folder / "reload"
    output.mkdir()
    evaluate({**tuned, "output_dir": str(output)}, adapter)
    expected = 8 if task == "kegg" else 4
    for f in (folder / "predictions.csv", output / "predictions.csv"):
        results = read_predictions(f)
        if summarize(count_results(results, task == "kegg"))["total"] != expected:
            raise RuntimeError("Unexpected number of predictions")
        with f.open(newline="") as handle:
            if next(csv.reader(handle)) != ["index", "gt", "gen"]:
                raise RuntimeError("Unexpected prediction fields")
    if (
        task == "kegg"
        and (folder / "predictions.csv").read_bytes() != (output / "predictions.csv").read_bytes()
    ):
        raise RuntimeError("Greedy predictions changed after adapter reload")


def main():
    ap = argparse.ArgumentParser(
        description="Exercise both stages, scoring and reload on CPU with small random networks."
    )
    ap.add_argument(
        "--task",
        choices=("vec", "non_snv", "kegg", "all"),
        default="all",
        help="Subset of the synthetic checks to run (default: all).",
    )
    ap.add_argument("--verbose", action="store_true", help="Show model diagnostics and training logs.")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(23)
    disable_progress_bars()
    with tempfile.TemporaryDirectory(prefix="biostitch-smoke-") as tmp:
        root = Path(tmp)
        (root / "datasets").mkdir()
        (root / "runs").mkdir()
        make_models(root)
        for task in ("vec", "non_snv", "kegg") if args.task == "all" else (args.task,):
            logs = io.StringIO()
            try:
                with contextlib.ExitStack() as stack:
                    if not args.verbose:
                        stack.enter_context(contextlib.redirect_stdout(logs))
                        stack.enter_context(contextlib.redirect_stderr(logs))
                    exercise(root, task)
            except Exception:
                print(logs.getvalue())
                raise
            print(f"PASS {task}: warm-up, tuning, adapter save/reload and scoring (synthetic CPU check)")


if __name__ == "__main__":
    main()
