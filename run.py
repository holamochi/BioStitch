import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from biostitch.config import CASES, selection, settings

ROOT = Path(__file__).resolve().parent


def config_for(args, stage):
    params = settings(args.case, stage)
    params.update(
        dataset_path=str(args.data.resolve()),
        output_dir=str(args.out.resolve()),
        accelerator="gpu",
        text_model_name=str(args.text_model.resolve()),
    )
    if params["dna_model_type"] == "evo2":
        params.update(dna_model_name="evo2_1b_base", evo2_path=str(args.dna_model.resolve()))
    else:
        params["dna_model_name"] = str(args.dna_model.resolve())
    if args.action == "evaluate":
        params.update(devices=1, strategy="auto", num_workers=0)
    return params


def preflight(args, parser):
    import torch

    from backbones import verify_model
    from prepare import verify

    task, encoder, size = CASES[args.case]
    if args.out.exists():
        parser.error("--out must point to a new run directory")
    if args.action == "evaluate" and not args.adapter.is_file():
        parser.error("Pass a local .safetensors adapter via --adapter")
    text_config = args.text_model / "config.json"
    if not text_config.is_file():
        parser.error("--text-model must be a local Qwen3 model directory")
    text = json.loads(text_config.read_text(encoding="utf-8"))
    target = (28, 2048) if size == "1.7b" else (36, 2560)
    if (
        text.get("model_type") != "qwen3"
        or (text.get("num_hidden_layers"), text.get("hidden_size")) != target
    ):
        parser.error(f"Expected the Qwen3-{size} receiver")
    if encoder == "evo2":
        if not args.dna_model.is_file() or args.dna_model.name != "evo2_1b_base.pt":
            parser.error("--dna-model must point to the Evo2-1B base .pt file")
    else:
        dna_config = args.dna_model / "config.json"
        if not dna_config.is_file() or json.loads(dna_config.read_text()).get("hidden_size") != 1024:
            parser.error("--dna-model must be a local NT-v2-500M directory")
    required = 1 if args.action == "evaluate" else settings(args.case, 2)["devices"]
    if torch.cuda.device_count() < required or not torch.cuda.is_bf16_supported():
        parser.error(
            f"This run requires {required} visible BF16 CUDA device(s). Use 'plan' for a CPU preview."
        )
    verify(task, args.data)
    verify_model("qwen-" + size, args.text_model)
    verify_model(encoder, args.dna_model.parent if encoder == "evo2" else args.dna_model)


def main():
    ap = argparse.ArgumentParser(
        description="Train BioStitch or evaluate a portable adapter on the recorded DNA benchmarks."
    )
    sub = ap.add_subparsers(dest="action", required=True)
    plan = sub.add_parser(
        "plan", help="Show the two stages and selection policy without importing PyTorch."
    )
    plan.add_argument("case", choices=CASES)
    for name, help_text in (
        ("train", "Fit both stages and evaluate the selected checkpoint."),
        ("evaluate", "Score a trained BioStitch adapter on one GPU."),
    ):
        parser = sub.add_parser(name, help=help_text)
        parser.add_argument("case", choices=CASES)
        parser.add_argument(
            "--data", type=Path, required=True, help="Prepared folder made by prepare.py."
        )
        parser.add_argument("--text-model", type=Path, required=True, help="Local Qwen3 directory.")
        parser.add_argument(
            "--dna-model", type=Path, required=True, help="Local NT directory or Evo2-1B base .pt file."
        )
        parser.add_argument("--out", type=Path, required=True, help="New directory for this run.")
        if name == "evaluate":
            parser.add_argument(
                "--adapter", type=Path, required=True, help="Stage 2 .safetensors for this case."
            )
    args = ap.parse_args()
    if args.action == "plan":
        print(
            json.dumps(
                {"selection": selection(args.case), "stages": [settings(args.case, i) for i in (1, 2)]},
                indent=2,
            )
        )
        return
    preflight(args, ap)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "evaluate":
        from biostitch.engine import evaluate

        config = config_for(args, 2)
        (args.out / "evaluation.json").write_text(json.dumps(config, indent=2) + "\n")
        evaluate(config, args.adapter)
    else:
        for stage in (1, 2):
            config = config_for(args, stage)
            path = args.out.resolve() / f"stage{stage}.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node",
                    str(config["devices"]),
                    "-m",
                    "biostitch.engine",
                    str(path),
                ],
                cwd=ROOT,
                env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
                check=True,
            )
    print(f"Selected predictions: {args.out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
