import argparse
from pathlib import Path

from biostitch.config import CASES
from biostitch.weights import assert_paper, raw_checkpoint, read_adapter, save_adapter


def main():
    ap = argparse.ArgumentParser(
        description="Convert one of the eight recorded, trusted training checkpoints to a portable adapter."
    )
    ap.add_argument("case", choices=CASES)
    ap.add_argument(
        "source", type=Path, help="ZeRO-2 .ckpt directory, rank-0 model state, or exported .safetensors."
    )
    ap.add_argument(
        "--out", type=Path, help="New .safetensors file. Omit to check the source without writing."
    )
    args = ap.parse_args()
    if args.source.suffix == ".safetensors":
        tensors = read_adapter(args.source, args.case, 2)
        assert_paper(tensors, args.case)
    else:
        tensors = raw_checkpoint(args.source, args.case)
    print(f"{args.case}: verified {len(tensors)} adapter tensors.")
    if args.out:
        save_adapter(tensors, args.out, args.case, 2)
        assert_paper(read_adapter(args.out, args.case, 2), args.case)
        print(f"Verified saved adapter: {args.out}")


if __name__ == "__main__":
    main()
