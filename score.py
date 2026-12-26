import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from biostitch.metrics import count_results, read_predictions, summarize

ROOT = Path(__file__).resolve().parent


def variant_table(cases):

    rows = {}
    for case, systems in cases.items():
        if case.startswith("kegg-"):
            continue
        cells = []
        for name in ("BioStitch", "BioReason"):
            scores = summarize(systems[name]["counts"])
            cells.extend(Decimal(str(round(100 * scores[key], 2))) for key in ("accuracy", "f1"))
        rows[case] = [*cells, cells[0] - cells[2], cells[1] - cells[3]]
    rows["Mean"] = [
        (sum(column) / len(column)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        for column in zip(*rows.values(), strict=True)
    ]
    return rows


def replay():
    cases = json.loads((ROOT / "examples/paper_counts.json").read_text(encoding="utf-8"))
    checks = 0
    for case, systems in cases.items():
        for name, entry in systems.items():
            metrics = summarize(entry["counts"])
            values = []
            for key, expected in entry["paper_percent"].items():
                got = round(100 * metrics[key], 2)
                if got != expected:
                    raise ValueError(f"{case} {name}: {key} {got} != {expected}")
                values.append(f"{key}={got:.2f}")
                checks += 1
            print(f"{case:<16} {name:<10} n={metrics['total']:<4}", " ".join(values))
    print(f"Verified {checks} percentages from aggregate counts (no inference).")
    print("\nVariant table (%) | BioStitch Acc / F1 | BioReason Acc / F1 | difference (points)")
    for name, cells in variant_table(cases).items():
        print(f"{name:<18}", "  ".join(f"{n:>6.2f}" for n in cells))
    print("Differences use displayed cells. Means average each displayed column.")


def main():
    parser = argparse.ArgumentParser(
        description="Recalculate a paper table from counts or score a new prediction CSV."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--paper", action="store_true", help="Check the archived aggregate counts against the paper."
    )
    mode.add_argument("--csv", type=Path, help="One prediction CSV, one row per example.")
    parser.add_argument("--task", choices=("vec", "non_snv", "kegg"), help="Required with --csv.")
    parser.add_argument(
        "--check-size",
        action="store_true",
        help="Require the paper's evaluation set size and label counts.",
    )
    args = parser.parse_args()
    if args.paper:
        if args.task or args.check_size:
            parser.error("--task and --check-size apply to --csv only")
        replay()
        return
    if not args.task:
        parser.error("--task is required with --csv")
    counts = count_results(read_predictions(args.csv), args.task == "kegg")
    info = summarize(counts)
    if args.check_size:
        expected = {"vec": (1233, 676), "non_snv": (873, 523), "kegg": (290, 33)}[args.task]
        size = (info["total"], info["num_classes"] if args.task == "kegg" else info["tp"] + info["fn"])
        if size != expected:
            parser.error(f"Unexpected evaluation counts {size}, expected {expected}")
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
