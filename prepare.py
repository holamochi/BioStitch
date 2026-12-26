import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent / "data"
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))


def fingerprint(table, fields):

    digest = hashlib.sha256()
    for batch in table.select(fields).to_batches(max_chunksize=512):
        for row in zip(*(col.to_pylist() for col in batch.columns), strict=True):
            digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
    return {"rows": len(table), "sha256": digest.hexdigest()}


def check(table, task, part, kind):
    spec = MANIFEST[task]
    expected = spec[kind][part]
    found = fingerprint(table, spec["fields"])
    if found != expected:
        raise ValueError(
            f"{task}/{part} ({kind}) expected {expected}, found {found}. "
            "Check the source revision, fields and row order."
        )


def read_raw(source, part):

    names = [part] if part != "val" else ["val", "validation"]
    files = []
    for name in names:
        for folder in (source, source / "data"):
            files.extend(folder.glob(f"{name}-*.parquet"))
            files.extend(folder.glob(f"{name}.parquet"))
        if (source / name / "state.json").exists():
            state = json.loads((source / name / "state.json").read_text(encoding="utf-8"))
            paths = [source / name / item["filename"] for item in state["_data_files"]]
            return pa.concat_tables(
                [pa.ipc.open_stream(pa.memory_map(str(p))).read_all() for p in paths]
            )
    if not files:
        raise FileNotFoundError(f"No raw {part} split found in {source}")
    return pa.concat_tables([pq.read_table(str(p)) for p in sorted(files)])


def split_rows(task):
    parts = {"train": [], "val": [], "test": []}
    with gzip.open(DATA / f"{task}.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parts[row["split"]].append(row)
    return parts


def reconstruct(task, source):
    spec = MANIFEST[task]
    maps = split_rows(task) if task != "kegg" else None
    if task == "vec":
        templates = json.loads((DATA / "vec_prompts.json").read_text(encoding="utf-8"))
    for part in spec["raw"]:
        raw = read_raw(source, part).select(spec["fields"]).replace_schema_metadata(None)
        check(raw, task, part, "raw")
        if task == "kegg":
            yield part, raw
            continue
        outputs = ("train", "val") if part == "train" else ("test",)
        source_rows = [int(r["source_row"]) for dst in outputs for r in maps[dst]]
        if sorted(source_rows) != list(range(len(raw))):
            raise ValueError(f"{task}/{part}: incomplete or overlapping index map")
        for dst in outputs:
            rows = maps[dst]
            result = raw.take(pa.array([int(r["source_row"]) for r in rows]))
            if task == "vec":
                questions = [
                    templates[int(r["template"])].format(chromosome=r["chromosome"]) for r in rows
                ]
                result = result.set_column(
                    result.schema.get_field_index("question"), "question", pa.array(questions)
                )
            check(result, task, dst, "prepared")
            yield dst, result


def verify(task, folder):
    for part, info in MANIFEST[task]["prepared"].items():
        check(pq.read_table(folder / f"{part}.parquet"), task, part, "prepared")
        print(f"{task}/{part}: {info['rows']} rows, SHA-256 OK")


def main():
    ap = argparse.ArgumentParser(
        description="Reconstruct the exact ordered BioStitch splits from versioned BioReason data."
    )
    ap.add_argument("task", choices=MANIFEST)
    ap.add_argument("output", type=Path, help="New directory, or an existing one with --verify.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Local copy of the raw dataset (Parquet or Arrow).")
    mode.add_argument(
        "--download", action="store_true", help="Fetch the pinned Parquet snapshot from Hugging Face."
    )
    mode.add_argument(
        "--verify", action="store_true", help="Verify existing prepared splits; no download."
    )
    args = ap.parse_args()
    if args.verify:
        verify(args.task, args.output)
        return
    if args.output.exists():
        ap.error(f"Choose a new directory: {args.output} already exists.")
    spec = MANIFEST[args.task]
    source = args.source
    if args.download:
        from huggingface_hub import snapshot_download

        source = Path(
            snapshot_download(
                spec["repo"],
                repo_type="dataset",
                revision=spec["revision"],
                allow_patterns=["*.parquet"],
                token=False,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / args.task
        stage.mkdir()
        for part, table in reconstruct(args.task, source):
            pq.write_table(table, stage / f"{part}.parquet", compression="zstd")
        verify(args.task, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
