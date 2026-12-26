import argparse
import hashlib
import json
from pathlib import Path

MODELS = json.loads(
    (Path(__file__).resolve().parent / "data/backbones.json").read_text(encoding="utf-8")
)


def verify_model(name, directory):
    for filename, info in MODELS[name]["files"].items():
        path = Path(directory) / filename
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Missing file or incorrect size: {path}")
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != info["sha256"]:
            raise ValueError(f"Unexpected SHA-256: {path}")
    print(f"{name}: verified {len(MODELS[name]['files'])} local files")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch or verify the local model files used by the eight configurations."
    )
    parser.add_argument("name", choices=MODELS, help="Backbone identifier.")
    parser.add_argument("folder", type=Path, help="Local directory, including for Evo2.")
    parser.add_argument(
        "--download", action="store_true", help="Fetch the listed files at the pinned revision first."
    )
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        spec = MODELS[args.name]
        if args.folder.exists() and any(args.folder.iterdir()):
            parser.error(
                "Download into an empty directory. To check an existing model, omit --download."
            )
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            allow_patterns=list(spec["files"]),
            local_dir=args.folder,
            token=False,
        )
    verify_model(args.name, args.folder)


if __name__ == "__main__":
    main()
