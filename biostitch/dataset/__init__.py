from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets

from . import kegg, variant_effect_coding, variant_effect_non_snv

HANDLERS = {
    "variant_effect_coding": variant_effect_coding,
    "variant_effect_non_snv": variant_effect_non_snv,
    "kegg": kegg,
}


def load_splits(task, folder, trim=1024):
    handler = HANDLERS[task]
    parts = {}
    for name in ("train", "val", "test"):
        path = Path(folder) / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run prepare.py before training or evaluation.")
        parts[name] = Dataset(pq.read_table(path))

    def prepare(row, inference=False):
        row = handler.clean_example(row)
        for field in (
            "reference_sequence",
            "mutated_sequence" if handler is variant_effect_non_snv else "variant_sequence",
        ):
            if trim > 0 and len(row[field]) > 2 * trim + 8:
                row[field] = row[field][trim:-trim]
        return handler.format_example_inference(row) if inference else handler.format_example(row)

    if handler is kegg:
        merged = concatenate_datasets([parts["test"], parts["val"]])
        parts["test"] = parts["val"] = merged
    prepared = {
        k: ds.map(
            prepare,
            fn_kwargs={"inference": k == "test"},
            remove_columns=ds.column_names,
            desc=f"Format {k}",
        )
        for k, ds in parts.items()
    }
    labels = (
        sorted({item for ds in prepared.values() for item in ds["label"]})
        if handler is kegg
        else ["benign", "pathogenic"]
    )
    return prepared["train"], prepared["val"], prepared["test"], labels
