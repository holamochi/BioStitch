# BioStitch

This repository contains the BioStitch DNA-to-text implementation for the VEC, VE-NonSNV, and KEGG benchmarks compared against BioReason. A frozen DNA encoder extracts one intermediate representation per allele, and three Qwen3 layers independently attend to the reference and alternate representations and fuse both contexts with their difference through learned gates. Training pairs connector warm-up with LoRA fine-tuning. Trained weights and backbone checkpoints are not included.

## Quick checks

Run the standard-library scorer offline to recompute percentages from archived aggregate counts without running a model.

```bash
python score.py --paper
```

Install dependencies in Python 3.11 and run the synthetic CPU example across all three tasks.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py
```

## Documentation

See [running instructions](docs/RUNNING.md) for data preparation, training, and evaluation, [benchmark protocols](docs/PROTOCOLS.md) for splits and scoring, and [third-party notices](THIRD_PARTY.md) for upstream terms.
