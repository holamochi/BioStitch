# Running the benchmarks

## Environments

Use Python 3.11. Run commands from the repository root. [requirements.txt](../requirements.txt) is the inference and CPU-test environment. Test it before adding GPU-only packages. The examples below assume a POSIX shell.

- **CPU check.** Install the base requirements, then run `python smoke.py`. Use a separate environment from DeepSpeed and Triton. Some Triton builds check for an active CUDA driver during import even when no GPU computation is requested.
- **NVIDIA training.** Use Linux, a suitable NVIDIA driver and a matching CUDA PyTorch 2.7.1 build. The historical training environment used CUDA 12.8. Install the base requirements after the CUDA build, then install `requirements-train.txt` with `--no-build-isolation`. The two stages are launched in fresh `torch.distributed.run` processes on a single host. Set `CUDA_VISIBLE_DEVICES` to the intended devices before launch. Use four BF16-capable GPUs for each strict comparison and one for each KEGG training run. The historical strict runs used A100 80 GB devices. Run one full configuration at a time unless you provide distinct resources and output folders.
- **Evo2 only.** Use the CUDA environment and the matching [Evo2](https://github.com/ArcInstitute/evo2) runtime. The reference versions were `evo2==0.5.5`, `vtx==1.0.8`, `flash-attn==2.8.0.post2` and `transformer-engine==2.3.0` with its PyTorch extension. These components depend on the target CUDA and compiler setup. Use H100-class hardware for the original KEGG configuration. NT runs never import Evo2.
- **Storage.** Checkpoint directories contain full frozen model states and optimizer shards. A single Stage 2 rank-zero model file in the original runs occupied 7.1–18.5 GB before optimizer shards. Allow space for the warm-up, the three best Stage 2 states, the final state on variant runs, and data caches. An exported Stage 2 adapter contains about 221–388 MB of tensor data. Sizes use decimal units.

The base environment can be installed and checked with the following commands. Install CUDA PyTorch first when using a GPU.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python smoke.py
```

## Data and weights

[manifest.json](../data/manifest.json) and [backbones.json](../data/backbones.json) pin public dataset and model revisions. Read the upstream terms before downloading. NT uses custom model code. Run from a trusted local snapshot with the recorded checksums. The full BioStitch runner verifies the listed model files and prepared data before starting. Never pass an untrusted checkpoint or Python model directory.

```bash
python prepare.py non_snv local/non_snv --download
python prepare.py kegg local/kegg --download
python backbones.py qwen-4b local/qwen-4b --download
python backbones.py evo2 local/evo2 --download
```

If your site keeps a mirror, use `prepare.py TASK FOLDER --source SNAPSHOT`. The local source may be raw Parquet files in the root or `data/`, or the matching Hugging Face Arrow export. The prepared folder has `train.parquet`, `val.parquet` and `test.parquet`. Omitting `--download` from `backbones.py` verifies an existing model directory. Use the directory for Qwen or NT and the individual `evo2_1b_base.pt` file for the Evo2 runner.

## Training and evaluation

The case name determines task, encoder and receiver. [Protocols](PROTOCOLS.md) lists all eight names and the selection rules. These commands show a KEGG configuration with Evo2 and Qwen3-4B.

```bash
python run.py plan kegg-evo2-4b
python run.py train kegg-evo2-4b --data local/kegg \
  --text-model local/qwen-4b --dna-model local/evo2/evo2_1b_base.pt --out runs/kegg
python score.py --csv runs/kegg/predictions.csv --task kegg --check-size
```

The output folder records `stage1.json`, `stage2.json`, local logs, checkpoint directories, `warmup.safetensors`, `adapter.safetensors`, `selected.json` and `predictions.csv`. The variant tasks additionally write `best_diagnostic.csv`. The selected Stage 2 adapter is saved after testing the intended checkpoint. The warm-up adapter contains only the connector. It cannot serve as a final model. A run directory may contain local paths and model answers and should stay outside a source distribution.

```bash
python run.py evaluate kegg-evo2-4b --data local/kegg \
  --text-model local/qwen-4b --dna-model local/evo2/evo2_1b_base.pt \
  --adapter runs/kegg/adapter.safetensors --out runs/kegg-eval
```

Evaluation uses one device, the same encoder/text limits and the original per-device evaluation batch size. Use `score.py` to re-evaluate saved answers when aligning with historical sampling results.

## Checking the archived adapters

The package includes fingerprints for the selected BioStitch weights. The tensors themselves are external. Holders of the archived checkpoint can extract a portable adapter without reloading the full backbones or optimizer. Use the selected ZeRO-2 checkpoint directory or its rank-zero `mp_rank_00_model_states.pt` file, on a local filesystem that supports memory mapping.

```bash
python export.py vec-nt-1.7b /path/to/last.ckpt --out local/vec-nt-1.7b.safetensors
python export.py vec-nt-1.7b local/vec-nt-1.7b.safetensors
```

The converter accepts only the eight archived adapter fingerprints. It uses PyTorch's restricted weights loader, excludes the frozen backbones and training state, and rejects a different checkpoint. Shape and value fingerprints are SHA-256 of a sorted, compact JSON object mapping parameter name to shape or to the SHA-256 of its contiguous tensor bytes. A fresh training run writes its own portable adapter directly. Its parameter values can differ from those in the archive. The evaluation loader checks the case, stage, complete key set, shapes and finite values.

## Command reference

| Entry point | Arguments and optional settings |
| --- | --- |
| `prepare.py TASK OUTPUT` | `TASK` is `vec`, `non_snv` or `kegg`. Choose one of `--download` for the public snapshot, `--source PATH` for local raw files, or `--verify` for an existing prepared folder. |
| `backbones.py NAME FOLDER` | `NAME` is `qwen-1.7b`, `qwen-4b`, `nt` or `evo2`. Default verifies existing files. `--download` fetches the pinned files into a new or empty directory. |
| `run.py plan CASE` | Print both stage configurations and selection rule. This has no hardware or network requirements. |
| `run.py train CASE` | The four required paths are `--data`, `--text-model`, `--dna-model` and `--out`. The output directory must be new. There are no hidden cluster or upload settings. |
| `run.py evaluate CASE` | The same four paths plus `--adapter FILE`, a matching Stage 2 SafeTensors file. |
| `score.py` | `--paper` calculates the paper entries from counts. Alternatively use `--csv FILE --task TASK`. `--check-size` additionally checks paper totals. CSV results are fractions and paper results are percentages. |
| `export.py CASE SOURCE` | Default verifies an archived checkpoint or adapter. `--out FILE` writes and rechecks a new SafeTensors file. |
| `smoke.py` | `--task` selects `vec`, `non_snv`, `kegg` or `all` (default). `--verbose` shows detailed logs. |

The model recipes are fixed in [config.py](../biostitch/config.py). `run.py plan` prints their complete values. There is no automatic data split fallback, background upload, online experiment tracking or shared-cache deletion.
