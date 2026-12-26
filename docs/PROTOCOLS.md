# Benchmark protocols

## What is reproduced

The eight BioStitch runs use a frozen DNA encoder and Qwen3 with LoRA. Each run has one corresponding BioReason comparison. The release includes the BioStitch training and evaluation paths, the shared scorer, and aggregate statistics from both systems. It excludes exploratory layer sweeps, additional seeds, auxiliary cost measurements and model-judge services.

| Case | Raw corpus | Training | Validation | Evaluation | Selection |
| --- | --- | ---: | ---: | ---: | --- |
| `vec-nt-1.7b`, `vec-nt-4b` | [VEC](https://huggingface.co/datasets/wanglab/variant_effect_coding/tree/7684ab820d728fb5362328757079a1390a3f43bb) | 43,964 | 4,886 | 1,233 | Stage 2 final epoch |
| `non_snv-nt-1.7b`, `non_snv-nt-4b` | [VE-NonSNV](https://huggingface.co/datasets/wanglab/variant_effect_non_snv/tree/aeba75d031b8cb507b3962ab486aa22700afa31c) | 31,694 | 3,521 | 873 | Stage 2 final epoch |
| `kegg-nt-1.7b`, `kegg-nt-4b`, `kegg-evo2-1.7b`, `kegg-evo2-4b` | [KEGG](https://huggingface.co/datasets/wanglab/kegg/tree/9f0ef941a362f0e308e11861ed82c36338e23586) | 1,159 | 290 | 290 | Highest validation macro-F1 |

### Data construction

VEC and VE-NonSNV use an explicit validation split drawn from the original training set. Each compressed CSV in [data](../data/) maps a destination split to zero-based source rows in destination order. Rows marked `train` or `val` address the raw training set. Those marked `test` address the untouched test set. Every source row occurs once within its original split. The code fails if a row is missing, repeated or reordered unexpectedly.

For VEC, `template` indexes the [50 question templates](../data/vec_prompts.json). Filling the recorded chromosome into the template reproduces the exact rewritten question. This removes a label-correlated gene-name cue. Variant IDs, sequences and labels are preserved. The test set is chromosome 8. Some variants have multiple questions, and 1,408 validation rows share a sequence pair with training. Neither split shares sequence pairs with the test set. VE-NonSNV keeps its original prompts.

For KEGG the released input files retain 144 validation rows and 146 test rows. The loader concatenates **test first, then validation**. Model selection and scoring both use those 290 examples. KEGG therefore measures the original comparison protocol, with a different generalization interpretation from the strict held-out variant results.

The fingerprint for each split is SHA-256 over rows in order. Each row is a UTF-8 JSON array in the column order specified in [manifest.json](../data/manifest.json), with Unicode preserved, no extra spaces and one trailing LF. This checks the values and row order independently of Arrow or Parquet encoding. The prepared fingerprints cover full sequences before trimming.

### Training and response generation

All three tasks read the reference and alternate allele separately. If a sequence is longer than 2,056 bases, the loader removes 1,024 bases from each end. The tokenizer limit is 2,048 DNA tokens. NT-v2-500M supplies hidden state 15, using index zero for the embedding output. The Evo2 implementation reads block 10. The three receiver block outputs are 6, 14 and 22 for Qwen3-1.7B and 7, 18 and 29 for Qwen3-4B, counted from one.

Stage 1 trains the connector and a temporary classifier for one epoch with the text model frozen. Stage 2 imports only the connector from that stage and trains it together with text LoRA for six epochs. The language objective includes a margin term comparing the actual pair with the reference supplied to both inputs. Margin is 0.5 and loss weight is 0.05. VEC uses a binary answer target, VE-NonSNV keeps the cleaned full answer during training, and KEGG uses the dataset’s reasoning and disease answer. No reference answer is included in the generation prompt.

| Setting | VEC | VE-NonSNV | KEGG |
| --- | ---: | ---: | ---: |
| Number of GPUs in training | 4 | 4 | 1 |
| Stage 2 per-device batch, 1.7B / 4B | 2 / 1 | 2 / 1 | 1 / 1 |
| Accumulation steps, 1.7B / 4B | 2 / 4 | 2 / 4 | 8 / 8 |
| Stage 2 effective batch | 16 | 16 | 8 |
| Stage 1 / Stage 2 text limit | 256 / 1,024 | 256 / 1,024 | 2,048 / 2,048 |
| Maximum new tokens | 64 | 512 | 800 |
| Decoding | Sampling | Sampling | Greedy |

The seed is 23. All cases use BF16 mixed precision, DeepSpeed ZeRO-2, AdamW, a cosine schedule, 5% warm-up, weight decay 0.01, base learning rate 0.00005 and a 10× connector learning rate. LoRA rank is 32 with alpha 64 and dropout 0.05. Gates start at 0.1 and are clamped to [−3, 3]. Stage 1 uses batch 8 per GPU and the same number of accumulation steps as Stage 2. The per-device decomposition above comes from saved runs. Multiplying devices, per-device batch and accumulation gives the effective batch. Sampling uses temperature 0.6, top-p 0.95 and top-k 20.

### How to read the results

For the main variant table, `score.py --paper` first displays each percentage to two decimal places. It subtracts those displayed cells to obtain differences in percentage points, then averages each displayed column and rounds the mean half up. For VEC with Qwen3-1.7B, this gives 66.59 − 58.88 = 7.71 points. Subtraction before rounding gives 7.70 points. The standalone CSV scorer reports unrounded fractions for further analysis.

- **Variant-effect comparison in the main text.** Score only `predictions.csv` from the final epoch of Stage 2. The code first evaluates the validation winner to preserve the original sampling sequence. Its output is `best_diagnostic.csv`. During scoring, a hit means that the lowercased ground-truth label appears anywhere in the assistant continuation. Accuracy and pathogenic-class precision, recall and F1 use the resulting hit/miss counts. This historical rule can credit an answer that mentions both labels. A strict held-out split concerns the input partition, not exact-match decoding.
- **KEGG disease table.** Lowercase the text after the last literal `Answer:`, remove the original punctuation set and normalize whitespace. For each of the 33 labels present in the evaluation set, count substring matches independently. One response can match multiple labels. Accuracy tests for the reference label. Macro-F1 averages per-label F1 equally, weighted-F1 weights by support and micro-F1 pools TP, FP and FN first.
- **KEGG single-disease comparison.** A separate historical heuristic inspects the first answer segment, removes parenthetical text, and flags a comma or the exact separator ` and `. Substring hits that name multiple diseases lose credit. The 1.7B NT comparison has 1 flagged BioStitch response and 136 flagged BioReason responses. This heuristic does not evaluate the scientific validity of the reasoning.

[score.py](../score.py) reads `gt,gen`, `ground_truth,generation` or `ground_truth,generated_text`. Supply a single complete evaluation file, one continuation per example. A full zero-based `index` column is verified when present. The optional size check verifies the total and the positive count (676 VEC, 523 VE-NonSNV) or KEGG class count. It does not establish sequence identity.

### Baseline and scope

The comparator is the locally retrained input-space [BioReason implementation](https://github.com/bowang-lab/BioReason). The strict comparisons use the same NT encoder, split, seed and rewritten VEC questions. The original training budgets differ. BioReason used three epochs on VEC and one on VE-NonSNV, a 1,024-token DNA limit and an 800-token answer limit. Its VEC training targets retained the associated condition. Those differences matter when interpreting the comparison. Both sides use their final epoch for this main table.

The KEGG comparison rescored saved BioReason answers with the same one-vs-rest evaluator. Its NT-1.7B macro-F1 is 71.19%. The KEGG comparator for Evo2-1B with Qwen3-1.7B used the last checkpoint because the aggregated validation loss was undefined. The other three comparator cases used validation-loss selections. The baseline repository alone does not reconstruct these local runs.

[paper_counts.json](../examples/paper_counts.json) stores binary confusion counts or unlabeled KEGG class triples in TP, FP, FN order, aggregate commitment counts and original CSV hashes. It permits calculation from sufficient statistics without exposing the records. Replicating a sampling run exactly requires the same model, input order, distributed execution and random-number state. A new one-device evaluation starts a new sampling stream.
