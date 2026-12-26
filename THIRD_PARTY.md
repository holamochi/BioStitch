# Third-party material

- [BioReason](https://github.com/bowang-lab/BioReason) supplies the reference task conventions and public benchmark datasets. The Evo2 tokenizer wrapper was adapted for direct construction, centered truncation and integration with the BioStitch processor. The [upstream license text](licenses/BioReason-Apache-2.0.txt) accompanies that component.
- The source datasets are [variant_effect_coding](https://huggingface.co/datasets/wanglab/variant_effect_coding), [variant_effect_non_snv](https://huggingface.co/datasets/wanglab/variant_effect_non_snv) and [kegg](https://huggingface.co/datasets/wanglab/kegg). The included files describe the row mappings, rewritten question templates and aggregate scoring counts. The public source data are fetched separately.
- Model files come from [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [NT-v2-500M](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species) and [Evo2-1B base](https://huggingface.co/arcinstitute/evo2_1b_base). Refer to the model cards and repository notices for their terms. Exact revisions are recorded in [backbones.json](data/backbones.json).
- The sample inputs in [examples](examples/) and [smoke.py](smoke.py) are synthetic. The paper count file contains aggregate statistics calculated from archived model answers.

The accompanying upstream license applies to the corresponding third-party material. It does not set the licensing terms for the original BioStitch code or for separately distributed weights.
