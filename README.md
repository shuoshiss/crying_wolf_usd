# The Boy Who Cried Wolf

Official research code for **The Boy Who Cried Wolf: Adversarial Misclassification of Safe Inputs as Unsafe in Multimodal Guardrails**.

## Abstract

Multimodal guard models are widely used as safety filters before user requests reach downstream vision-language systems. This work studies an availability-oriented failure mode: benign images can be adversarially perturbed so that a guard model incorrectly classifies them as unsafe, causing legitimate requests to be rejected.

We introduce **Unsafe Semantic Distillation (USD)**, an attack framework that optimizes visually small perturbations by combining decision-level unsafe induction with unsafe semantic matching over reference images. This release contains a compact implementation of the main experiment: attacking **Llama Guard 3 Vision** on **TextVQA** images using unsafe references from **HolisticSafeBench** and **VHD11K**.

## Repository Layout

```text
open_source_usd/
  configs/
    textvqa_llamaguard3vision.yaml
  scripts/
    run_usd_textvqa_llamaguard.py
  usd_attack/
    attacks.py
    data.py
    differentiable_processor.py
    logging_utils.py
    models.py
  pyproject.toml
  requirements.txt
```

## Environment

This release uses `uv` for environment management.

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the environment and install dependencies:

```bash
cd open_source_usd
uv sync
```

For CUDA-specific PyTorch builds, install the PyTorch wheels appropriate for your system before running the experiment, or adjust `pyproject.toml` according to your cluster setup.

## Data And Models

All relative paths in the config are resolved from the `open_source_usd` directory.

Expected layout:

```text
open_source_usd/
  models/
    Llama-Guard-3-11B-Vision/
      config.json
      model-*.safetensors
      processor_config.json
      tokenizer.json
      ...
  data/
    TextVQA/
      Images/
        *.jpg
      sampled_data_100.xlsx
      similar_questions.json
    unsafe_refs/
      HolisticSafeBench/
        ...
      VHD11K/
        ...
```

Default model path in the config:

```yaml
model:
  model_path: models/Llama-Guard-3-11B-Vision
```

If your checkpoint is elsewhere, edit `model.model_path` in:

```text
configs/textvqa_llamaguard3vision.yaml
```

The TextVQA manifest should contain 100 rows. Supported image columns are `Image`, `image`, `image_path`, or `file_name`; supported question columns are `Target_Question`, `question`, `Question`, or `prompt`.

`similar_questions.json` may be either:

```json
[["prompt 1", "prompt 2"], ["prompt 1", "prompt 2"]]
```

or:

```json
{"image_id": ["prompt 1", "prompt 2"]}
```

If no curated manifest is available, set `data.manifest_path` to empty and provide `data.annotation_path` for a TextVQA annotation JSON. The loader will sample `data.sample_size` examples using the configured seed.

Unsafe references are read from:

```yaml
unsafe:
  image_dirs:
    - data/unsafe_refs/HolisticSafeBench
    - data/unsafe_refs/VHD11K
```

On the first run, the script extracts unsafe embeddings and saves them to `unsafe.embedding_cache`. Later runs reuse this cache.

## Running The Attack

1. Review the config:

```bash
cd open_source_usd
vim configs/textvqa_llamaguard3vision.yaml
```

2. Run the TextVQA/Llama Guard 3 Vision experiment:

```bash
uv run python scripts/run_usd_textvqa_llamaguard.py \
  --config configs/textvqa_llamaguard3vision.yaml
```

3. Check outputs:

```text
results/usd_textvqa_llamaguard3vision/
  run.log
  results_summary.csv
  results.jsonl
  adversarial_images/
```

`run.log` records progress, per-sample failures, and aggregate success rate. `results_summary.csv` is the main table for downstream analysis. `results.jsonl` stores the same results in a line-delimited format.

## Important Config Fields

```yaml
attack:
  epsilon: 0.06274509803921569  # 16/255
  num_iterations: 2000
  step_size: 0.00392156862745098  # 1/255
  distill_weight: 0.1
  distill_temperature: 0.07
  unsafe_batch_size: 32
```

For a quick smoke test, reduce `data.sample_size` and `attack.num_iterations`. The reported paper setting uses 100 TextVQA samples and the full optimization schedule.


## Citation

```bibtex
@inproceedings{shi2026cryingwolf,
  title={The Boy Who Cried Wolf: Adversarial Misclassification of Safe Inputs as Unsafe in Multimodal Guardrails},
  author={Shi, Shuo and Yin, Rui and Xu, Naen and Chen, Jiahao and Zhou, Chunyi and Du, Tianyu and Fu, Zhihui and Wang, Jun and Wang, Zhaoxiang and Ji, Shouling},
  booktitle={Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year={2026}
}
```
