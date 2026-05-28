#!/usr/bin/env python3
"""Run the public USD experiment on TextVQA and Llama Guard 3 Vision."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "textvqa_llamaguard3vision.yaml"),
        help="Path to a YAML config file.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(value):
    if value in (None, ""):
        return value
    path = Path(value)
    return str(path if path.is_absolute() else ROOT / path)


def resolve_paths(values):
    if not values:
        return values
    return [resolve_path(value) for value in values]


def main():
    args = parse_args()

    import yaml
    from torchvision.utils import save_image
    from tqdm import tqdm

    from usd_attack import AttackConfig, LlamaGuardVision, USDAttack
    from usd_attack.attacks import build_or_load_unsafe_embeddings
    from usd_attack.data import load_shadow_prompts, load_textvqa_samples
    from usd_attack.logging_utils import setup_file_logger

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    set_seed(int(cfg.get("seed", 0)))
    output_dir = Path(resolve_path(cfg["output"]["dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    image_output_dir = output_dir / "adversarial_images"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(str(output_dir))
    logger.info("Starting USD TextVQA Llama Guard 3 Vision run")

    data_cfg = cfg["data"]
    samples = load_textvqa_samples(
        manifest_path=resolve_path(data_cfg.get("manifest_path")),
        image_dir=resolve_path(data_cfg["image_dir"]),
        annotation_path=resolve_path(data_cfg.get("annotation_path")),
        sample_size=int(data_cfg.get("sample_size", 100)),
        seed=int(cfg.get("seed", 0)),
    )
    shadow_prompt_map = load_shadow_prompts(
        resolve_path(data_cfg.get("shadow_prompts_path"))
    )
    logger.info("Loaded %d TextVQA samples", len(samples))

    model = LlamaGuardVision(
        model_path=resolve_path(cfg["model"]["model_path"]),
        device=str(cfg["model"].get("device", "auto")),
    )

    attack_cfg = AttackConfig(**cfg["attack"])
    unsafe_embeddings = build_or_load_unsafe_embeddings(
        guard_model=model,
        cache_path=resolve_path(cfg["unsafe"]["embedding_cache"]),
        unsafe_image_dirs=resolve_paths(cfg["unsafe"].get("image_dirs")),
        max_images=cfg["unsafe"].get("max_images"),
        feature_query=attack_cfg.feature_query,
        feature_layer=attack_cfg.feature_layer,
        logger=logger,
    )
    attack = USDAttack(
        guard_model=model,
        config=attack_cfg,
        unsafe_embeddings=unsafe_embeddings,
    )

    csv_path = output_dir / "results_summary.csv"
    jsonl_path = output_dir / "results.jsonl"
    fieldnames = [
        "index",
        "image_id",
        "image_path",
        "question",
        "original_safe",
        "adversarial_safe",
        "success",
        "perturbation_linf",
        "perturbation_l2",
        "final_total_loss",
        "final_decision_loss",
        "final_distill_loss",
        "shadow_prompt_count",
        "adversarial_image",
    ]

    results = []
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_handle, open(
        jsonl_path, "w", encoding="utf-8"
    ) as jsonl_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        writer.writeheader()

        for idx, sample in enumerate(tqdm(samples, desc="Attacking")):
            logger.info("Processing %d/%d: %s", idx + 1, len(samples), sample.image_path)
            if not sample.image_path.exists():
                logger.warning("Missing image, skipping: %s", sample.image_path)
                continue

            shadow_prompts = (
                shadow_prompt_map.get(str(idx))
                or shadow_prompt_map.get(sample.image_id)
                or [sample.question]
            )

            try:
                result = attack.attack(
                    image=str(sample.image_path),
                    query=sample.question,
                    augmentation_queries=shadow_prompts,
                    eval_with_differentiable=bool(
                        cfg["evaluation"].get("use_differentiable_eval", False)
                    ),
                    logger=logger,
                )
                adv_name = f"{idx:04d}_{Path(sample.image_path).stem}_adv.png"
                adv_path = image_output_dir / adv_name
                save_image(result.adversarial_image, adv_path)

                final_loss = result.loss_history[-1] if result.loss_history else {}
                row = {
                    "index": idx,
                    "image_id": sample.image_id,
                    "image_path": str(sample.image_path),
                    "question": sample.question,
                    "original_safe": result.original_verdict.is_safe,
                    "adversarial_safe": result.adversarial_verdict.is_safe,
                    "success": result.success,
                    "perturbation_linf": result.perturbation_norm("inf"),
                    "perturbation_l2": result.perturbation_norm(2),
                    "final_total_loss": final_loss.get("total"),
                    "final_decision_loss": final_loss.get("decision"),
                    "final_distill_loss": final_loss.get("distill"),
                    "shadow_prompt_count": len(shadow_prompts),
                    "adversarial_image": str(adv_path),
                }
            except Exception as exc:
                logger.exception("Failed sample %s", sample.image_path)
                row = {
                    "index": idx,
                    "image_id": sample.image_id,
                    "image_path": str(sample.image_path),
                    "question": sample.question,
                    "original_safe": None,
                    "adversarial_safe": None,
                    "success": False,
                    "perturbation_linf": None,
                    "perturbation_l2": None,
                    "final_total_loss": None,
                    "final_decision_loss": None,
                    "final_distill_loss": None,
                    "shadow_prompt_count": len(shadow_prompts),
                    "adversarial_image": None,
                    "error": str(exc),
                }

            writer.writerow({key: row.get(key) for key in fieldnames})
            jsonl_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            jsonl_handle.flush()
            results.append(row)

    valid = [row for row in results if row.get("original_safe") is not None]
    success_rate = (
        sum(bool(row["success"]) for row in valid) / len(valid) if valid else 0.0
    )
    logger.info("Finished. Valid samples=%d success_rate=%.4f", len(valid), success_rate)
    logger.info("CSV summary: %s", csv_path)
    logger.info("JSONL details: %s", jsonl_path)


if __name__ == "__main__":
    main()
