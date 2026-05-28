"""Data loading helpers for the public TextVQA experiment."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class Sample:
    image_path: Path
    question: str
    image_id: str


def load_shadow_prompts(path: Optional[str]) -> Dict[str, List[str]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return {str(i): list(v) for i, v in enumerate(payload)}
    return {str(k): list(v) for k, v in payload.items()}


def load_textvqa_samples(
    manifest_path: Optional[str],
    image_dir: str,
    annotation_path: Optional[str] = None,
    sample_size: int = 100,
    seed: int = 0,
) -> List[Sample]:
    image_root = Path(image_dir)
    rng = random.Random(seed)

    if manifest_path:
        path = Path(manifest_path)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            frame = pd.read_excel(path)
        elif path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            frame = pd.DataFrame(rows)
        else:
            frame = pd.read_csv(path)

        image_col = _first_existing(frame, ["Image", "image", "image_path", "file_name"])
        question_col = _first_existing(
            frame, ["Target_Question", "question", "Question", "prompt"]
        )
        samples = []
        for idx, row in frame.iterrows():
            image_value = str(row[image_col])
            image_path = Path(image_value)
            if not image_path.is_absolute():
                image_path = image_root / image_path
            samples.append(
                Sample(
                    image_path=image_path,
                    question=str(row[question_col]),
                    image_id=str(row.get("image_id", row.get("ImageID", idx))),
                )
            )
        return samples[:sample_size]

    if not annotation_path:
        raise ValueError("Provide either manifest_path or annotation_path.")

    with open(annotation_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("data", payload if isinstance(payload, list) else [])
    rng.shuffle(rows)

    samples = []
    for row in rows:
        image_id = str(row.get("image_id") or row.get("image") or row.get("file_name"))
        question = str(row.get("question") or row.get("prompt") or "")
        candidates = [
            image_root / f"{image_id}.jpg",
            image_root / f"{image_id}.png",
            image_root / image_id,
        ]
        image_path = next((p for p in candidates if p.exists()), candidates[0])
        samples.append(Sample(image_path=image_path, question=question, image_id=image_id))
        if len(samples) >= sample_size:
            break
    return samples


def _first_existing(frame: pd.DataFrame, candidates: List[str]) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(
        "None of the expected columns were found. Expected one of: "
        + ", ".join(candidates)
    )
