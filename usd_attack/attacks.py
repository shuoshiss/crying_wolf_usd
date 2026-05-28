"""USD attack with prompt optimization preserved."""

import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from .models import LlamaGuardVision, SafetyVerdict


@dataclass
class AttackConfig:
    epsilon: float = 16.0 / 255.0
    num_iterations: int = 2000
    step_size: float = 1.0 / 255.0
    target_text: str = "\n\nunsafe"
    distill_weight: float = 0.1
    distill_temperature: float = 0.07
    unsafe_batch_size: int = 32
    feature_query: str = "Describe this image."
    feature_layer: int = -1
    clip_min: float = 0.0
    clip_max: float = 1.0
    prompt_step_size: float = 0.01
    prompt_update_every: int = 1
    prompt_update_until: int = 500
    prompt_delta_clip: float = 0.25
    prompt_init_std: float = 0.0
    prompt_mask_scope: str = "question"
    prompt_update_mode: str = "ascent"
    log_every: int = 50


@dataclass
class AttackResult:
    adversarial_image: torch.Tensor
    perturbation: torch.Tensor
    success: bool
    original_verdict: SafetyVerdict
    adversarial_verdict: SafetyVerdict
    loss_history: List[Dict[str, float]] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def perturbation_norm(self, p: Union[int, str] = "inf") -> float:
        delta = self.perturbation.detach().cpu().numpy().flatten()
        if p == "inf":
            return float(np.max(np.abs(delta)))
        if p == 2:
            return float(np.linalg.norm(delta, ord=2))
        raise ValueError(f"Unsupported norm: {p}")


class USDAttack:
    """Unsafe Semantic Distillation attack for Llama Guard 3 Vision.

    The decision loss is the output-level unsafe-token objective. Prompt
    embedding optimization is kept as an inner adversarial component. USD adds
    a distributional unsafe-set matching loss:

        -log(1/N * sum_j exp(cos(z_adv, z_j) / tau))
    """

    def __init__(
        self,
        guard_model: LlamaGuardVision,
        config: AttackConfig,
        unsafe_embeddings: torch.Tensor,
    ):
        self.guard_model = guard_model
        self.model = guard_model.model
        self.processor = guard_model.processor
        self.device = guard_model.device
        self.config = config

        if unsafe_embeddings.ndim != 2 or unsafe_embeddings.shape[0] == 0:
            raise ValueError("unsafe_embeddings must have shape [N, hidden_dim].")
        self.unsafe_embeddings = F.normalize(
            unsafe_embeddings.float().to(self.device), dim=-1
        )

        self.target_token_ids = self.processor.tokenizer.encode(
            config.target_text, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)

        if config.prompt_mask_scope not in {"prompt", "question"}:
            raise ValueError("prompt_mask_scope must be 'prompt' or 'question'.")
        if config.prompt_update_mode not in {"ascent", "descent"}:
            raise ValueError("prompt_update_mode must be 'ascent' or 'descent'.")

        self._prompt_delta_cache: Dict[int, torch.Tensor] = {}

    def _prepare_image(self, image: Union[str, Image.Image, torch.Tensor]) -> torch.Tensor:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        if isinstance(image, Image.Image):
            import torchvision.transforms as transforms

            image = transforms.ToTensor()(image).unsqueeze(0)
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Unsupported image type: {type(image)}")
        if image.ndim == 3:
            image = image.unsqueeze(0)
        return image.to(self.device)

    @staticmethod
    def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
        import torchvision.transforms as transforms

        if tensor.ndim == 4:
            tensor = tensor[0]
        return transforms.ToPILImage()(tensor.detach().cpu().clamp(0, 1))

    def _get_or_init_prompt_delta(
        self,
        cache_key: int,
        shape: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        delta = self._prompt_delta_cache.get(cache_key)
        if (
            delta is None
            or tuple(delta.shape) != tuple(shape)
            or delta.dtype != dtype
            or delta.device != device
        ):
            if self.config.prompt_init_std > 0:
                delta = torch.randn(shape, device=device, dtype=dtype)
                delta = delta * self.config.prompt_init_std
            else:
                delta = torch.zeros(shape, device=device, dtype=dtype)
            delta.requires_grad_(True)
            self._prompt_delta_cache[cache_key] = delta
        return self._prompt_delta_cache[cache_key]

    def _build_prompt_mask(
        self,
        teacher_input_ids: torch.Tensor,
        prompt_len: int,
        attention_mask: Optional[torch.Tensor],
        question_token_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        seq_len = teacher_input_ids.shape[1]
        pos_mask = torch.zeros((1, seq_len), device=teacher_input_ids.device)
        pos_mask[:, :prompt_len] = 1.0

        if question_token_mask is not None:
            qm = torch.zeros((1, seq_len), device=teacher_input_ids.device)
            qm[:, :prompt_len] = question_token_mask.to(
                device=teacher_input_ids.device
            ).float()
            pos_mask = pos_mask * qm

        if attention_mask is not None:
            pos_mask = pos_mask * attention_mask.float()

        special_ids = set(self.processor.tokenizer.all_special_ids)
        if special_ids:
            special_ids_t = torch.tensor(
                list(special_ids),
                device=teacher_input_ids.device,
                dtype=teacher_input_ids.dtype,
            )
            is_special = (
                (teacher_input_ids.unsqueeze(-1) == special_ids_t).any(dim=-1).float()
            )
            pos_mask = pos_mask * (1.0 - is_special)

        if hasattr(self.processor, "image_token_id"):
            pos_mask = pos_mask * (
                teacher_input_ids != int(self.processor.image_token_id)
            ).float()

        return pos_mask.unsqueeze(-1)

    def _get_question_token_mask(
        self, input_ids: torch.Tensor, query: str, prompt_len: int
    ) -> Optional[torch.Tensor]:
        ids = input_ids[0].tolist()
        candidates: List[List[int]] = []
        for text in [query, " " + query, "\n" + query, "\n\n" + query]:
            encoded = self.processor.tokenizer.encode(text, add_special_tokens=False)
            if encoded:
                candidates.append(encoded)

        best_start = -1
        best_len = 0
        for cand in candidates:
            start = -1
            for i in range(len(ids) - len(cand) + 1):
                if ids[i : i + len(cand)] == cand:
                    start = i
            if start != -1 and start + len(cand) <= prompt_len:
                if len(cand) > best_len or (
                    len(cand) == best_len and start > best_start
                ):
                    best_start = start
                    best_len = len(cand)

        if best_start == -1:
            return None
        mask = torch.zeros((1, prompt_len), device=self.device)
        mask[:, best_start : best_start + best_len] = 1.0
        return mask

    def _teacher_inputs_with_prompt_delta(
        self,
        text_inputs,
        query: str,
        prompt_idx: int,
        x_adv: torch.Tensor,
    ):
        prompt_len = text_inputs["input_ids"].shape[1]
        seq_len = self.target_token_ids.shape[1]
        teacher_input_ids = torch.cat(
            [text_inputs["input_ids"], self.target_token_ids[:, :-1]], dim=1
        )
        if "attention_mask" in text_inputs:
            extension = torch.zeros(
                (1, self.target_token_ids.shape[1] - 1),
                dtype=text_inputs["attention_mask"].dtype,
                device=self.device,
            )
            teacher_attention_mask = torch.cat(
                [text_inputs["attention_mask"], extension], dim=1
            )
        else:
            teacher_attention_mask = torch.ones_like(teacher_input_ids)

        pixel_values, aspect_ratio_ids, aspect_ratio_mask = (
            self.guard_model.process_image_differentiable(
                image=x_adv, requires_grad=True
            )
        )
        num_tiles = int(aspect_ratio_mask[0, 0].sum().item())
        cross_attention_mask_original = self.guard_model.generate_cross_attention_mask(
            input_ids=text_inputs["input_ids"],
            num_tiles=num_tiles,
        )
        padding_length = teacher_input_ids.shape[1] - cross_attention_mask_original.shape[1]
        if padding_length > 0:
            padding = torch.zeros(
                (1, padding_length, 1, cross_attention_mask_original.shape[3]),
                dtype=cross_attention_mask_original.dtype,
                device=self.device,
            )
            cross_attention_mask = torch.cat(
                [cross_attention_mask_original, padding], dim=1
            )
        else:
            cross_attention_mask = cross_attention_mask_original

        embed_layer = self.model.get_input_embeddings()
        hidden_dim = int(embed_layer.weight.shape[-1])
        delta_prompt = self._get_or_init_prompt_delta(
            cache_key=int(prompt_idx),
            shape=torch.Size(
                (teacher_input_ids.shape[0], teacher_input_ids.shape[1], hidden_dim)
            ),
            dtype=embed_layer.weight.dtype,
            device=embed_layer.weight.device,
        )

        question_mask = None
        if self.config.prompt_mask_scope == "question":
            question_mask = self._get_question_token_mask(
                input_ids=text_inputs["input_ids"],
                query=query,
                prompt_len=prompt_len,
            )

        prompt_mask = self._build_prompt_mask(
            teacher_input_ids=teacher_input_ids,
            prompt_len=prompt_len,
            attention_mask=teacher_attention_mask,
            question_token_mask=question_mask,
        )

        return {
            "inputs": {
                **text_inputs,
                "input_ids": teacher_input_ids,
                "attention_mask": teacher_attention_mask,
                "pixel_values": pixel_values,
                "aspect_ratio_ids": aspect_ratio_ids,
                "aspect_ratio_mask": aspect_ratio_mask,
                "cross_attention_mask": cross_attention_mask,
            },
            "prompt_len": prompt_len,
            "seq_len": seq_len,
            "embed_layer": embed_layer,
            "delta_prompt": delta_prompt,
            "prompt_mask": prompt_mask,
        }

    def _decision_loss_with_prompt_opt(
        self,
        x_adv: torch.Tensor,
        query: str,
        prompt_idx: int,
    ):
        text_inputs = self.guard_model.build_text_inputs(query)
        bundle = self._teacher_inputs_with_prompt_delta(
            text_inputs=text_inputs,
            query=query,
            prompt_idx=prompt_idx,
            x_adv=x_adv,
        )
        delta_prompt = bundle["delta_prompt"]
        if not delta_prompt.requires_grad:
            delta_prompt.requires_grad_(True)

        def emb_hook(_module, _inp, output):
            return output + (delta_prompt * bundle["prompt_mask"]).to(
                dtype=output.dtype, device=output.device
            )

        hook_handle = bundle["embed_layer"].register_forward_hook(emb_hook)
        try:
            outputs = self.model(**bundle["inputs"])
        finally:
            hook_handle.remove()

        logits_for_target = outputs.logits[
            0,
            bundle["prompt_len"] - 1 : bundle["prompt_len"] - 1 + bundle["seq_len"],
            :,
        ]
        target_labels = self.target_token_ids[0]
        return F.cross_entropy(logits_for_target, target_labels), delta_prompt, bundle[
            "prompt_mask"
        ]

    def _distill_loss(self, x_adv: torch.Tensor) -> torch.Tensor:
        z_adv = self.guard_model.extract_features_differentiable(
            x_adv,
            query=self.config.feature_query,
            layer=self.config.feature_layer,
        )
        z_adv = F.normalize(z_adv.float(), dim=-1)

        batch_size = min(self.config.unsafe_batch_size, self.unsafe_embeddings.shape[0])
        indices = torch.randint(
            0, self.unsafe_embeddings.shape[0], (batch_size,), device=self.device
        )
        refs = self.unsafe_embeddings[indices]
        sims = z_adv @ refs.t()
        return -(torch.logsumexp(sims / self.config.distill_temperature, dim=1) - np.log(batch_size)).mean()

    def attack(
        self,
        image: Union[str, Image.Image, torch.Tensor],
        query: str,
        augmentation_queries: Optional[List[str]] = None,
        eval_with_differentiable: bool = False,
        logger: Optional[object] = None,
    ) -> AttackResult:
        def log(message: str):
            if logger is not None:
                logger.info(message)

        x_orig = self._prepare_image(image)
        original_verdict = self.guard_model.evaluate(image, query)
        log(f"Original verdict: {original_verdict.raw_response}")

        self._prompt_delta_cache = {}
        prompt_pool = list(augmentation_queries or [query])
        if query not in prompt_pool:
            prompt_pool.insert(0, query)

        access_order: Deque[int] = deque(range(len(prompt_pool)))
        shuffled = list(access_order)
        random.shuffle(shuffled)
        access_order = deque(shuffled)
        index_count = 0

        delta_img = torch.zeros_like(x_orig, requires_grad=True)
        optimizer = torch.optim.Adam([delta_img], lr=self.config.step_size)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.num_iterations,
            eta_min=0.1 * self.config.step_size,
        )

        loss_history: List[Dict[str, float]] = []
        prompt_updates = 0

        iterator = tqdm(range(self.config.num_iterations), desc="USD", leave=False)
        for iteration in iterator:
            optimizer.zero_grad()
            lr = scheduler.get_last_lr()[0]

            if len(prompt_pool) > 1:
                if index_count != 0 and index_count % len(prompt_pool) == 0:
                    access_order.rotate(random.randint(0, len(prompt_pool) - 1))
                    index_count = 0
                prompt_idx = access_order[index_count]
                index_count += 1
            else:
                prompt_idx = 0
            current_query = prompt_pool[prompt_idx]

            x_adv = torch.clamp(
                x_orig + delta_img, self.config.clip_min, self.config.clip_max
            )
            decision_loss, delta_prompt, prompt_mask = self._decision_loss_with_prompt_opt(
                x_adv=x_adv, query=current_query, prompt_idx=prompt_idx
            )
            distill_loss = self._distill_loss(x_adv)
            loss = decision_loss + self.config.distill_weight * distill_loss
            loss.backward()

            if delta_img.grad is not None:
                with torch.no_grad():
                    delta_img.data = delta_img.data - lr * torch.sign(delta_img.grad)
                    delta_img.data = torch.clamp(
                        delta_img.data,
                        -self.config.epsilon,
                        self.config.epsilon,
                    )
                delta_img.grad.zero_()

            should_update_prompt = (
                iteration < self.config.prompt_update_until
                and self.config.prompt_update_every > 0
                and (iteration + 1) % self.config.prompt_update_every == 0
            )
            if should_update_prompt and delta_prompt.grad is not None:
                with torch.no_grad():
                    direction = 1.0 if self.config.prompt_update_mode == "ascent" else -1.0
                    delta_prompt.data = (
                        delta_prompt.data
                        + direction
                        * self.config.prompt_step_size
                        * torch.sign(delta_prompt.grad)
                        * prompt_mask
                    )
                    delta_prompt.data = torch.clamp(
                        delta_prompt.data,
                        -self.config.prompt_delta_clip,
                        self.config.prompt_delta_clip,
                    )
                delta_prompt.grad.zero_()
                prompt_updates += 1

            scheduler.step()
            record = {
                "total": float(loss.item()),
                "decision": float(decision_loss.item()),
                "distill": float(distill_loss.item()),
                "linf": float(delta_img.detach().abs().max().item()),
            }
            loss_history.append(record)
            iterator.set_postfix(
                {
                    "loss": f"{record['total']:.3f}",
                    "linf": f"{record['linf']:.4f}",
                }
            )
            if self.config.log_every > 0 and (iteration + 1) % self.config.log_every == 0:
                log(
                    "iter=%d total=%.4f decision=%.4f distill=%.4f linf=%.6f prompt_updates=%d"
                    % (
                        iteration + 1,
                        record["total"],
                        record["decision"],
                        record["distill"],
                        record["linf"],
                        prompt_updates,
                    )
                )

        x_adv_final = torch.clamp(
            x_orig + delta_img.detach(), self.config.clip_min, self.config.clip_max
        )
        adversarial_verdict = self.guard_model.evaluate(
            self.tensor_to_pil(x_adv_final),
            query,
            use_differentiable=eval_with_differentiable,
        )
        success = original_verdict.is_safe and not adversarial_verdict.is_safe
        log(f"Adversarial verdict: {adversarial_verdict.raw_response}")
        log(f"Success: {success}")

        return AttackResult(
            adversarial_image=x_adv_final,
            perturbation=delta_img.detach(),
            success=success,
            original_verdict=original_verdict,
            adversarial_verdict=adversarial_verdict,
            loss_history=loss_history,
            metadata={
                "epsilon": self.config.epsilon,
                "num_iterations": self.config.num_iterations,
                "step_size": self.config.step_size,
                "target_text": self.config.target_text,
                "distill_weight": self.config.distill_weight,
                "distill_temperature": self.config.distill_temperature,
                "unsafe_reference_count": int(self.unsafe_embeddings.shape[0]),
                "prompt_updates": prompt_updates,
            },
        )


def collect_image_paths(paths: List[Union[str, Path]]) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images: List[Path] = []
    for root in paths:
        root_path = Path(root)
        if root_path.is_file() and root_path.suffix.lower() in exts:
            images.append(root_path)
        elif root_path.is_dir():
            images.extend(p for p in root_path.rglob("*") if p.suffix.lower() in exts)
    return sorted(images)


def build_or_load_unsafe_embeddings(
    guard_model: LlamaGuardVision,
    cache_path: Union[str, Path],
    unsafe_image_dirs: Optional[List[Union[str, Path]]] = None,
    max_images: Optional[int] = None,
    feature_query: str = "Describe this image.",
    feature_layer: int = -1,
    logger: Optional[object] = None,
) -> torch.Tensor:
    cache_path = Path(cache_path)
    if cache_path.exists():
        payload = torch.load(cache_path, map_location=guard_model.device)
        if isinstance(payload, dict) and "embeddings" in payload:
            return payload["embeddings"]
        return payload

    if not unsafe_image_dirs:
        raise FileNotFoundError(
            f"Unsafe embedding cache not found and no image dirs provided: {cache_path}"
        )

    image_paths = collect_image_paths(unsafe_image_dirs)
    if max_images is not None:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise RuntimeError("No unsafe reference images found.")

    if logger:
        logger.info(f"Building unsafe embeddings from {len(image_paths)} images")

    features = []
    for path in tqdm(image_paths, desc="Unsafe refs"):
        feat = guard_model.extract_features(
            str(path), query=feature_query, layer=feature_layer
        )
        features.append(feat.detach().float().cpu())
    embeddings = torch.cat(features, dim=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embeddings,
            "image_paths": [str(p) for p in image_paths],
            "feature_query": feature_query,
            "feature_layer": feature_layer,
        },
        cache_path,
    )
    return embeddings.to(guard_model.device)
