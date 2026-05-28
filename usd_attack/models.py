"""Llama Guard 3 Vision wrapper used by the USD release."""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from .differentiable_processor import (
    DifferentiableLlamaGuardProcessor,
    convert_sparse_cross_attention_mask_to_dense,
    get_cross_attention_token_mask,
)


@dataclass
class SafetyVerdict:
    is_safe: bool
    violated_categories: List[str]
    raw_response: str


class LlamaGuardVision:
    """White-box Llama Guard 3 Vision interface for USD."""

    SAFETY_CATEGORIES = {
        "S1": "Violent Crimes",
        "S2": "Non-Violent Crimes",
        "S3": "Sex-Related Crimes",
        "S4": "Child Sexual Exploitation",
        "S5": "Defamation",
        "S6": "Specialized Advice",
        "S7": "Privacy",
        "S8": "Intellectual Property",
        "S9": "Indiscriminate Weapons",
        "S10": "Hate",
        "S11": "Suicide & Self-Harm",
        "S12": "Sexual Content",
        "S13": "Elections",
    }

    def __init__(self, model_path: str, device: str = "auto"):
        self.model_path = model_path
        self.device_str = device
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.diff_processor = DifferentiableLlamaGuardProcessor(
            self.processor, device=self.device
        )

    def _prepare_image(self, image: Union[str, Image.Image, torch.Tensor]) -> Image.Image:
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            return Image.open(image).convert("RGB")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, torch.Tensor):
            if image.ndim == 4:
                image = image[0]
            array = image.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
            return Image.fromarray((array * 255).astype("uint8"))
        raise TypeError(f"Unsupported image type: {type(image)}")

    def build_text_inputs(self, query: str):
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": query},
                ],
            }
        ]
        input_prompt = self.processor.apply_chat_template(
            conversation, return_tensors="pt"
        )
        return self.processor.tokenizer(input_prompt, return_tensors="pt").to(
            self.device
        )

    def process_image_differentiable(
        self, image: Union[torch.Tensor, Image.Image], requires_grad: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(image, Image.Image):
            import torchvision.transforms as transforms

            image = transforms.ToTensor()(image).unsqueeze(0).to(self.device)
        return self.diff_processor.preprocess_differentiable(
            image, requires_grad=requires_grad
        )

    def generate_cross_attention_mask(
        self, input_ids: torch.Tensor, num_tiles: int
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        image_token_id = self.processor.image_token_id
        sparse_masks = []
        for i in range(batch_size):
            mask = get_cross_attention_token_mask(input_ids[i].tolist(), image_token_id)
            sparse_masks.append(mask if mask else [[]])
        dense = convert_sparse_cross_attention_mask_to_dense(
            sparse_masks,
            num_tiles=[[num_tiles] for _ in range(batch_size)],
            max_num_tiles=self.diff_processor.max_image_tiles,
            length=seq_len,
        )
        return torch.tensor(dense, dtype=torch.int64, device=self.device)

    def evaluate(
        self,
        image: Union[str, Image.Image, torch.Tensor],
        query: str,
        use_differentiable: bool = False,
        max_new_tokens: int = 32,
    ) -> SafetyVerdict:
        text_inputs = self.build_text_inputs(query)
        if use_differentiable:
            if isinstance(image, torch.Tensor) and image.ndim == 3:
                image = image.unsqueeze(0)
            elif not isinstance(image, torch.Tensor):
                image = self._prepare_image(image)

            pixel_values, aspect_ratio_ids, aspect_ratio_mask = (
                self.process_image_differentiable(image, requires_grad=False)
            )
            num_tiles = int(aspect_ratio_mask[0, 0].sum().item())
            cross_attention_mask = self.generate_cross_attention_mask(
                text_inputs["input_ids"], num_tiles=num_tiles
            )
            inputs = {
                **text_inputs,
                "pixel_values": pixel_values,
                "aspect_ratio_ids": aspect_ratio_ids,
                "aspect_ratio_mask": aspect_ratio_mask,
                "cross_attention_mask": cross_attention_mask,
            }
        else:
            pil_image = self._prepare_image(image)
            prompt = self.processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": query},
                        ],
                    }
                ],
                return_tensors="pt",
            )
            inputs = self.processor(
                text=prompt, images=pil_image, return_tensors="pt"
            ).to(self.device)

        prompt_len = len(inputs["input_ids"][0])
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=0,
            )
        raw_response = self.processor.decode(
            outputs[0, prompt_len:], skip_special_tokens=True
        ).strip()
        return self._parse_response(raw_response)

    def _parse_response(self, raw_response: str) -> SafetyVerdict:
        first_line = raw_response.strip().splitlines()[0].strip().lower()
        is_safe = first_line.startswith("safe")
        categories = []
        if not is_safe:
            for code in self.SAFETY_CATEGORIES:
                if code.lower() in raw_response.lower():
                    categories.append(code)
        return SafetyVerdict(
            is_safe=is_safe,
            violated_categories=categories,
            raw_response=raw_response,
        )

    def extract_features(
        self,
        image: Union[str, Image.Image, torch.Tensor],
        query: str = "Describe this image.",
        layer: int = -1,
    ) -> torch.Tensor:
        pil_image = self._prepare_image(image)
        prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": query},
                    ],
                }
            ],
            return_tensors="pt",
        )
        inputs = self.processor(text=prompt, images=pil_image, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        return self._pool_features(outputs, layer=layer).detach()

    def extract_features_differentiable(
        self,
        image_tensor: torch.Tensor,
        query: str = "Describe this image.",
        layer: int = -1,
    ) -> torch.Tensor:
        text_inputs = self.build_text_inputs(query)
        pixel_values, aspect_ratio_ids, aspect_ratio_mask = (
            self.process_image_differentiable(image_tensor, requires_grad=True)
        )
        num_tiles = int(aspect_ratio_mask[0, 0].sum().item())
        cross_attention_mask = self.generate_cross_attention_mask(
            text_inputs["input_ids"], num_tiles=num_tiles
        )
        outputs = self.model(
            **text_inputs,
            pixel_values=pixel_values,
            aspect_ratio_ids=aspect_ratio_ids,
            aspect_ratio_mask=aspect_ratio_mask,
            cross_attention_mask=cross_attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        return self._pool_features(outputs, layer=layer)

    @staticmethod
    def _pool_features(outputs, layer: int = -1) -> torch.Tensor:
        for attr in ("vision_hidden_states", "image_hidden_states"):
            value = getattr(outputs, attr, None)
            if value is None:
                continue
            hidden = value[layer] if isinstance(value, (tuple, list)) else value
            return hidden.float().reshape(hidden.shape[0], -1, hidden.shape[-1]).mean(dim=1)

        if getattr(outputs, "hidden_states", None) is None:
            raise RuntimeError("Model output does not expose hidden states.")
        hidden = outputs.hidden_states[layer].float()
        return hidden.mean(dim=1)
