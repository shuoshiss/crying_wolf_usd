"""Differentiable image preprocessing for Llama Guard 3 Vision."""

import math
from functools import lru_cache
from typing import List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def get_cross_attention_token_mask(
    input_ids: List[int], image_token_id: int
) -> List[List[int]]:
    image_token_locations = [
        i for i, token in enumerate(input_ids) if token == image_token_id
    ]
    if len(image_token_locations) == 0:
        return []
    if len(image_token_locations) == 1:
        return [[image_token_locations[0], -1]]

    vision_masks = [
        [loc1, loc2]
        for loc1, loc2 in zip(image_token_locations[:-1], image_token_locations[1:])
    ]
    vision_masks.append([image_token_locations[-1], len(input_ids)])

    last_mask_end = vision_masks[-1][1]
    for vision_mask in vision_masks[::-1]:
        if vision_mask[0] == vision_mask[1] - 1:
            vision_mask[1] = last_mask_end
        last_mask_end = vision_mask[1]

    return vision_masks


def convert_sparse_cross_attention_mask_to_dense(
    cross_attention_token_mask: List[List[List[int]]],
    num_tiles: List[List[int]],
    max_num_tiles: int,
    length: int,
) -> np.ndarray:
    batch_size = len(cross_attention_token_mask)
    max_num_images = max(len(masks) for masks in cross_attention_token_mask)
    cross_attention_mask = np.zeros(
        shape=(batch_size, length, max_num_images, max_num_tiles),
        dtype=np.int64,
    )
    for sample_idx, (sample_masks, sample_num_tiles) in enumerate(
        zip(cross_attention_token_mask, num_tiles)
    ):
        for mask_idx, (locations, mask_num_tiles) in enumerate(
            zip(sample_masks, sample_num_tiles)
        ):
            if len(locations) != 2:
                continue
            start, end = locations
            end = length if end == -1 else min(end, length)
            cross_attention_mask[sample_idx, start:end, mask_idx, :mask_num_tiles] = 1
    return cross_attention_mask


@lru_cache(maxsize=10)
def get_all_supported_aspect_ratios(max_image_tiles: int) -> list:
    aspect_ratios = []
    for width in range(1, max_image_tiles + 1):
        for height in range(1, max_image_tiles + 1):
            if width * height <= max_image_tiles:
                aspect_ratios.append((width, height))
    return aspect_ratios


@lru_cache(maxsize=100)
def get_optimal_tiled_canvas(
    image_height: int,
    image_width: int,
    max_image_tiles: int,
    tile_size: int,
) -> tuple:
    possible_tile_arrangements = get_all_supported_aspect_ratios(max_image_tiles)
    possible_canvas_sizes = np.array(possible_tile_arrangements) * tile_size
    target_heights, target_widths = np.array(possible_canvas_sizes).T
    scale_h = target_heights / image_height
    scale_w = target_widths / image_width
    scales = np.where(scale_w > scale_h, scale_h, scale_w)

    upscaling_options = scales[scales >= 1]
    selected_scale = (
        np.min(upscaling_options)
        if len(upscaling_options) > 0
        else np.max(scales[scales < 1])
    )
    chosen_canvas = possible_canvas_sizes[scales == selected_scale]
    if len(chosen_canvas) > 1:
        areas = chosen_canvas[:, 0] * chosen_canvas[:, 1]
        optimal_canvas = chosen_canvas[np.argmin(areas)]
    else:
        optimal_canvas = chosen_canvas[0]
    return tuple(optimal_canvas)


def get_image_size_fit_to_canvas(
    image_height: int,
    image_width: int,
    canvas_height: int,
    canvas_width: int,
    tile_size: int,
) -> tuple:
    target_width = np.clip(image_width, tile_size, canvas_width)
    target_height = np.clip(image_height, tile_size, canvas_height)
    scale_h = target_height / image_height
    scale_w = target_width / image_width

    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.floor(image_height * scale_w) or 1, target_height)
    else:
        new_height = target_height
        new_width = min(math.floor(image_width * scale_h) or 1, target_width)
    return new_height, new_width


class DifferentiableLlamaGuardProcessor:
    """Torch version of the Mllama image processor that preserves gradients."""

    def __init__(self, official_processor, device="cuda"):
        self.official_processor = official_processor
        self.image_processor = official_processor.image_processor
        self.device = device
        self.tile_size = self.image_processor.size["height"]
        self.max_image_tiles = self.image_processor.max_image_tiles
        self.image_mean = torch.tensor(
            self.image_processor.image_mean, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.image_std = torch.tensor(
            self.image_processor.image_std, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def preprocess_differentiable(
        self, image_tensor: torch.Tensor, requires_grad: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if requires_grad and not image_tensor.requires_grad:
            image_tensor.requires_grad_(True)

        _, _, image_height, image_width = image_tensor.shape
        canvas_height, canvas_width = get_optimal_tiled_canvas(
            image_height=image_height,
            image_width=image_width,
            max_image_tiles=self.max_image_tiles,
            tile_size=self.tile_size,
        )
        num_tiles_height = canvas_height // self.tile_size
        num_tiles_width = canvas_width // self.tile_size
        new_height, new_width = get_image_size_fit_to_canvas(
            image_height=image_height,
            image_width=image_width,
            canvas_height=canvas_height,
            canvas_width=canvas_width,
            tile_size=self.tile_size,
        )

        image_resized = F.interpolate(
            image_tensor, size=(new_height, new_width), mode="bilinear", align_corners=False
        )
        pad_height = canvas_height - new_height
        pad_width = canvas_width - new_width
        image_padded = F.pad(
            image_resized, (0, pad_width, 0, pad_height), mode="constant", value=0
        )
        image_normalized = (image_padded - self.image_mean) / self.image_std
        image_tiles = self._split_to_tiles_differentiable(
            image_normalized, num_tiles_height, num_tiles_width
        )

        num_tiles = num_tiles_height * num_tiles_width
        if num_tiles < self.max_image_tiles:
            padding_tiles = torch.zeros(
                self.max_image_tiles - num_tiles,
                3,
                self.tile_size,
                self.tile_size,
                device=self.device,
                dtype=image_tiles.dtype,
            )
            image_tiles = torch.cat([image_tiles, padding_tiles], dim=0)

        pixel_values = image_tiles.unsqueeze(0).unsqueeze(0)
        supported_aspect_ratios = get_all_supported_aspect_ratios(self.max_image_tiles)
        aspect_ratio_id = (
            supported_aspect_ratios.index((num_tiles_height, num_tiles_width)) + 1
        )
        aspect_ratio_ids = torch.tensor(
            [[aspect_ratio_id]], dtype=torch.int64, device=self.device
        )
        aspect_ratio_mask = torch.zeros(
            1, 1, self.max_image_tiles, dtype=torch.int64, device=self.device
        )
        aspect_ratio_mask[0, 0, :num_tiles] = 1
        return pixel_values, aspect_ratio_ids, aspect_ratio_mask

    def _split_to_tiles_differentiable(
        self, image: torch.Tensor, num_tiles_height: int, num_tiles_width: int
    ) -> torch.Tensor:
        _, num_channels, height, width = image.shape
        tile_height = height // num_tiles_height
        tile_width = width // num_tiles_width
        image = image.reshape(
            1, num_channels, num_tiles_height, tile_height, num_tiles_width, tile_width
        )
        image = image.permute(0, 2, 4, 1, 3, 5)
        return image.reshape(
            num_tiles_height * num_tiles_width, num_channels, tile_height, tile_width
        ).contiguous()

    def get_aspect_ratio_from_official(
        self, image: Union[Image.Image, str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        inputs = self.official_processor(images=image, return_tensors="pt").to(
            self.device
        )
        return inputs["aspect_ratio_ids"], inputs["aspect_ratio_mask"]
