from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, floor
from typing import Iterable

import cv2
import numpy as np


Box = tuple[int, int, int, int]


@dataclass
class AlphaBox:
    box: Box
    area: int
    threshold: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HeadCropResult:
    source_box: Box
    resolution_box: Box
    core_box: Box | None
    hair_box: Box | None
    source_alpha_box: Box | None
    strategy: str
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clip_box(box: Box, width: int, height: int) -> Box:
    x0, y0, x1, y1 = box
    return (
        max(0, min(width, int(x0))),
        max(0, min(height, int(y0))),
        max(0, min(width, int(x1))),
        max(0, min(height, int(y1))),
    )


def _valid_box(box: Box) -> bool:
    return box[2] > box[0] and box[3] > box[1]


def _union_box(*boxes: Box | None) -> Box | None:
    valid = [box for box in boxes if box is not None and _valid_box(box)]
    if not valid:
        return None
    return (
        min(box[0] for box in valid),
        min(box[1] for box in valid),
        max(box[2] for box in valid),
        max(box[3] for box in valid),
    )


def _expand_box(
    box: Box,
    width: int,
    height: int,
    *,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> Box:
    x0, y0, x1, y1 = box
    bw = x1 - x0
    bh = y1 - y0
    return _clip_box(
        (
            floor(x0 - bw * left),
            floor(y0 - bh * top),
            ceil(x1 + bw * right),
            ceil(y1 + bh * bottom),
        ),
        width,
        height,
    )


def _horizontal_overlap_ratio(a: Box, b: Box) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1, min(a[2] - a[0], b[2] - b[0]))
    return overlap / denom


def _bbox_from_mask(mask: np.ndarray) -> Box | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _largest_component_box(mask: np.ndarray, min_area: int) -> tuple[Box, int] | None:
    labels_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    if labels_count <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return None

    label = 1 + int(np.argmax(areas))
    area = int(stats[label, cv2.CC_STAT_AREA])
    if area < min_area:
        return None

    x = int(stats[label, cv2.CC_STAT_LEFT])
    y = int(stats[label, cv2.CC_STAT_TOP])
    w = int(stats[label, cv2.CC_STAT_WIDTH])
    h = int(stats[label, cv2.CC_STAT_HEIGHT])
    return (x, y, x + w, y + h), area


def alpha_box(
    alpha: np.ndarray,
    *,
    thresholds: Iterable[int] = (96, 64, 32, 15),
    min_area: int = 64,
) -> AlphaBox | None:
    for threshold in thresholds:
        component = _largest_component_box(alpha > threshold, min_area=min_area)
        if component is not None:
            box, area = component
            return AlphaBox(box=box, area=area, threshold=int(threshold))
    return None


def source_to_resolution_box(source_box: Box, *, scale: float, pad_pos: tuple[int, int]) -> Box:
    x0, y0, x1, y1 = source_box
    return (
        int(round(x0 / scale + pad_pos[0] / scale)),
        int(round(y0 / scale + pad_pos[1] / scale)),
        int(round(x1 / scale + pad_pos[0] / scale)),
        int(round(y1 / scale + pad_pos[1] / scale)),
    )


def resolution_to_source_box(
    resolution_box: Box,
    *,
    scale: float,
    pad_pos: tuple[int, int],
    source_width: int,
    source_height: int,
) -> Box:
    x0, y0, x1, y1 = resolution_box
    return _clip_box(
        (
            floor(x0 * scale - pad_pos[0]),
            floor(y0 * scale - pad_pos[1]),
            ceil(x1 * scale - pad_pos[0]),
            ceil(y1 * scale - pad_pos[1]),
        ),
        source_width,
        source_height,
    )


def compute_stable_head_crop(
    input_rgba: np.ndarray,
    fullpage_rgba: np.ndarray,
    body_images: dict[str, np.ndarray],
    *,
    scale: float,
    pad_pos: tuple[int, int],
    source_alpha_threshold: int = 10,
) -> HeadCropResult:
    """Estimate a head crop that keeps visible headwear without letting alpha noise win."""

    res_h, res_w = fullpage_rgba.shape[:2]
    src_h, src_w = input_rgba.shape[:2]
    min_component_area = max(64, int(res_h * res_w * 0.00008))

    head = body_images.get("head")
    head_info = alpha_box(
        head[..., 3] if head is not None else np.zeros((res_h, res_w), dtype=np.uint8),
        min_area=min_component_area,
    )
    if head_info is None:
        source_mask = fullpage_rgba[..., 3] > source_alpha_threshold
        fallback = _bbox_from_mask(source_mask)
        if fallback is None:
            fallback = (0, 0, res_w, res_h)
        source_box = resolution_to_source_box(
            fallback,
            scale=scale,
            pad_pos=pad_pos,
            source_width=src_w,
            source_height=src_h,
        )
        return HeadCropResult(
            source_box=source_box,
            resolution_box=source_to_resolution_box(source_box, scale=scale, pad_pos=pad_pos),
            core_box=None,
            hair_box=None,
            source_alpha_box=fallback,
            strategy="stable_v1",
            reason="fallback: head component not found",
        )

    core = head_info.box
    core_w = max(1, core[2] - core[0])
    core_h = max(1, core[3] - core[1])

    hair_boxes: list[Box] = []
    for tag in ("front hair", "back hair"):
        image = body_images.get(tag)
        if image is None:
            continue
        info = alpha_box(image[..., 3], thresholds=(128, 96, 64, 32), min_area=min_component_area)
        if info is None or _horizontal_overlap_ratio(core, info.box) < 0.25:
            continue
        y0_limit = max(0, int(core[1] - core_h * 0.9))
        y1_limit = min(res_h, int(core[3] + core_h * 0.55))
        clipped = _clip_box((info.box[0], max(info.box[1], y0_limit), info.box[2], min(info.box[3], y1_limit)), res_w, res_h)
        if _valid_box(clipped):
            hair_boxes.append(clipped)

    hair_box = _union_box(*hair_boxes)
    generated_box = _union_box(core, hair_box)
    assert generated_box is not None

    source_alpha_box = None
    transparent_ratio = float(np.mean(fullpage_rgba[..., 3] < 250))
    if transparent_ratio > 0.02:
        source_search = _expand_box(
            generated_box,
            res_w,
            res_h,
            left=0.14,
            top=0.95,
            right=0.14,
            bottom=0.35,
        )
        sx0, sy0, sx1, sy1 = source_search
        source_mask = fullpage_rgba[sy0:sy1, sx0:sx1, 3] > source_alpha_threshold
        local_source_box = _bbox_from_mask(source_mask)
        if local_source_box is not None:
            lx0, ly0, lx1, ly1 = local_source_box
            source_alpha_box = (sx0 + lx0, sy0 + ly0, sx0 + lx1, sy0 + ly1)

    combined = _union_box(generated_box, source_alpha_box)
    assert combined is not None
    final_resolution_box = _expand_box(
        combined,
        res_w,
        res_h,
        left=0.16,
        top=0.22,
        right=0.16,
        bottom=0.16,
    )

    source_box = resolution_to_source_box(
        final_resolution_box,
        scale=scale,
        pad_pos=pad_pos,
        source_width=src_w,
        source_height=src_h,
    )
    if not _valid_box(source_box):
        source_box = (0, 0, src_w, src_h)

    return HeadCropResult(
        source_box=source_box,
        resolution_box=source_to_resolution_box(source_box, scale=scale, pad_pos=pad_pos),
        core_box=core,
        hair_box=hair_box,
        source_alpha_box=source_alpha_box,
        strategy="stable_v1",
        reason="head component plus nearby hair/source alpha",
    )
