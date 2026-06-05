from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class MaskComponent:
    component_id: int
    area: int
    bbox: tuple[int, int, int, int]
    image: Image.Image


def load_luma(path: Path) -> Image.Image:
    return Image.open(path).convert("L")


def _binary_array(path: Path, threshold: int) -> np.ndarray:
    return np.array(load_luma(path), dtype=np.uint8) > int(threshold)


def _to_mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


def compose_masks(paths: list[Path], *, operation: str = "union", threshold: int = 0, invert: bool = False) -> Image.Image:
    if not paths:
        raise ValueError("At least one mask is required.")

    masks = [_binary_array(path, threshold) for path in paths]
    shape = masks[0].shape
    if any(mask.shape != shape for mask in masks):
        raise ValueError("All masks must have the same size.")

    result = masks[0].copy()
    if operation == "union":
        for mask in masks[1:]:
            result |= mask
    elif operation == "intersection":
        for mask in masks[1:]:
            result &= mask
    elif operation == "subtract":
        for mask in masks[1:]:
            result &= ~mask
    elif operation == "xor":
        for mask in masks[1:]:
            result ^= mask
    else:
        raise ValueError(f"Unsupported mask compose operation: {operation}")

    if invert:
        result = ~result
    return _to_mask_image(result)


def refine_mask(
    path: Path,
    *,
    threshold: int = 0,
    dilate: int = 0,
    erode: int = 0,
    blur_radius: float = 0.0,
    invert: bool = False,
    binarize: bool = True,
    remove_small_components: int = 0,
) -> Image.Image:
    mask = _binary_array(path, threshold)
    if remove_small_components > 0:
        kept = np.zeros_like(mask)
        for component in split_mask_array(mask, min_area=remove_small_components, max_components=10_000):
            kept |= np.array(component.image, dtype=np.uint8) > 0
        mask = kept

    image = _to_mask_image(mask)
    for _ in range(max(0, int(dilate))):
        image = image.filter(ImageFilter.MaxFilter(3))
    for _ in range(max(0, int(erode))):
        image = image.filter(ImageFilter.MinFilter(3))
    if blur_radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    if invert:
        arr = 255 - np.array(image, dtype=np.uint8)
        image = Image.fromarray(arr, mode="L")
    if binarize:
        image = image.point(lambda value: 255 if value > threshold else 0)
    return image


def split_mask(path: Path, *, threshold: int = 0, min_area: int = 16, max_components: int = 64) -> list[MaskComponent]:
    return split_mask_array(_binary_array(path, threshold), min_area=min_area, max_components=max_components)


def split_mask_array(mask: np.ndarray, *, min_area: int = 16, max_components: int = 64) -> list[MaskComponent]:
    try:
        import cv2

        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )
        components: list[MaskComponent] = []
        for component_id in range(1, count):
            x, y, w, h, area = [int(value) for value in stats[component_id]]
            if area < min_area:
                continue
            component_mask = labels == component_id
            components.append(
                MaskComponent(
                    component_id=component_id,
                    area=area,
                    bbox=(x, y, x + w, y + h),
                    image=_to_mask_image(component_mask),
                )
            )
        components.sort(key=lambda component: component.area, reverse=True)
        return components[:max_components]
    except Exception:
        return _split_mask_fallback(mask, min_area=min_area, max_components=max_components)


def _split_mask_fallback(mask: np.ndarray, *, min_area: int, max_components: int) -> list[MaskComponent]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[MaskComponent] = []
    neighbors = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]

    for y in range(height):
        for x in range(width):
            if visited[y, x] or not mask[y, x]:
                continue
            stack = [(x, y)]
            visited[y, x] = True
            pixels: list[tuple[int, int]] = []
            while stack:
                px, py = stack.pop()
                pixels.append((px, py))
                for dx, dy in neighbors:
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((nx, ny))
            if len(pixels) < min_area:
                continue
            xs = [pixel[0] for pixel in pixels]
            ys = [pixel[1] for pixel in pixels]
            component_mask = np.zeros_like(mask)
            component_mask[ys, xs] = True
            components.append(
                MaskComponent(
                    component_id=len(components) + 1,
                    area=len(pixels),
                    bbox=(min(xs), min(ys), max(xs) + 1, max(ys) + 1),
                    image=_to_mask_image(component_mask),
                )
            )
    components.sort(key=lambda component: component.area, reverse=True)
    return components[:max_components]


def inpaint_image(
    image_path: Path,
    mask_path: Path,
    *,
    threshold: int = 0,
    radius: float = 3.0,
    algorithm: str = "telea",
) -> Image.Image:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV is required for edit.inpaint.") from exc

    image = Image.open(image_path).convert("RGBA")
    mask = _binary_array(mask_path, threshold)
    if mask.shape != (image.height, image.width):
        raise ValueError(f"Mask size must match image size: image={image.size}, mask={(mask.shape[1], mask.shape[0])}")

    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask_u8 = mask.astype(np.uint8) * 255
    flag = cv2.INPAINT_NS if algorithm == "ns" else cv2.INPAINT_TELEA
    restored = cv2.inpaint(bgr, mask_u8, float(radius), flag)
    restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)
    output = Image.fromarray(restored_rgb, mode="RGB").convert("RGBA")
    output.putalpha(image.getchannel("A"))
    return output
