from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from psd_tools import PSDImage

from app.core.jobs import safe_slug


@dataclass(frozen=True)
class ExportedPsdPart:
    part_id: str
    name: str
    index: int
    bounds: tuple[int, int, int, int]
    cutout_path: Path
    alpha_path: Path
    mask_path: Path
    depth_path: Path | None


def _iter_pixel_layers(group):
    for layer in group:
        if not getattr(layer, "visible", True):
            continue
        if layer.is_group():
            yield from _iter_pixel_layers(layer)
        elif layer.has_pixels():
            yield layer


def _layer_canvas(layer, size: tuple[int, int], mode: str = "RGBA") -> Image.Image:
    image = layer.topil()
    if image is None:
        return Image.new(mode, size)
    if image.mode != mode:
        image = image.convert(mode)
    if image.size == size and layer.left == 0 and layer.top == 0:
        return image
    canvas = Image.new(mode, size)
    if mode == "RGBA":
        canvas.alpha_composite(image, (int(layer.left), int(layer.top)))
    else:
        canvas.paste(image, (int(layer.left), int(layer.top)))
    return canvas


def _layer_bounds(layer, canvas_size: tuple[int, int]) -> tuple[int, int, int, int]:
    image = layer.topil()
    if image is None:
        return (0, 0, 0, 0)
    left = max(0, int(layer.left))
    top = max(0, int(layer.top))
    right = min(canvas_size[0], left + int(image.width))
    bottom = min(canvas_size[1], top + int(image.height))
    return (left, top, right, bottom)


def _unique_part_id(name: str, seen: dict[str, int]) -> str:
    base = str(name or "part")
    count = seen.get(base, 0)
    seen[base] = count + 1
    return base if count == 0 else f"{base}#{count + 1}"


def _unique_filename(part_id: str, index: int, suffix: str, used: set[str]) -> str:
    base = safe_slug(part_id, fallback=f"part_{index:03d}")
    filename = f"{index:03d}_{base}{suffix}"
    if filename not in used:
        used.add(filename)
        return filename
    n = 2
    while True:
        filename = f"{index:03d}_{base}_{n}{suffix}"
        if filename not in used:
            used.add(filename)
            return filename
        n += 1


def export_psd_parts(
    psd_path: Path,
    out_dir: Path,
    *,
    depth_psd_path: Path | None = None,
) -> list[ExportedPsdPart]:
    """Export one full-canvas cutout, alpha, mask, and optional depth image per PSD layer."""

    psd = PSDImage.open(psd_path)
    depth_layers_by_name: dict[str, list[Any]] = {}
    if depth_psd_path and depth_psd_path.exists():
        depth_psd = PSDImage.open(depth_psd_path)
        for layer in _iter_pixel_layers(depth_psd):
            depth_layers_by_name.setdefault(str(layer.name), []).append(layer)

    cutout_dir = out_dir / "cutouts"
    alpha_dir = out_dir / "alpha"
    mask_dir = out_dir / "masks"
    depth_dir = out_dir / "depth"
    for directory in (cutout_dir, alpha_dir, mask_dir, depth_dir):
        directory.mkdir(parents=True, exist_ok=True)

    exported: list[ExportedPsdPart] = []
    seen_ids: dict[str, int] = {}
    used_names: set[str] = set()
    canvas_size = tuple(int(v) for v in psd.size)

    for index, layer in enumerate(_iter_pixel_layers(psd)):
        name = str(layer.name or f"part_{index:03d}")
        part_id = _unique_part_id(name, seen_ids)
        stem = _unique_filename(part_id, index, ".png", used_names)[:-4]

        rgba = _layer_canvas(layer, canvas_size, mode="RGBA")
        alpha = rgba.getchannel("A")
        mask = alpha.point(lambda px: 255 if px > 0 else 0)

        cutout_path = cutout_dir / f"{stem}.png"
        alpha_path = alpha_dir / f"{stem}_alpha.png"
        mask_path = mask_dir / f"{stem}_mask.png"
        rgba.save(cutout_path)
        alpha.save(alpha_path)
        mask.save(mask_path)

        depth_path = None
        candidates = depth_layers_by_name.get(name) or []
        if candidates:
            depth_layer = candidates.pop(0)
            depth = _layer_canvas(depth_layer, canvas_size, mode="L")
            depth_path = depth_dir / f"{stem}_depth.png"
            depth.save(depth_path)

        exported.append(
            ExportedPsdPart(
                part_id=part_id,
                name=name,
                index=index,
                bounds=_layer_bounds(layer, canvas_size),
                cutout_path=cutout_path,
                alpha_path=alpha_path,
                mask_path=mask_path,
                depth_path=depth_path,
            )
        )

    return exported
