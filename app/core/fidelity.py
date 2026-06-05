from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

from app.tools.strip_psd_layer_masks import strip_psd_layer_masks


CorrectionScope = Literal["psd-alpha", "source-alpha", "union-alpha", "all"]

CORRECTION_LAYER_NAME = "correction/static_diff_fix"


@dataclass
class QualityMetrics:
    pixels: int
    scope_pixels: int
    changed_pixels: int
    changed_ratio: float
    mae_rgb: float
    rmse_rgb: float
    psnr_rgb: float | None
    max_rgb_diff: int
    mean_alpha_diff: float
    psd_alpha_coverage: float
    source_alpha_coverage: float


@dataclass
class FidelityResult:
    source: str
    input_psd: str
    output_psd: str
    work_dir: str
    correction_layer: str
    correction_pixels: int
    correction_scope: str
    threshold: int
    opacity: int
    before: QualityMetrics
    after: QualityMetrics | None
    flatten_before: str
    flatten_after: str | None
    diff_before: str
    diff_after: str | None
    correction_png: str
    report_json: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["before"] = asdict(self.before)
        data["after"] = asdict(self.after) if self.after else None
        return data


@dataclass
class BackfillLayerStats:
    layer_name: str
    pixels: int
    mean_rgb_delta: float


@dataclass
class BackfillResult:
    source: str
    input_psd: str
    output_psd: str
    work_dir: str
    layer_count: int
    backfilled_pixels: int
    alpha_threshold: int
    overlap_policy: str
    before: QualityMetrics
    after: QualityMetrics
    layers: list[BackfillLayerStats]
    flatten_before: str
    flatten_after: str
    diff_before: str
    diff_after: str
    report_json: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["before"] = asdict(self.before)
        data["after"] = asdict(self.after)
        data["layers"] = [asdict(layer) for layer in self.layers]
        return data


def load_rgba(path: Path) -> Image.Image:
    return Image.open(path).convert("RGBA")


def iter_visible_pixel_layers(group):
    for layer in group:
        if not getattr(layer, "visible", True):
            continue
        if layer.is_group():
            yield from iter_visible_pixel_layers(layer)
        elif layer.has_pixels():
            yield layer


def flatten_psd_rgba(psd: PSDImage | Path) -> Image.Image:
    if not isinstance(psd, PSDImage):
        psd = PSDImage.open(psd)

    canvas = Image.new("RGBA", psd.size, (0, 0, 0, 0))
    for layer in iter_visible_pixel_layers(psd):
        image = layer.topil()
        if image is None:
            continue
        image = image.convert("RGBA")
        if image.size == canvas.size and layer.left == 0 and layer.top == 0:
            canvas.alpha_composite(image)
        else:
            canvas.alpha_composite(image, (layer.left, layer.top))
    return canvas


def _as_np_rgba(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGBA"), dtype=np.uint8, copy=True)


def _meaningful_source_alpha(source: Image.Image) -> bool:
    if "A" not in source.getbands():
        return False
    alpha = np.asarray(source.getchannel("A"), dtype=np.uint8)
    return bool(np.any(alpha < 250))


def build_scope_mask(
    source: Image.Image,
    composite: Image.Image,
    scope: CorrectionScope,
    alpha_threshold: int = 8,
) -> np.ndarray:
    src = _as_np_rgba(source)
    comp = _as_np_rgba(composite)
    source_alpha = src[..., 3] > alpha_threshold
    psd_alpha = comp[..., 3] > alpha_threshold

    if scope == "all":
        return np.ones(source_alpha.shape, dtype=bool)
    if scope == "source-alpha":
        if _meaningful_source_alpha(source):
            return source_alpha
        return psd_alpha
    if scope == "union-alpha":
        if _meaningful_source_alpha(source):
            return np.bitwise_or(source_alpha, psd_alpha)
        return psd_alpha
    if scope == "psd-alpha":
        return psd_alpha
    raise ValueError(f"Unsupported correction scope: {scope}")


def compare_images(
    source: Image.Image,
    composite: Image.Image,
    scope_mask: np.ndarray,
    threshold: int,
) -> QualityMetrics:
    src = _as_np_rgba(source)
    comp = _as_np_rgba(composite)
    if src.shape != comp.shape:
        raise ValueError(f"Image size mismatch: source={source.size}, composite={composite.size}")

    rgb_abs = np.abs(src[..., :3].astype(np.int16) - comp[..., :3].astype(np.int16))
    alpha_abs = np.abs(src[..., 3].astype(np.int16) - comp[..., 3].astype(np.int16))
    max_rgb = np.max(rgb_abs, axis=2)
    scoped = scope_mask.astype(bool)
    scope_pixels = int(scoped.sum())

    if scope_pixels:
        scoped_rgb = rgb_abs[scoped]
        scoped_rgb_float = scoped_rgb.astype(np.float64)
        mae_rgb = float(scoped_rgb_float.mean())
        mse_rgb = float(np.mean(scoped_rgb_float * scoped_rgb_float))
        rmse_rgb = math.sqrt(mse_rgb)
        psnr = None if mse_rgb <= 1e-12 else 20.0 * math.log10(255.0 / rmse_rgb)
        max_diff = int(max_rgb[scoped].max())
        mean_alpha_diff = float(alpha_abs[scoped].mean())
        changed_pixels = int(np.count_nonzero(max_rgb[scoped] > threshold))
    else:
        mae_rgb = 0.0
        rmse_rgb = 0.0
        psnr = None
        max_diff = 0
        mean_alpha_diff = 0.0
        changed_pixels = 0

    comp_alpha = comp[..., 3] > 8
    source_alpha = src[..., 3] > 8
    pixels = int(scope_mask.size)

    return QualityMetrics(
        pixels=pixels,
        scope_pixels=scope_pixels,
        changed_pixels=changed_pixels,
        changed_ratio=(changed_pixels / scope_pixels) if scope_pixels else 0.0,
        mae_rgb=mae_rgb,
        rmse_rgb=rmse_rgb,
        psnr_rgb=psnr,
        max_rgb_diff=max_diff,
        mean_alpha_diff=mean_alpha_diff,
        psd_alpha_coverage=float(comp_alpha.mean()),
        source_alpha_coverage=float(source_alpha.mean()),
    )


def make_diff_heatmap(
    source: Image.Image,
    composite: Image.Image,
    scope_mask: np.ndarray,
) -> Image.Image:
    src = _as_np_rgba(source)
    comp = _as_np_rgba(composite)
    rgb_abs = np.abs(src[..., :3].astype(np.int16) - comp[..., :3].astype(np.int16))
    diff = np.max(rgb_abs, axis=2).astype(np.uint8)
    diff[~scope_mask] = 0
    heat_bgr = cv2.applyColorMap(diff, cv2.COLORMAP_MAGMA)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(heat_rgb)


def make_correction_layer(
    source: Image.Image,
    composite: Image.Image,
    scope_mask: np.ndarray,
    threshold: int,
    opacity: int,
) -> Image.Image:
    src = _as_np_rgba(source)
    comp = _as_np_rgba(composite)
    rgb_abs = np.abs(src[..., :3].astype(np.int16) - comp[..., :3].astype(np.int16))
    alpha_abs = np.abs(src[..., 3].astype(np.int16) - comp[..., 3].astype(np.int16))
    changed = np.bitwise_or(np.max(rgb_abs, axis=2) > threshold, alpha_abs > threshold)
    changed = np.bitwise_and(changed, scope_mask)

    correction = np.zeros_like(src)
    correction[..., :3] = src[..., :3]
    correction[..., 3] = changed.astype(np.uint8) * np.uint8(opacity)
    return Image.fromarray(correction, mode="RGBA")


def _layer_canvas(layer, size: tuple[int, int]) -> Image.Image:
    image = layer.topil()
    if image is None:
        return Image.new("RGBA", size, (0, 0, 0, 0))
    image = image.convert("RGBA")
    if image.size == size and layer.left == 0 and layer.top == 0:
        return image
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.alpha_composite(image, (layer.left, layer.top))
    return canvas


def _set_layer_rgba(layer, rgba: np.ndarray) -> None:
    updated = Image.fromarray(rgba.astype(np.uint8), mode="RGBA")
    parent = layer.parent
    name = layer.name
    opacity = layer.opacity
    blend_mode = layer.blend_mode
    index = list(parent).index(layer)
    parent.remove(layer)
    new_layer = parent.create_pixel_layer(updated, name=name, top=0, left=0, opacity=opacity, blend_mode=blend_mode)
    if list(parent).index(new_layer) != index:
        parent.remove(new_layer)
        parent.insert(index, new_layer)


def backfill_visible_pixels(
    psd_path: Path,
    source_path: Path,
    output_path: Path,
    work_dir: Path,
    alpha_threshold: int = 24,
    source_alpha_threshold: int = 8,
) -> BackfillResult:
    psd_path = Path(psd_path)
    source_path = Path(source_path)
    output_path = Path(output_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    psd = PSDImage.open(psd_path)
    source = load_rgba(source_path)
    if source.size != psd.size:
        raise ValueError(f"Source and PSD size mismatch: source={source.size}, psd={psd.size}")

    before_image = flatten_psd_rgba(psd)
    scope_mask = build_scope_mask(source, before_image, "psd-alpha")
    before = compare_images(source, before_image, scope_mask, threshold=6)

    src = _as_np_rgba(source)
    src_visible = src[..., 3] > source_alpha_threshold
    layers = list(iter_visible_pixel_layers(psd))

    alpha_stack = []
    layer_arrays = []
    for layer in layers:
        arr = _as_np_rgba(_layer_canvas(layer, psd.size))
        layer_arrays.append(arr)
        alpha_stack.append(arr[..., 3] > alpha_threshold)

    if alpha_stack:
        coverage_count = np.sum(np.stack(alpha_stack, axis=0), axis=0)
    else:
        coverage_count = np.zeros((psd.size[1], psd.size[0]), dtype=np.uint8)

    stats: list[BackfillLayerStats] = []
    backfilled_pixels = 0
    for layer, arr, alpha_mask in zip(layers, layer_arrays, alpha_stack):
        # First implementation is intentionally conservative: only pixels owned
        # by exactly one visible layer are backfilled. Overlaps, translucent edges,
        # and seams are left for the later uncertain/seam pipeline.
        owned = np.bitwise_and.reduce((alpha_mask, coverage_count == 1, src_visible))
        count = int(np.count_nonzero(owned))
        if count:
            delta = np.abs(src[..., :3].astype(np.int16) - arr[..., :3].astype(np.int16))
            mean_delta = float(delta[owned].mean())
            arr[..., :3][owned] = src[..., :3][owned]
            _set_layer_rgba(layer, arr)
        else:
            mean_delta = 0.0
        backfilled_pixels += count
        stats.append(BackfillLayerStats(layer_name=layer.name, pixels=count, mean_rgb_delta=mean_delta))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp_backfill{output_path.suffix}")
    try:
        psd.save(tmp_path)
        strip_psd_layer_masks(tmp_path, tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    after_image = flatten_psd_rgba(output_path)
    after_scope_mask = build_scope_mask(source, after_image, "psd-alpha")
    after = compare_images(source, after_image, after_scope_mask, threshold=6)

    flatten_before_path = work_dir / "flatten_before.png"
    flatten_after_path = work_dir / "flatten_after.png"
    diff_before_path = work_dir / "diff_before.png"
    diff_after_path = work_dir / "diff_after.png"
    before_image.save(flatten_before_path)
    after_image.save(flatten_after_path)
    make_diff_heatmap(source, before_image, scope_mask).save(diff_before_path)
    make_diff_heatmap(source, after_image, after_scope_mask).save(diff_after_path)

    report_path = work_dir / "backfill_report.json"
    result = BackfillResult(
        source=str(source_path),
        input_psd=str(psd_path),
        output_psd=str(output_path),
        work_dir=str(work_dir),
        layer_count=len(layers),
        backfilled_pixels=backfilled_pixels,
        alpha_threshold=alpha_threshold,
        overlap_policy="unique-layer-visible-pixels-only",
        before=before,
        after=after,
        layers=stats,
        flatten_before=str(flatten_before_path),
        flatten_after=str(flatten_after_path),
        diff_before=str(diff_before_path),
        diff_after=str(diff_after_path),
        report_json=str(report_path),
    )
    report_path.write_text(
        __import__("json").dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def remove_layers_by_name(psd: PSDImage, names: set[str]) -> int:
    removed = 0
    for layer in list(psd):
        if layer.name in names:
            psd.remove(layer)
            removed += 1
    return removed


def add_correction_layer(
    psd_path: Path,
    correction: Image.Image,
    output_path: Path,
    layer_name: str = CORRECTION_LAYER_NAME,
) -> None:
    psd = PSDImage.open(psd_path)
    remove_layers_by_name(psd, {layer_name})
    psd.create_pixel_layer(correction, name=layer_name, top=0, left=0, opacity=255)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    try:
        psd.save(tmp_path)
        strip_psd_layer_masks(tmp_path, tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def enhance_psd_fidelity(
    psd_path: Path,
    source_path: Path,
    output_path: Path,
    work_dir: Path,
    scope: CorrectionScope = "psd-alpha",
    threshold: int = 6,
    opacity: int = 255,
) -> FidelityResult:
    psd_path = Path(psd_path)
    source_path = Path(source_path)
    output_path = Path(output_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    source = load_rgba(source_path)
    base = flatten_psd_rgba(psd_path)
    if source.size != base.size:
        raise ValueError(f"Source and PSD size mismatch: source={source.size}, psd={base.size}")

    scope_mask = build_scope_mask(source, base, scope)
    before = compare_images(source, base, scope_mask, threshold)
    correction = make_correction_layer(source, base, scope_mask, threshold, opacity)
    correction_pixels = int(np.count_nonzero(np.asarray(correction.getchannel("A"))))

    flatten_before_path = work_dir / "flatten_before.png"
    diff_before_path = work_dir / "diff_before.png"
    correction_png_path = work_dir / "correction_layer.png"
    base.save(flatten_before_path)
    make_diff_heatmap(source, base, scope_mask).save(diff_before_path)
    correction.save(correction_png_path)

    add_correction_layer(psd_path, correction, output_path)

    after_image = flatten_psd_rgba(output_path)
    after_scope_mask = build_scope_mask(source, after_image, scope)
    after = compare_images(source, after_image, after_scope_mask, threshold)
    flatten_after_path = work_dir / "flatten_after.png"
    diff_after_path = work_dir / "diff_after.png"
    after_image.save(flatten_after_path)
    make_diff_heatmap(source, after_image, after_scope_mask).save(diff_after_path)

    report_path = work_dir / "fidelity_report.json"
    result = FidelityResult(
        source=str(source_path),
        input_psd=str(psd_path),
        output_psd=str(output_path),
        work_dir=str(work_dir),
        correction_layer=CORRECTION_LAYER_NAME,
        correction_pixels=correction_pixels,
        correction_scope=scope,
        threshold=threshold,
        opacity=opacity,
        before=before,
        after=after,
        flatten_before=str(flatten_before_path),
        flatten_after=str(flatten_after_path),
        diff_before=str(diff_before_path),
        diff_after=str(diff_after_path),
        correction_png=str(correction_png_path),
        report_json=str(report_path),
    )
    report_path.write_text(
        __import__("json").dumps(result.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def infer_see_through_source(psd_path: Path) -> Path | None:
    psd_path = Path(psd_path)
    candidate = psd_path.parent / psd_path.stem / "src_img.png"
    if candidate.exists():
        return candidate
    return None
