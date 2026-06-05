from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter

from . import assembly, storage


RegenerateMode = Literal["hidden_only", "hidden_and_seam", "full_part", "visible_source_restore"]


@dataclass(frozen=True)
class PartRegeneratePreparation:
    part_id: str
    mode: str
    output_dir: Path
    paths: dict[str, Path]
    report: dict[str, Any]


def prepare_part_regeneration(
    source_job_id: str,
    part_id: str,
    *,
    output_dir: Path,
    mode: RegenerateMode = "hidden_and_seam",
    seam_radius: int = 8,
    alpha_threshold: int = 8,
    use_visible_original_as_lock: bool = True,
    layer_order: list[str] | None = None,
    prompt: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    strength: float | None = None,
) -> PartRegeneratePreparation:
    payload = assembly.parts_payload(source_job_id)
    part = assembly.find_part(source_job_id, part_id)
    resolved_part_id = str(part["part_id"])
    ordered_ids = _resolve_order(payload, layer_order)
    if resolved_part_id not in ordered_ids:
        raise ValueError(f"Part not present in layer order: {resolved_part_id}")

    target_mask = _load_part_alpha(source_job_id, part, alpha_threshold)
    above_mask = np.zeros_like(target_mask, dtype=bool)
    target_index = ordered_ids.index(resolved_part_id)
    parts_by_id = {str(item.get("part_id")): item for item in payload.get("parts") or []}
    for above_id in ordered_ids[target_index + 1 :]:
        above_part = parts_by_id.get(above_id)
        if above_part:
            above_mask |= _load_part_alpha(source_job_id, above_part, alpha_threshold)

    hidden_mask = target_mask & above_mask
    visible_mask = target_mask & ~above_mask
    seam_mask = _dilate(hidden_mask, max(0, int(seam_radius))) & target_mask & ~hidden_mask
    if mode == "hidden_only":
        generation_mask = hidden_mask
    elif mode == "hidden_and_seam":
        generation_mask = hidden_mask | seam_mask
    elif mode == "full_part":
        generation_mask = target_mask
    elif mode == "visible_source_restore":
        generation_mask = visible_mask
    else:
        raise ValueError(f"Unsupported regenerate mode: {mode}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "full_part_mask": output_dir / "full_part_mask.png",
        "visible_mask": output_dir / "visible_mask.png",
        "hidden_mask": output_dir / "hidden_mask.png",
        "seam_mask": output_dir / "seam_mask.png",
        "generation_mask": output_dir / "generation_mask.png",
        "lock_mask": output_dir / "lock_mask.png",
        "context_cutout": output_dir / "context_cutout.png",
        "report": output_dir / "part_regenerate_prepare.json",
    }

    _save_mask(target_mask, paths["full_part_mask"])
    _save_mask(visible_mask, paths["visible_mask"])
    _save_mask(hidden_mask, paths["hidden_mask"])
    _save_mask(seam_mask, paths["seam_mask"])
    _save_mask(generation_mask, paths["generation_mask"])
    _save_mask(visible_mask if use_visible_original_as_lock else np.zeros_like(target_mask, dtype=bool), paths["lock_mask"])

    cutout = _load_part_cutout(source_job_id, part)
    context = _context_cutout(cutout, generation_mask)
    visible_source_path = _visible_source_cutout(source_job_id, visible_mask, output_dir) if use_visible_original_as_lock else None
    if visible_source_path:
        paths["visible_source_cutout"] = visible_source_path
        context = _apply_visible_source(context, visible_source_path, visible_mask)
        context.save(paths["context_cutout"])
    else:
        context.save(paths["context_cutout"])

    counts = {
        "full_part_pixels": int(target_mask.sum()),
        "visible_pixels": int(visible_mask.sum()),
        "hidden_pixels": int(hidden_mask.sum()),
        "seam_pixels": int(seam_mask.sum()),
        "generation_pixels": int(generation_mask.sum()),
    }
    report = {
        "source_job_id": source_job_id,
        "part_id": resolved_part_id,
        "mode": mode,
        "engine": "prepare",
        "ai_provider": None,
        "layer_order": ordered_ids,
        "alpha_threshold": int(alpha_threshold),
        "seam_radius": int(seam_radius),
        "use_visible_original_as_lock": bool(use_visible_original_as_lock),
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "strength": strength,
        "counts": counts,
        "notes": _notes(counts, mode),
        "paths": {key: str(path) for key, path in paths.items()},
    }
    storage.write_json(paths["report"], report)
    return PartRegeneratePreparation(part_id=resolved_part_id, mode=mode, output_dir=output_dir, paths=paths, report=report)


def _resolve_order(payload: dict[str, Any], layer_order: list[str] | None) -> list[str]:
    parts = sorted(payload.get("parts") or [], key=lambda part: int(part.get("index", 0)))
    by_id = {str(part.get("part_id")): part for part in parts}
    by_name = {str(part.get("name")): part for part in parts}
    raw_order = layer_order or payload.get("layer_order")
    if raw_order:
        ordered = []
        seen = set()
        for item in raw_order:
            key = str(item)
            part = by_id.get(key) or by_name.get(key)
            if part and str(part.get("part_id")) not in seen:
                ordered.append(str(part.get("part_id")))
                seen.add(str(part.get("part_id")))
        ordered.extend(str(part.get("part_id")) for part in parts if str(part.get("part_id")) not in seen)
        return ordered
    return [str(part.get("part_id")) for part in parts]


def _load_part_alpha(source_job_id: str, part: dict[str, Any], threshold: int) -> np.ndarray:
    artifacts = part.get("artifacts") or {}
    artifact_id = artifacts.get("alpha") or artifacts.get("mask") or artifacts.get("cutout")
    if not artifact_id:
        raise ValueError(f"Part alpha/mask/cutout missing: {part.get('part_id')}")
    artifact = storage.get_artifact(str(artifact_id))
    image = Image.open(storage.asset_data_path(artifact["asset_id"]))
    if image.mode == "RGBA":
        image = image.getchannel("A")
    else:
        image = image.convert("L")
    return np.asarray(image, dtype=np.uint8) > int(threshold)


def _load_part_cutout(source_job_id: str, part: dict[str, Any]) -> Image.Image:
    artifact_id = (part.get("artifacts") or {}).get("cutout")
    if not artifact_id:
        raise ValueError(f"Part cutout missing: {part.get('part_id')}")
    artifact = storage.get_artifact(str(artifact_id))
    return Image.open(storage.asset_data_path(artifact["asset_id"])).convert("RGBA")


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    image = image.filter(ImageFilter.MaxFilter(radius * 2 + 1))
    return np.asarray(image, dtype=np.uint8) > 0


def _save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def _context_cutout(cutout: Image.Image, generation_mask: np.ndarray) -> Image.Image:
    rgba = np.array(cutout.convert("RGBA"), dtype=np.uint8)
    if generation_mask.shape != rgba.shape[:2]:
        raise ValueError(f"Generation mask size {generation_mask.shape[::-1]} does not match cutout size {cutout.size}")
    rgba[generation_mask] = [0, 0, 0, 0]
    return Image.fromarray(rgba, mode="RGBA")


def _visible_source_cutout(source_job_id: str, visible_mask: np.ndarray, output_dir: Path) -> Path | None:
    source_job = storage.get_job(source_job_id)
    image_asset_id = (source_job.get("inputs") or {}).get("image")
    if not image_asset_id:
        return None
    source = Image.open(storage.asset_data_path(str(image_asset_id))).convert("RGBA")
    if source.size != (int(visible_mask.shape[1]), int(visible_mask.shape[0])):
        return None
    rgba = np.array(source, dtype=np.uint8)
    rgba[~visible_mask, 3] = 0
    path = output_dir / "visible_source_cutout.png"
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


def _apply_visible_source(context: Image.Image, visible_source_path: Path, visible_mask: np.ndarray) -> Image.Image:
    context_rgba = np.array(context.convert("RGBA"), dtype=np.uint8)
    visible_rgba = np.array(Image.open(visible_source_path).convert("RGBA"), dtype=np.uint8)
    context_rgba[visible_mask] = visible_rgba[visible_mask]
    return Image.fromarray(context_rgba, mode="RGBA")


def _notes(counts: dict[str, int], mode: str) -> list[str]:
    notes = []
    if counts["hidden_pixels"] == 0 and mode in {"hidden_only", "hidden_and_seam"}:
        notes.append("No occluded pixels were inferred for this part from the current layer order.")
    if counts["generation_pixels"] == 0:
        notes.append("Generation mask is empty; use full_part mode or adjust layer order if regeneration is still desired.")
    return notes
