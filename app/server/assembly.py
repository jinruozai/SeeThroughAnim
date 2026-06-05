from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import HTTPException

from app.core.fidelity import flatten_psd_rgba
from app.core.psd_rebuild import PsdLayerSource, rebuild_psd_from_cutouts

from . import storage


def artifact_by_kind(job_id: str, kind: str) -> dict[str, Any]:
    for artifact in storage.list_artifacts(job_id):
        if artifact.get("kind") == kind:
            return artifact
    raise HTTPException(status_code=404, detail=f"Artifact not found: {kind}")


def artifact_json(job_id: str, kind: str) -> dict[str, Any]:
    artifact = artifact_by_kind(job_id, kind)
    path = storage.asset_data_path(artifact["asset_id"])
    return storage.read_json(path)


def parts_payload(job_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    return artifact_json(job_id, "parts")


def find_part(job_id: str, part_id: str) -> dict[str, Any]:
    payload = parts_payload(job_id)
    decoded = unquote(part_id)
    parts = payload.get("parts") or []
    if isinstance(payload.get("parts_by_id"), dict):
        part = payload["parts_by_id"].get(decoded)
        if part:
            return part
    for part in parts:
        if str(part.get("part_id")) == decoded or str(part.get("name")) == decoded or str(part.get("index")) == decoded:
            return part
    raise HTTPException(status_code=404, detail=f"Part not found: {decoded}")


def part_artifact(job_id: str, part_id: str, role: str) -> dict[str, Any]:
    part = find_part(job_id, part_id)
    artifact_id = (part.get("artifacts") or {}).get(role)
    if not artifact_id:
        raise HTTPException(status_code=404, detail=f"Part {role} not found.")
    return storage.get_artifact(artifact_id)


def update_part_metadata(
    job_id: str,
    part_id: str,
    *,
    name: str | None = None,
    tag: str | None = None,
    visible: bool | None = None,
    locked: bool | None = None,
    metadata: dict[str, Any] | None = None,
    replace_metadata: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = parts_payload(job_id)
    decoded = unquote(part_id)
    parts = list(payload.get("parts") or [])
    target_index = None
    for index, part in enumerate(parts):
        if str(part.get("part_id")) == decoded or str(part.get("name")) == decoded or str(part.get("index")) == decoded:
            target_index = index
            break
    if target_index is None:
        raise HTTPException(status_code=404, detail=f"Part not found: {decoded}")

    part = dict(parts[target_index])
    if name is not None:
        cleaned = str(name).strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Part name cannot be empty.")
        part["name"] = cleaned
    if tag is not None:
        cleaned = str(tag).strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Part tag cannot be empty.")
        part["tag"] = cleaned
    if visible is not None:
        part["visible"] = bool(visible)
    if locked is not None:
        part["locked"] = bool(locked)
    if metadata is not None:
        part["metadata"] = dict(metadata) if replace_metadata else {**dict(part.get("metadata") or {}), **dict(metadata)}

    edits = list(part.get("edits") or [])
    edits.append(
        {
            "type": "part.patch",
            "updated_at": storage.now_iso(),
            "fields": [
                field
                for field, value in {
                    "name": name,
                    "tag": tag,
                    "visible": visible,
                    "locked": locked,
                    "metadata": metadata,
                }.items()
                if value is not None
            ],
        }
    )
    part["edits"] = edits
    parts[target_index] = part

    payload["parts"] = parts
    payload["parts_by_id"] = {str(item.get("part_id")): item for item in parts}
    payload["updated_at"] = storage.now_iso()
    storage.write_artifact_json(job_id, "parts", payload)
    return payload, part


def resolve_layer_sources(
    job_id: str,
    layer_ids: list[str] | None,
    *,
    append_missing: bool = True,
) -> tuple[list[PsdLayerSource], tuple[int, int], list[str]]:
    payload = parts_payload(job_id)
    parts = sorted(payload.get("parts") or [], key=lambda part: int(part.get("index", 0)))
    by_id = {str(part.get("part_id")): part for part in parts}
    if layer_ids is None:
        ordered = [part for part in parts if part.get("visible", True) is not False]
    else:
        ordered = []
        seen = set()
        for layer_id in layer_ids:
            decoded = unquote(str(layer_id))
            part = by_id.get(decoded)
            if not part:
                raise HTTPException(status_code=400, detail=f"Unknown layer part_id: {decoded}")
            ordered.append(part)
            seen.add(decoded)
        if append_missing:
            ordered.extend(part for part in parts if str(part.get("part_id")) not in seen and part.get("visible", True) is not False)
        else:
            missing = [
                str(part.get("part_id"))
                for part in parts
                if str(part.get("part_id")) not in seen and part.get("visible", True) is not False
            ]
            if missing:
                raise HTTPException(status_code=400, detail=f"Layer order is missing parts: {missing}")

    sources = []
    canvas_size: tuple[int, int] | None = None
    resolved_ids = []
    for part in ordered:
        artifact_id = (part.get("artifacts") or {}).get("cutout")
        if not artifact_id:
            raise HTTPException(status_code=404, detail=f"Cutout missing for part: {part.get('part_id')}")
        artifact = storage.get_artifact(artifact_id)
        asset = storage.get_asset(artifact["asset_id"])
        if canvas_size is None:
            canvas_size = (int(asset.get("width", 0)), int(asset.get("height", 0)))
        sources.append(PsdLayerSource(name=str(part.get("name") or part.get("part_id")), path=storage.asset_data_path(artifact["asset_id"])))
        resolved_ids.append(str(part.get("part_id")))

    if canvas_size is None or not all(canvas_size):
        raise HTTPException(status_code=400, detail="Could not resolve PSD canvas size from part cutouts.")
    return sources, canvas_size, resolved_ids


def rebuild_psd_for_job(
    source_job_id: str,
    sources: list[PsdLayerSource],
    canvas_size: tuple[int, int],
    filename: str,
    order: list[str],
    *,
    artifact_job_id: str | None = None,
) -> dict[str, Any]:
    owner_job_id = artifact_job_id or source_job_id
    output_name = Path(filename or "rebuilt.psd").name
    if not output_name.lower().endswith(".psd"):
        output_name += ".psd"
    rebuild_dir = storage.job_dir(owner_job_id) / "layer_rebuilds" / storage.make_id("rebuild")
    psd_path = rebuild_dir / output_name
    preview_path = rebuild_dir / f"{Path(output_name).stem}_preview.png"
    report_path = rebuild_dir / "layer_rebuild.json"

    rebuild_psd_from_cutouts(sources, canvas_size=canvas_size, output_path=psd_path)
    preview = flatten_psd_rgba(psd_path)
    preview.save(preview_path)
    storage.write_json(
        report_path,
        {
            "source_job_id": source_job_id,
            "artifact_job_id": owner_job_id,
            "order": order,
            "canvas_size": list(canvas_size),
            "psd": str(psd_path),
            "preview": str(preview_path),
        },
    )
    return {
        "psd": storage.add_artifact(owner_job_id, kind="rebuilt_psd", path=psd_path, asset_type="psd"),
        "preview": storage.add_artifact(owner_job_id, kind="rebuilt_preview", path=preview_path, asset_type="preview"),
        "metadata": storage.add_artifact(
            owner_job_id,
            kind="layer_rebuild",
            path=report_path,
            asset_type="metadata",
            filename="layer_rebuild.json",
        ),
    }


def resolve_variant_rebuild_sources(job_id: str, part_id: str, variant: dict[str, Any]) -> tuple[list[PsdLayerSource], tuple[int, int], list[str]]:
    sources, canvas_size, order = resolve_layer_sources(job_id, None, append_missing=True)
    target = unquote(str(part_id))
    variant_asset = storage.get_asset(str(variant["cutout_asset_id"]))
    variant_size = (int(variant_asset.get("width", 0)), int(variant_asset.get("height", 0)))
    if variant_size != canvas_size:
        raise HTTPException(
            status_code=400,
            detail=f"Variant cutout size must match canvas size: variant={variant_size}, canvas={canvas_size}",
        )
    variant_path = storage.asset_data_path(str(variant["cutout_asset_id"]))
    replaced = False
    updated_sources = []
    for source, layer_id in zip(sources, order):
        if layer_id == target:
            updated_sources.append(PsdLayerSource(name=source.name, path=variant_path))
            replaced = True
        else:
            updated_sources.append(source)
    if not replaced:
        raise HTTPException(status_code=404, detail=f"Part not found in layer order: {target}")
    return updated_sources, canvas_size, order
