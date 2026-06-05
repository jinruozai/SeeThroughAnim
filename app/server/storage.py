from __future__ import annotations

import json
import mimetypes
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO

from fastapi import HTTPException, UploadFile

from app.core.jobs import safe_slug
from app.core.paths import API_ASSETS_DIR, API_BATCHES_DIR, API_EXPORTS_DIR, API_JOBS_DIR, API_PRESETS_DIR, API_QUOTA_DIR


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def make_id(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:12]}"


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata_for_file(path: Path) -> dict[str, Any]:
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    data: dict[str, Any] = {
        "filename": path.name,
        "mime_type": mime_type,
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if mime_type.startswith("image/"):
        try:
            from PIL import Image

            with Image.open(path) as image:
                data["width"] = int(image.width)
                data["height"] = int(image.height)
        except Exception:
            pass
    return data


def create_asset_from_upload(upload: UploadFile) -> dict[str, Any]:
    original_name = upload.filename or "upload.png"
    original_path = Path(original_name)
    suffix = original_path.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(status_code=415, detail=f"Unsupported image type: {suffix or '(none)'}")

    stem = safe_slug(original_path.stem, fallback="upload")
    filename = f"{stem}{suffix}"
    asset_id = make_id("asset")
    asset_dir = API_ASSETS_DIR / asset_id
    asset_dir.mkdir(parents=True, exist_ok=False)
    data_path = asset_dir / filename

    with data_path.open("wb") as output:
        shutil.copyfileobj(upload.file, output)

    asset = {
        "asset_id": asset_id,
        "type": "image",
        "path": str(data_path),
        "created_at": now_iso(),
        "download_url": f"/v1/assets/{asset_id}/download",
        **_metadata_for_file(data_path),
    }
    write_json(asset_dir / "asset.json", asset)
    return asset


def create_asset_from_bytes(data: bytes, *, filename: str, asset_type: str = "image") -> dict[str, Any]:
    original_path = Path(filename or "upload.png")
    suffix = original_path.suffix.lower()
    if asset_type == "image" and suffix not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(status_code=415, detail=f"Unsupported image type: {suffix or '(none)'}")

    asset_id = make_id("asset")
    asset_dir = API_ASSETS_DIR / asset_id
    asset_dir.mkdir(parents=True, exist_ok=False)
    stem = safe_slug(original_path.stem, fallback=asset_type)
    data_path = asset_dir / f"{stem}{suffix or '.bin'}"
    data_path.write_bytes(data)

    asset = {
        "asset_id": asset_id,
        "type": asset_type,
        "path": str(data_path),
        "created_at": now_iso(),
        "download_url": f"/v1/assets/{asset_id}/download",
        **_metadata_for_file(data_path),
    }
    write_json(asset_dir / "asset.json", asset)
    return asset


def create_asset_from_file(path: Path, *, asset_type: str, filename: str | None = None) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)

    asset_id = make_id("asset")
    asset_dir = API_ASSETS_DIR / asset_id
    asset_dir.mkdir(parents=True, exist_ok=False)
    requested_name = Path(filename) if filename else path
    suffix = requested_name.suffix or path.suffix
    stem = safe_slug(requested_name.stem, fallback=asset_type)
    output_name = f"{stem}{suffix}"
    output_path = asset_dir / output_name
    shutil.copy2(path, output_path)

    asset = {
        "asset_id": asset_id,
        "type": asset_type,
        "path": str(output_path),
        "created_at": now_iso(),
        "download_url": f"/v1/assets/{asset_id}/download",
        **_metadata_for_file(output_path),
    }
    write_json(asset_dir / "asset.json", asset)
    return asset


def delete_asset(asset_id: str) -> None:
    get_asset(asset_id)
    asset_dir = (API_ASSETS_DIR / asset_id).resolve()
    root = API_ASSETS_DIR.resolve()
    if root not in asset_dir.parents:
        raise HTTPException(status_code=400, detail="Refusing to delete outside API assets directory.")
    shutil.rmtree(asset_dir)


def _safe_rmtree(path: Path, root: Path) -> int:
    resolved = path.resolve()
    resolved_root = root.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise HTTPException(status_code=400, detail=f"Refusing to delete outside API directory: {resolved}")
    if not resolved.exists():
        return 0
    size = directory_size(resolved)
    shutil.rmtree(resolved)
    return size


def get_asset(asset_id: str) -> dict[str, Any]:
    asset_path = API_ASSETS_DIR / asset_id / "asset.json"
    if not asset_path.exists():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return read_json(asset_path)


def list_assets() -> list[dict[str, Any]]:
    if not API_ASSETS_DIR.exists():
        return []
    assets = []
    for path in sorted(API_ASSETS_DIR.glob("*/asset.json"), reverse=True):
        try:
            assets.append(read_json(path))
        except Exception:
            continue
    return assets


def asset_data_path(asset_id: str) -> Path:
    asset = get_asset(asset_id)
    path = Path(asset["path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Asset file is missing.")
    return path


def create_job(job_type: str, inputs: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    job_id = make_id("job")
    job_dir = API_JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)

    job = {
        "job_id": job_id,
        "type": job_type,
        "status": "created",
        "stage": "created",
        "progress": 0.0,
        "created_at": now_iso(),
        "started_at": None,
        "finished_at": None,
        "inputs": inputs,
        "options": options or {},
        "outputs": {},
        "artifacts": [],
        "stats": {},
        "error": None,
        "job_dir": str(job_dir),
        "status_url": f"/v1/jobs/{job_id}",
    }
    write_job(job)
    write_json(job_dir / "artifacts.json", {"artifacts": []})
    return job


def job_dir(job_id: str) -> Path:
    return API_JOBS_DIR / job_id


def job_json_path(job_id: str) -> Path:
    return job_dir(job_id) / "job.json"


def get_job(job_id: str) -> dict[str, Any]:
    path = job_json_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    return read_json(path)


def write_job(job: dict[str, Any]) -> None:
    write_json(job_json_path(job["job_id"]), job)


def update_job(job_id: str, **updates: Any) -> dict[str, Any]:
    job = get_job(job_id)
    job.update(updates)
    write_job(job)
    return job


def list_jobs() -> list[dict[str, Any]]:
    if not API_JOBS_DIR.exists():
        return []
    jobs = []
    for path in sorted(API_JOBS_DIR.glob("*/job.json"), reverse=True):
        try:
            jobs.append(read_json(path))
        except Exception:
            continue
    return jobs


def filter_jobs(
    jobs: list[dict[str, Any]],
    *,
    status: str | None = None,
    job_type: str | None = None,
) -> list[dict[str, Any]]:
    if status:
        allowed_statuses = {item.strip() for item in status.split(",") if item.strip()}
        jobs = [job for job in jobs if str(job.get("status")) in allowed_statuses]
    if job_type:
        allowed_types = {item.strip() for item in job_type.split(",") if item.strip()}
        jobs = [job for job in jobs if str(job.get("type")) in allowed_types]
    return jobs


def batch_dir(batch_id: str) -> Path:
    return API_BATCHES_DIR / batch_id


def batch_json_path(batch_id: str) -> Path:
    return batch_dir(batch_id) / "batch.json"


def create_batch(
    *,
    batch_type: str,
    options: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    batch_id = make_id("batch")
    directory = batch_dir(batch_id)
    directory.mkdir(parents=True, exist_ok=False)
    batch = {
        "batch_id": batch_id,
        "type": batch_type,
        "status": "created",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "options": options or {},
        "metadata": metadata or {},
        "items": [],
        "summary": {"total": 0, "created": 0, "queued": 0, "running": 0, "succeeded": 0, "failed": 0, "cancelled": 0},
        "batch_dir": str(directory),
        "status_url": f"/v1/batches/{batch_id}",
    }
    write_batch(batch)
    return batch


def get_batch(batch_id: str) -> dict[str, Any]:
    path = batch_json_path(batch_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Batch not found.")
    return read_json(path)


def write_batch(batch: dict[str, Any]) -> None:
    batch["updated_at"] = now_iso()
    write_json(batch_json_path(batch["batch_id"]), batch)


def list_batches() -> list[dict[str, Any]]:
    if not API_BATCHES_DIR.exists():
        return []
    batches = []
    for path in sorted(API_BATCHES_DIR.glob("*/batch.json"), reverse=True):
        try:
            batches.append(read_json(path))
        except Exception:
            continue
    return batches


def paginate(items: list[Any], *, limit: int, offset: int) -> dict[str, Any]:
    total = len(items)
    offset = max(0, int(offset))
    limit = max(1, int(limit))
    return {"items": items[offset : offset + limit], "total": total, "limit": limit, "offset": offset}


def artifacts_path(job_id: str) -> Path:
    return job_dir(job_id) / "artifacts.json"


def list_artifacts(job_id: str) -> list[dict[str, Any]]:
    path = artifacts_path(job_id)
    if not path.exists():
        return []
    return read_json(path).get("artifacts", [])


def add_artifact(
    job_id: str,
    *,
    kind: str,
    path: Path,
    asset_type: str | None = None,
    filename: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)

    artifact_id = make_id("art")
    asset = create_asset_from_file(path, asset_type=asset_type or kind, filename=filename)
    artifact = {
        "artifact_id": artifact_id,
        "job_id": job_id,
        "kind": kind,
        "asset_id": asset["asset_id"],
        "filename": asset["filename"],
        "mime_type": asset["mime_type"],
        "size_bytes": asset["size_bytes"],
        "download_url": f"/v1/artifacts/{artifact_id}/download",
    }
    if metadata:
        artifact["metadata"] = metadata
    artifacts = list_artifacts(job_id)
    artifacts.append(artifact)
    write_json(artifacts_path(job_id), {"artifacts": artifacts})

    job = get_job(job_id)
    job["artifacts"] = artifacts
    outputs = dict(job.get("outputs") or {})
    existing = outputs.get(kind)
    if existing is None:
        outputs[kind] = artifact["download_url"]
    elif isinstance(existing, list):
        existing.append(artifact["download_url"])
    else:
        outputs[kind] = [existing, artifact["download_url"]]
    job["outputs"] = outputs
    write_job(job)
    return artifact


def get_artifact(artifact_id: str) -> dict[str, Any]:
    for job in list_jobs():
        for artifact in job.get("artifacts", []):
            if artifact.get("artifact_id") == artifact_id:
                return artifact
    raise HTTPException(status_code=404, detail="Artifact not found.")


def refresh_asset_metadata(asset_id: str) -> dict[str, Any]:
    asset = get_asset(asset_id)
    path = asset_data_path(asset_id)
    asset.update(_metadata_for_file(path))
    write_json(API_ASSETS_DIR / asset_id / "asset.json", asset)
    return asset


def refresh_artifact_metadata(job_id: str, artifact_id: str) -> dict[str, Any]:
    artifacts = list_artifacts(job_id)
    refreshed: dict[str, Any] | None = None
    for index, artifact in enumerate(artifacts):
        if str(artifact.get("artifact_id")) != str(artifact_id):
            continue
        asset = refresh_asset_metadata(str(artifact["asset_id"]))
        artifact.update(
            {
                "filename": asset["filename"],
                "mime_type": asset["mime_type"],
                "size_bytes": asset["size_bytes"],
            }
        )
        artifacts[index] = artifact
        refreshed = artifact
        break
    if refreshed is None:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    write_json(artifacts_path(job_id), {"artifacts": artifacts})
    job = get_job(job_id)
    job["artifacts"] = artifacts
    write_job(job)
    return refreshed


def write_artifact_json(job_id: str, kind: str, data: dict[str, Any]) -> dict[str, Any]:
    for artifact in list_artifacts(job_id):
        if artifact.get("kind") == kind:
            path = asset_data_path(str(artifact["asset_id"]))
            write_json(path, data)
            return refresh_artifact_metadata(job_id, str(artifact["artifact_id"]))
    raise HTTPException(status_code=404, detail=f"Artifact not found: {kind}")


def artifact_data_path(artifact_id: str) -> Path:
    artifact = get_artifact(artifact_id)
    return asset_data_path(artifact["asset_id"])


def copy_stream_to_path(stream: BinaryIO, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        shutil.copyfileobj(stream, output)


def create_export(
    *,
    job_id: str,
    kind: str,
    path: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    export_id = make_id("export")
    export_dir = API_EXPORTS_DIR / export_id
    export_dir.mkdir(parents=True, exist_ok=False)
    output_path = export_dir / path.name
    shutil.copy2(path, output_path)
    export = {
        "export_id": export_id,
        "job_id": job_id,
        "kind": kind,
        "path": str(output_path),
        "created_at": now_iso(),
        "options": options or {},
        "download_url": f"/v1/exports/{export_id}/download",
        **_metadata_for_file(output_path),
    }
    write_json(export_dir / "export.json", export)
    return export


def get_export(export_id: str) -> dict[str, Any]:
    path = API_EXPORTS_DIR / export_id / "export.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export not found.")
    return read_json(path)


def list_exports() -> list[dict[str, Any]]:
    if not API_EXPORTS_DIR.exists():
        return []
    exports = []
    for path in sorted(API_EXPORTS_DIR.glob("*/export.json"), reverse=True):
        try:
            exports.append(read_json(path))
        except Exception:
            continue
    return exports


def export_data_path(export_id: str) -> Path:
    export = get_export(export_id)
    path = Path(export["path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file is missing.")
    return path


def directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    if path.exists():
        for child in path.rglob("*"):
            if child.is_file():
                try:
                    total += child.stat().st_size
                except OSError:
                    pass
    return total


def _referenced_asset_ids(*, exclude_job_ids: set[str] | None = None) -> set[str]:
    exclude_job_ids = exclude_job_ids or set()
    refs: set[str] = set()
    for job in list_jobs():
        if str(job.get("job_id")) in exclude_job_ids:
            continue
        for value in (job.get("inputs") or {}).values():
            if isinstance(value, str) and value.startswith("asset_"):
                refs.add(value)
        for artifact in job.get("artifacts") or []:
            asset_id = artifact.get("asset_id")
            if isinstance(asset_id, str):
                refs.add(asset_id)
    for export_path in API_EXPORTS_DIR.glob("*/export.json"):
        try:
            export = read_json(export_path)
        except Exception:
            continue
        for value in export.get("options", {}).values():
            if isinstance(value, str) and value.startswith("asset_"):
                refs.add(value)
    return refs


def cleanup_api_storage(*, retention_days: int, dry_run: bool = True) -> dict[str, Any]:
    cutoff = datetime.now(timezone.utc).astimezone() - timedelta(days=max(0, int(retention_days)))
    deletions: list[dict[str, Any]] = []
    bytes_freed = 0
    jobs_to_delete: set[str] = set()

    for job in list_jobs():
        finished = parse_iso(job.get("finished_at")) or parse_iso(job.get("created_at"))
        if finished and finished < cutoff and job.get("status") in {"succeeded", "failed", "cancelled"}:
            jobs_to_delete.add(str(job["job_id"]))
            path = job_dir(job["job_id"])
            size = directory_size(path)
            deletions.append({"kind": "job", "id": job["job_id"], "size_bytes": size})
            if not dry_run:
                bytes_freed += _safe_rmtree(path, API_JOBS_DIR)

    referenced_assets = _referenced_asset_ids(exclude_job_ids=jobs_to_delete)
    for asset_dir in sorted(API_ASSETS_DIR.glob("asset_*")):
        asset_id = asset_dir.name
        asset_json = asset_dir / "asset.json"
        created = None
        if asset_json.exists():
            try:
                created = parse_iso(read_json(asset_json).get("created_at"))
            except Exception:
                created = None
        if asset_id not in referenced_assets and (created is None or created < cutoff):
            size = directory_size(asset_dir)
            deletions.append({"kind": "asset", "id": asset_id, "size_bytes": size})
            if not dry_run:
                bytes_freed += _safe_rmtree(asset_dir, API_ASSETS_DIR)

    for export_dir in sorted(API_EXPORTS_DIR.glob("export_*")):
        export_json = export_dir / "export.json"
        created = None
        if export_json.exists():
            try:
                created = parse_iso(read_json(export_json).get("created_at"))
            except Exception:
                created = None
        if created is None or created < cutoff:
            size = directory_size(export_dir)
            deletions.append({"kind": "export", "id": export_dir.name, "size_bytes": size})
            if not dry_run:
                bytes_freed += _safe_rmtree(export_dir, API_EXPORTS_DIR)

    for batch in list_batches():
        updated = parse_iso(batch.get("updated_at")) or parse_iso(batch.get("created_at"))
        if updated is None or updated < cutoff:
            path = batch_dir(batch["batch_id"])
            size = directory_size(path)
            deletions.append({"kind": "batch", "id": batch["batch_id"], "size_bytes": size})
            if not dry_run:
                bytes_freed += _safe_rmtree(path, API_BATCHES_DIR)

    return {
        "dry_run": dry_run,
        "retention_days": int(retention_days),
        "cutoff": cutoff.isoformat(timespec="seconds"),
        "deleted_count": 0 if dry_run else len(deletions),
        "candidate_count": len(deletions),
        "bytes_freed": bytes_freed,
        "candidates": deletions,
    }


def preset_json_path(preset_id: str) -> Path:
    return API_PRESETS_DIR / f"{safe_slug(preset_id, fallback='preset')}.json"


def write_preset(preset: dict[str, Any]) -> dict[str, Any]:
    preset_id = safe_slug(str(preset.get("preset_id") or preset.get("id") or ""), fallback="")
    if not preset_id:
        preset_id = make_id("preset")
    preset["preset_id"] = preset_id
    preset.setdefault("created_at", now_iso())
    preset["updated_at"] = now_iso()
    write_json(preset_json_path(preset_id), preset)
    return preset


def list_custom_presets() -> list[dict[str, Any]]:
    if not API_PRESETS_DIR.exists():
        return []
    presets = []
    for path in sorted(API_PRESETS_DIR.glob("*.json")):
        try:
            presets.append(read_json(path))
        except Exception:
            continue
    return presets


def get_custom_preset(preset_id: str) -> dict[str, Any] | None:
    path = preset_json_path(preset_id)
    if not path.exists():
        return None
    return read_json(path)


def quota_date() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")


def quota_json_path(principal: str, date: str | None = None) -> Path:
    day = date or quota_date()
    return API_QUOTA_DIR / day / f"{safe_slug(principal, fallback='anonymous')}.json"


def get_quota_usage(principal: str, date: str | None = None) -> dict[str, Any]:
    path = quota_json_path(principal, date)
    if not path.exists():
        return {
            "principal": principal,
            "date": date or quota_date(),
            "counts": {},
            "created_at": None,
            "updated_at": None,
        }
    return read_json(path)


def record_quota_usage(principal: str, *, kind: str = "jobs", amount: int = 1, date: str | None = None) -> dict[str, Any]:
    usage = get_quota_usage(principal, date)
    now = now_iso()
    usage.setdefault("created_at", now)
    if usage["created_at"] is None:
        usage["created_at"] = now
    usage["updated_at"] = now
    counts = dict(usage.get("counts") or {})
    counts[kind] = int(counts.get(kind, 0)) + int(amount)
    usage["counts"] = counts
    write_json(quota_json_path(principal, usage["date"]), usage)
    return usage


def list_quota_usage(date: str | None = None) -> list[dict[str, Any]]:
    root = API_QUOTA_DIR / (date or quota_date())
    if not root.exists():
        return []
    usages = []
    for path in sorted(root.glob("*.json")):
        try:
            usages.append(read_json(path))
        except Exception:
            continue
    return usages


def variants_path(job_id: str) -> Path:
    return job_dir(job_id) / "variants.json"


def list_variants(job_id: str, *, part_id: str | None = None) -> list[dict[str, Any]]:
    path = variants_path(job_id)
    if not path.exists():
        return []
    variants = read_json(path).get("variants", [])
    if part_id is not None:
        variants = [variant for variant in variants if str(variant.get("part_id")) == str(part_id)]
    return variants


def write_variants(job_id: str, variants: list[dict[str, Any]]) -> None:
    write_json(variants_path(job_id), {"variants": variants})


def create_variant(
    job_id: str,
    *,
    part_id: str,
    cutout_asset_id: str,
    label: str | None = None,
    source: str = "imported",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    get_job(job_id)
    get_asset(cutout_asset_id)
    variant_id = make_id("var")
    variant = {
        "variant_id": variant_id,
        "job_id": job_id,
        "part_id": part_id,
        "label": label or variant_id,
        "source": source,
        "status": "candidate",
        "cutout_asset_id": cutout_asset_id,
        "metadata": metadata or {},
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "accepted_at": None,
        "artifacts": {},
    }
    variants = list_variants(job_id)
    variants.append(variant)
    write_variants(job_id, variants)
    return variant


def get_variant(job_id: str, variant_id: str, *, part_id: str | None = None) -> dict[str, Any]:
    for variant in list_variants(job_id, part_id=part_id):
        if str(variant.get("variant_id")) == str(variant_id):
            return variant
    raise HTTPException(status_code=404, detail="Variant not found.")


def update_variant(job_id: str, variant_id: str, **updates: Any) -> dict[str, Any]:
    variants = list_variants(job_id)
    for index, variant in enumerate(variants):
        if str(variant.get("variant_id")) == str(variant_id):
            variant.update(updates)
            variant["updated_at"] = now_iso()
            variants[index] = variant
            write_variants(job_id, variants)
            return variant
    raise HTTPException(status_code=404, detail="Variant not found.")


def delete_variant(job_id: str, variant_id: str, *, part_id: str | None = None) -> dict[str, Any]:
    variants = list_variants(job_id)
    kept = []
    deleted = None
    for variant in variants:
        if str(variant.get("variant_id")) == str(variant_id) and (part_id is None or str(variant.get("part_id")) == str(part_id)):
            deleted = variant
            continue
        kept.append(variant)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Variant not found.")
    write_variants(job_id, kept)
    return deleted
