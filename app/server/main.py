from __future__ import annotations

import asyncio
import contextvars
import hashlib
import io
import json
import mimetypes
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, File, Form, HTTPException, Query, Request as FastAPIRequest, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.background import preprocess_green_background
from app.core.fidelity import backfill_visible_pixels, enhance_psd_fidelity, infer_see_through_source
from app.core.jobs import create_job_dir, read_json, write_json
from app.core.masks import compose_masks, inpaint_image, refine_mask, split_mask
from app.core.paths import API_ASSETS_DIR, API_BATCHES_DIR, API_DIR, API_EXPORTS_DIR, API_JOBS_DIR, API_PRESETS_DIR, API_QUOTA_DIR, JOBS_DIR, project_path

from . import ai_provider, assembly, storage
from .config import API_KEY_ENV, get_config
from .worker import SUPPORTED_JOB_TYPES, QueueFullError, worker


app = FastAPI(title="SeeThrough API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent / "static"
PUBLIC_PATHS = {"/", "/health", "/v1/health", "/docs", "/redoc", "/openapi.json"}
PUBLIC_PREFIXES = {"/docs/", "/redoc/", "/ui/"}
MAX_REMOTE_ASSET_BYTES = 50 * 1024 * 1024
REQUEST_ID_CTX: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)


@app.middleware("http")
async def request_context_and_auth(request: FastAPIRequest, call_next):
    request_id = _request_id_from_header(request.headers.get("x-request-id"))
    token = REQUEST_ID_CTX.set(request_id)
    api_key = os.environ.get(API_KEY_ENV)
    path = request.url.path
    is_public = path in PUBLIC_PATHS or any(path.startswith(prefix) for prefix in PUBLIC_PREFIXES)
    try:
        if api_key and request.method != "OPTIONS" and not is_public:
            auth = request.headers.get("authorization", "")
            bearer = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
            supplied = request.headers.get("x-api-key") or bearer
            if supplied != api_key:
                return _error_response(
                    status_code=401,
                    code="unauthorized",
                    message="Missing or invalid API key.",
                )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        REQUEST_ID_CTX.reset(token)


def _request_id_from_header(value: str | None) -> str:
    if value:
        cleaned = "".join(char for char in value.strip() if char.isalnum() or char in {"-", "_", "."})
        if cleaned:
            return cleaned[:128]
    return f"req_{uuid.uuid4().hex}"


def _current_request_id() -> str:
    request_id = REQUEST_ID_CTX.get()
    if request_id:
        return request_id
    return f"req_{uuid.uuid4().hex}"


if WEB_DIR.exists():
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")


@app.get("/")
def web_app() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI is not available.")
    return FileResponse(index_path)


def _error_code_for_status(status_code: int) -> str:
    if status_code == 400:
        return "invalid_request"
    if status_code == 401:
        return "unauthorized"
    if status_code == 404:
        return "not_found"
    if status_code == 409:
        return "conflict"
    if status_code == 413:
        return "payload_too_large"
    if status_code == 415:
        return "unsupported_media_type"
    if status_code == 422:
        return "invalid_request"
    if status_code == 429:
        return "rate_limited"
    if status_code == 503:
        return "service_unavailable"
    if status_code >= 500:
        return "internal_error"
    return "error"


def _error_response(*, status_code: int, code: str, message: str, details: Any | None = None) -> JSONResponse:
    request_id = _current_request_id()
    response = JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            },
            "request_id": request_id,
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: FastAPIRequest, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict):
        code = str(detail.get("code") or _error_code_for_status(exc.status_code))
        message = str(detail.get("message") or detail.get("detail") or code)
        details = {key: value for key, value in detail.items() if key not in {"code", "message", "detail"}}
    else:
        code = _error_code_for_status(exc.status_code)
        message = str(detail or code)
        details = {}
    return _error_response(status_code=exc.status_code, code=code, message=message, details=details)


@app.exception_handler(StarletteHTTPException)
async def starlette_exception_handler(_request: FastAPIRequest, exc: StarletteHTTPException) -> JSONResponse:
    code = _error_code_for_status(exc.status_code)
    return _error_response(status_code=exc.status_code, code=code, message=str(exc.detail or code))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: FastAPIRequest, exc: RequestValidationError) -> JSONResponse:
    return _error_response(
        status_code=422,
        code="invalid_request",
        message="Request validation failed.",
        details={"errors": exc.errors()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: FastAPIRequest, exc: Exception) -> JSONResponse:
    return _error_response(
        status_code=500,
        code="internal_error",
        message=str(exc),
    )


class JobCreateRequest(BaseModel):
    type: str = Field(..., description="Job type, for example decompose.full.")
    inputs: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None


class BatchItemRequest(BaseModel):
    item_id: str | None = None
    asset_id: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchCreateRequest(BaseModel):
    type: str = Field("decompose.full", description="Job type to create for every item.")
    items: list[BatchItemRequest] = Field(..., min_length=1, max_length=1000)
    options: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None
    continue_on_error: bool = True


class AssetFromUrlRequest(BaseModel):
    url: str = Field(..., description="HTTP(S) URL of an image.")
    filename: str | None = Field(None, description="Optional filename override.")
    max_bytes: int = Field(MAX_REMOTE_ASSET_BYTES, ge=1, le=MAX_REMOTE_ASSET_BYTES)


class ExportRequest(BaseModel):
    format: Literal[
        "package_zip",
        "masks_zip",
        "layer_pngs_zip",
        "diagnostics_zip",
        "psd",
        "preview",
    ] = "package_zip"
    include: list[str] = Field(default_factory=list)


class BatchExportRequest(BaseModel):
    format: Literal[
        "package_zip",
        "psd_zip",
        "previews_zip",
        "masks_zip",
        "layer_pngs_zip",
        "diagnostics_zip",
    ] = "package_zip"
    include: list[str] = Field(default_factory=list)
    succeeded_only: bool = True
    filename: str = "batch_export.zip"


class MaskComposeRequest(BaseModel):
    masks: list[str] = Field(..., min_length=1)
    operation: Literal["union", "intersection", "subtract", "xor"] = "union"
    threshold: int = Field(0, ge=0, le=255)
    invert: bool = False
    filename: str | None = "composed_mask.png"


class MaskRefineRequest(BaseModel):
    mask: str
    threshold: int = Field(0, ge=0, le=255)
    dilate: int = Field(0, ge=0, le=64)
    erode: int = Field(0, ge=0, le=64)
    blur_radius: float = Field(0.0, ge=0.0, le=128.0)
    invert: bool = False
    binarize: bool = True
    remove_small_components: int = Field(0, ge=0)
    filename: str | None = "refined_mask.png"


class MaskSplitRequest(BaseModel):
    mask: str
    threshold: int = Field(0, ge=0, le=255)
    min_area: int = Field(16, ge=1)
    max_components: int = Field(64, ge=1, le=512)


class MaskExportRequest(BaseModel):
    masks: list[str] = Field(..., min_length=1)
    filename: str = "masks.zip"


class EditInpaintRequest(BaseModel):
    image: str
    mask: str
    engine: Literal["opencv", "ai"] = "opencv"
    algorithm: Literal["telea", "ns"] = "telea"
    radius: float = Field(3.0, gt=0.0, le=128.0)
    threshold: int = Field(0, ge=0, le=255)
    prompt: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    strength: float = Field(0.65, ge=0.0, le=1.0)
    provider_options: dict[str, Any] = Field(default_factory=dict)
    async_job: bool = True


class WorkflowDecomposeRequest(BaseModel):
    image: str
    options: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None


class WorkflowAnalyzeRequest(BaseModel):
    image: str
    outputs: list[str] = Field(default_factory=lambda: ["parts", "masks", "depth", "diagnostics"])
    options: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None


class WorkflowExportRequest(ExportRequest):
    job_id: str


class WorkflowAssembleRequest(BaseModel):
    job_id: str
    layers: list[str] | None = None
    append_missing: bool = True
    filename: str = "assembled.psd"
    webhook_url: str | None = None


class WorkflowLayerOrderRequest(BaseModel):
    job_id: str
    layers: list[str] | None = None
    append_missing: bool = True
    webhook_url: str | None = None


class LayerOrderRequest(BaseModel):
    layers: list[str] = Field(..., min_length=1, description="Layer part IDs from bottom to top.")
    append_missing: bool = True
    rebuild_psd: bool = True


class LayerRebuildRequest(BaseModel):
    layers: list[str] | None = Field(None, description="Optional layer part IDs from bottom to top.")
    filename: str = "rebuilt.psd"


class PartUpdateRequest(BaseModel):
    name: str | None = None
    tag: str | None = None
    visible: bool | None = None
    locked: bool | None = None
    metadata: dict[str, Any] | None = None
    replace_metadata: bool = False


class PartVariantCreateRequest(BaseModel):
    cutout_asset_id: str
    label: str | None = None
    source: str = "imported"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PartRegenerateRequest(BaseModel):
    mode: Literal["hidden_only", "hidden_and_seam", "full_part", "visible_source_restore"] = "hidden_and_seam"
    engine: Literal["prepare", "ai"] = "prepare"
    prompt: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    strength: float = Field(0.65, ge=0.0, le=1.0)
    seam_radius: int = Field(8, ge=0, le=128)
    alpha_threshold: int = Field(8, ge=0, le=255)
    use_visible_original_as_lock: bool = True
    layer_order: list[str] | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None


class PartVariantAcceptRequest(BaseModel):
    rebuild_psd: bool = True
    create_version: bool = True
    filename: str = "variant_accepted.psd"


class PresetCreateRequest(BaseModel):
    preset_id: str | None = None
    name: str
    description: str | None = None
    category: str = "custom"
    options: dict[str, Any] = Field(default_factory=dict)


class CleanupRequest(BaseModel):
    retention_days: int | None = Field(None, ge=0, le=3650)
    dry_run: bool = True


class EnhancePsdRequest(BaseModel):
    psd_path: str = Field(..., description="Path to the PSD to enhance.")
    source_path: str | None = Field(None, description="Source image path. Defaults to <psd stem>/src_img.png.")
    output_path: str | None = Field(None, description="Output PSD path. Defaults to a new workspace/jobs directory.")
    job_dir: str | None = Field(None, description="Diagnostics/job directory.")
    scope: Literal["psd-alpha", "source-alpha", "union-alpha", "all"] = "psd-alpha"
    threshold: int = Field(6, ge=0, le=255)
    opacity: int = Field(255, ge=0, le=255)
    overwrite: bool = False


class BackfillVisibleRequest(BaseModel):
    psd_path: str = Field(..., description="Path to the PSD to backfill.")
    source_path: str | None = Field(None, description="Source image path. Defaults to <psd stem>/src_img.png.")
    output_path: str | None = Field(None, description="Output PSD path. Defaults to a new workspace/jobs directory.")
    job_dir: str | None = Field(None, description="Diagnostics/job directory.")
    alpha_threshold: int = Field(24, ge=0, le=255)
    source_alpha_threshold: int = Field(8, ge=0, le=255)
    overwrite: bool = False


class RemoveGreenBackgroundRequest(BaseModel):
    source_path: str = Field(..., description="Source image path.")
    output_path: str | None = Field(None, description="Output PNG path. Defaults to a new workspace/jobs directory.")
    job_dir: str | None = Field(None, description="Diagnostics/job directory.")
    mode: Literal["auto", "green", "none"] = "auto"
    t0: float = 24.0
    t1: float = 95.0
    feather: float = 0.8
    despill: float = 0.75
    overwrite: bool = False


@app.on_event("startup")
async def startup() -> None:
    API_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    API_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    API_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    API_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    API_QUOTA_DIR.mkdir(parents=True, exist_ok=True)
    API_BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    config = get_config()
    if config.cleanup_on_startup:
        storage.cleanup_api_storage(retention_days=config.retention_days, dry_run=False)
    worker.start()


@app.on_event("shutdown")
async def shutdown() -> None:
    await worker.stop()


def ok(data: Any) -> dict[str, Any]:
    return {"data": data, "request_id": _current_request_id()}


def _public_asset(asset: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in asset.items() if key != "path"}


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    public = dict(job)
    public.pop("job_dir", None)
    public.pop("command", None)
    result = public.get("result")
    if isinstance(result, dict):
        result = dict(result)
        result.pop("output_dir", None)
        result.pop("saved_dir", None)
        result.pop("psd_path", None)
        result.pop("preview_path", None)
        public["result"] = result
    return public


def _public_batch(batch: dict[str, Any]) -> dict[str, Any]:
    public = {key: value for key, value in batch.items() if key != "batch_dir"}
    summary = {"total": len(public.get("items") or []), "created": 0, "queued": 0, "running": 0, "succeeded": 0, "failed": 0, "cancelled": 0}
    items = []
    for item in public.get("items") or []:
        item_public = dict(item)
        job_id = item_public.get("job_id")
        if job_id:
            try:
                job = storage.get_job(str(job_id))
                item_public["job_status"] = job.get("status")
                item_public["job_stage"] = job.get("stage")
                item_public["job_progress"] = job.get("progress")
                item_public["status"] = job.get("status")
            except Exception:
                item_public["status"] = "failed"
                item_public["error"] = {"code": "job_missing", "message": "Batch job is missing."}
        status = str(item_public.get("status") or "created")
        if status in summary:
            summary[status] += 1
        items.append(item_public)
    if summary["total"] == 0:
        batch_status = "empty"
    elif summary["running"] or summary["queued"] or summary["created"]:
        batch_status = "running"
    elif summary["failed"] and summary["failed"] == summary["total"]:
        batch_status = "failed"
    elif summary["cancelled"] and summary["cancelled"] == summary["total"]:
        batch_status = "cancelled"
    elif summary["failed"] or summary["cancelled"]:
        batch_status = "partial"
    else:
        batch_status = "succeeded"
    public["items"] = items
    public["summary"] = summary
    public["status"] = batch_status
    return public


def _select_batch_artifacts(batch: dict[str, Any], request: BatchExportRequest) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    selected: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    include_set = {str(item) for item in request.include if str(item)}
    for item in _public_batch(batch).get("items") or []:
        job_id = item.get("job_id")
        if not job_id:
            continue
        job = storage.get_job(str(job_id))
        if request.succeeded_only and job.get("status") != "succeeded":
            continue
        for artifact in storage.list_artifacts(str(job_id)):
            kind = str(artifact.get("kind") or "")
            if include_set and kind not in include_set:
                continue
            if request.format == "package_zip":
                pass
            elif request.format == "psd_zip" and kind not in {"psd", "rebuilt_psd", "depth_psd"}:
                continue
            elif request.format == "previews_zip" and kind not in {"preview", "rebuilt_preview"}:
                continue
            elif request.format == "masks_zip" and kind not in {"part_mask", "part_alpha", "part_depth"}:
                continue
            elif request.format == "layer_pngs_zip" and kind not in {"part_cutout", "part_regenerate_context_cutout", "part_regenerate_generated_cutout"}:
                continue
            elif request.format == "diagnostics_zip" and kind not in {
                "metadata",
                "parts",
                "diagnostics",
                "layer_order",
                "part_salvage",
                "instance_split",
                "stats",
                "stdout_log",
                "stderr_log",
                "part_regenerate_prepare",
            }:
                continue
            selected.append((item, job, artifact))
    return selected


def _zip_batch_export(batch: dict[str, Any], request: BatchExportRequest) -> Path:
    selected = _select_batch_artifacts(batch, request)
    if not selected:
        raise HTTPException(status_code=404, detail="No artifacts available for this batch export.")

    output_name = Path(request.filename or "batch_export.zip").name
    if not output_name.lower().endswith(".zip"):
        output_name += ".zip"
    export_dir = storage.batch_dir(batch["batch_id"]) / "exports" / storage.make_id("batch_export")
    export_dir.mkdir(parents=True, exist_ok=True)
    zip_path = export_dir / output_name
    manifest = {
        "batch": _public_batch(batch),
        "format": request.format,
        "include": request.include,
        "succeeded_only": request.succeeded_only,
        "artifacts": [],
    }
    used_names: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item, job, artifact in selected:
            path = storage.asset_data_path(artifact["asset_id"])
            kind = str(artifact.get("kind") or "artifact")
            item_id = str(item.get("item_id") or item.get("index") or "item")
            filename = Path(str(artifact.get("filename") or path.name)).name
            arcname = f"{item_id}/{job['job_id']}/{kind}/{filename}"
            if arcname in used_names:
                arcname = f"{item_id}/{job['job_id']}/{kind}/{artifact['artifact_id']}_{filename}"
            used_names.add(arcname)
            archive.write(path, arcname=arcname)
            manifest["artifacts"].append(
                {
                    "batch_id": batch["batch_id"],
                    "item_id": item_id,
                    "job_id": job["job_id"],
                    "artifact_id": artifact["artifact_id"],
                    "kind": kind,
                    "filename": filename,
                    "archive_path": arcname,
                }
            )
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return zip_path


def _artifact_by_kind(job_id: str, kind: str) -> dict[str, Any]:
    return assembly.artifact_by_kind(job_id, kind)


def _artifact_file_response(artifact: dict[str, Any], *, filename: str | None = None) -> FileResponse:
    path = storage.asset_data_path(artifact["asset_id"])
    return FileResponse(
        path,
        media_type=artifact.get("mime_type") or "application/octet-stream",
        filename=filename or artifact.get("filename") or path.name,
    )


def _artifact_json(job_id: str, kind: str) -> dict[str, Any]:
    return assembly.artifact_json(job_id, kind)


def _parts_payload(job_id: str) -> dict[str, Any]:
    return assembly.parts_payload(job_id)


def _find_part(job_id: str, part_id: str) -> dict[str, Any]:
    return assembly.find_part(job_id, part_id)


def _part_artifact(job_id: str, part_id: str, role: str) -> dict[str, Any]:
    return assembly.part_artifact(job_id, part_id, role)


def _resolve_layer_sources(
    job_id: str,
    layer_ids: list[str] | None,
    *,
    append_missing: bool = True,
) -> tuple[list[Any], tuple[int, int], list[str]]:
    return assembly.resolve_layer_sources(job_id, layer_ids, append_missing=append_missing)


def _rebuild_psd_for_job(job_id: str, sources: list[Any], canvas_size: tuple[int, int], filename: str, order: list[str]) -> dict[str, Any]:
    return assembly.rebuild_psd_for_job(job_id, sources, canvas_size, filename, order)


def _resolve_variant_rebuild_sources(job_id: str, part_id: str, variant: dict[str, Any]) -> tuple[list[Any], tuple[int, int], list[str]]:
    return assembly.resolve_variant_rebuild_sources(job_id, part_id, variant)


def _remote_filename(url: str, content_type: str | None, override: str | None) -> str:
    if override:
        return Path(override).name
    parsed = urlparse(url)
    name = Path(parsed.path).name
    if Path(name).suffix:
        return name
    suffix = mimetypes.guess_extension(content_type or "") or ".png"
    return f"remote{suffix}"


def _read_remote_image(request: AssetFromUrlRequest) -> tuple[bytes, str]:
    parsed = urlparse(request.url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="Only http and https URLs are supported.")
    max_bytes = min(int(request.max_bytes), get_config().max_remote_asset_bytes)
    req = Request(request.url, headers={"User-Agent": "SeeThroughAPI/1.0"})
    try:
        with urlopen(req, timeout=30) as response:
            content_type = response.headers.get_content_type()
            if not content_type.startswith("image/"):
                raise HTTPException(status_code=415, detail=f"Unsupported content type: {content_type}")
            data = response.read(max_bytes + 1)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail="Remote image is too large.")
    return data, _remote_filename(request.url, content_type, request.filename)


def _create_png_asset(image, *, filename: str, asset_type: str) -> dict[str, Any]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return storage.create_asset_from_bytes(buffer.getvalue(), filename=filename, asset_type=asset_type)


def _public_export(export: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in export.items() if key != "path"}


def _public_part_record(job: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    record = dict(part)
    job_id = str(job["job_id"])
    part_id = str(part.get("part_id"))
    record["job_id"] = job_id
    record["job_type"] = job.get("type")
    record["job_status"] = job.get("status")
    record["job_created_at"] = job.get("created_at")
    record["job_url"] = f"/v1/jobs/{job_id}"
    record["part_url"] = f"/v1/jobs/{job_id}/parts/{part_id}"
    record["visible"] = part.get("visible", True)
    record["locked"] = part.get("locked", False)
    return record


def _public_mask_record(job: dict[str, Any], part: dict[str, Any]) -> dict[str, Any] | None:
    artifacts = part.get("artifacts") or {}
    downloads = part.get("downloads") or {}
    if not any(artifacts.get(role) for role in ("mask", "alpha", "depth")):
        return None
    job_id = str(job["job_id"])
    part_id = str(part.get("part_id"))
    return {
        "job_id": job_id,
        "job_type": job.get("type"),
        "job_status": job.get("status"),
        "job_created_at": job.get("created_at"),
        "job_url": f"/v1/jobs/{job_id}",
        "part_id": part_id,
        "part_url": f"/v1/jobs/{job_id}/parts/{part_id}",
        "name": part.get("name"),
        "tag": part.get("tag"),
        "index": part.get("index"),
        "visible": part.get("visible", True),
        "locked": part.get("locked", False),
        "bounds": part.get("bounds"),
        "mask_artifact": artifacts.get("mask"),
        "alpha_artifact": artifacts.get("alpha"),
        "depth_artifact": artifacts.get("depth"),
        "mask_url": downloads.get("mask"),
        "alpha_url": downloads.get("alpha"),
        "depth_url": downloads.get("depth"),
    }


def _text_contains(value: Any, needle: str | None) -> bool:
    if not needle:
        return True
    return str(needle).lower() in str(value or "").lower()


def _principal_from_request(request: FastAPIRequest) -> str:
    auth = request.headers.get("authorization", "")
    bearer = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
    api_key = request.headers.get("x-api-key") or bearer
    if api_key:
        return f"key:{hashlib.sha256(api_key.encode('utf-8')).hexdigest()[:16]}"
    client_host = request.client.host if request.client else "anonymous"
    return f"ip:{client_host}"


def _quota_payload(principal: str) -> dict[str, Any]:
    config = get_config()
    usage = storage.get_quota_usage(principal)
    used_jobs = int((usage.get("counts") or {}).get("jobs", 0))
    return {
        "enabled": config.quota_enabled,
        "principal": principal,
        "date": usage.get("date") or storage.quota_date(),
        "limits": {"daily_jobs": config.quota_daily_jobs},
        "usage": {"jobs": used_jobs},
        "remaining": {"jobs": max(0, config.quota_daily_jobs - used_jobs)},
    }


def _consume_job_quota(request: FastAPIRequest) -> dict[str, Any]:
    config = get_config()
    principal = _principal_from_request(request)
    if not config.quota_enabled:
        return _quota_payload(principal)
    usage = storage.get_quota_usage(principal)
    used_jobs = int((usage.get("counts") or {}).get("jobs", 0))
    if used_jobs >= config.quota_daily_jobs:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "quota_exceeded",
                "message": "Daily job quota exceeded.",
                "principal": principal,
                "limit": config.quota_daily_jobs,
                "used": used_jobs,
            },
        )
    storage.record_quota_usage(principal, kind="jobs", amount=1)
    return _quota_payload(principal)


def _require_ai_provider_http() -> None:
    try:
        ai_provider.require_provider()
    except ai_provider.AiProviderUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ai_provider_unavailable",
                "message": str(exc),
                "provider": ai_provider.provider_status(),
            },
        ) from exc


def _builtin_presets() -> dict[str, dict[str, Any]]:
    return {
        "fast": {
            "preset_id": "fast",
            "name": "Fast",
            "category": "decompose",
            "description": "Lower resolution and fewer steps for quick checks.",
            "options": {"resolution": 768, "resolution_depth": 512, "steps": 20, "remove_background": "auto"},
            "builtin": True,
        },
        "balanced": {
            "preset_id": "balanced",
            "name": "Balanced",
            "category": "decompose",
            "description": "Default production tradeoff for local use.",
            "options": {"resolution": 1024, "resolution_depth": 720, "steps": 30, "remove_background": "auto"},
            "builtin": True,
        },
        "quality": {
            "preset_id": "quality",
            "name": "Quality",
            "category": "decompose",
            "description": "Higher resolution for important exports.",
            "options": {"resolution": 1280, "resolution_depth": 768, "steps": 40, "remove_background": "auto"},
            "builtin": True,
        },
        "analysis-only": {
            "preset_id": "analysis-only",
            "name": "Analysis Only",
            "category": "analyze",
            "description": "Collect semantic parts, masks, depth maps, and diagnostics without requiring PSD output.",
            "options": {"job_type": "analyze.parts", "requested_outputs": ["parts", "masks", "depth", "diagnostics"]},
            "builtin": True,
        },
        "psd-production": {
            "preset_id": "psd-production",
            "name": "PSD Production",
            "category": "decompose",
            "description": "Stable PSD defaults with visible backfill and conservative diagnostics.",
            "options": {
                "resolution": 1024,
                "resolution_depth": 720,
                "steps": 30,
                "visible_backfill": True,
                "layer_order_resolver": True,
                "missing_part_diagnostics": True,
                "experimental_part_salvage": True,
            },
            "builtin": True,
        },
        "mask-clean": {
            "preset_id": "mask-clean",
            "name": "Mask Clean",
            "category": "mask",
            "description": "Remove tiny components and lightly feather mask edges.",
            "options": {"remove_small_components": 16, "blur_radius": 1.0, "binarize": False},
            "builtin": True,
        },
    }


def _all_presets() -> dict[str, dict[str, Any]]:
    presets = _builtin_presets()
    for preset in storage.list_custom_presets():
        presets[str(preset["preset_id"])] = {**preset, "builtin": False}
    return presets


def _job_options(
    *,
    profile: str,
    remove_background: str,
    resolution: int,
    resolution_depth: int,
    steps: int,
    seed: int,
    experimental_part_salvage: bool,
) -> dict[str, Any]:
    return {
        "profile": profile,
        "remove_background": remove_background,
        "resolution": int(resolution),
        "resolution_depth": int(resolution_depth),
        "steps": int(steps),
        "seed": int(seed),
        "visible_backfill": True,
        "layer_order_resolver": True,
        "missing_part_diagnostics": True,
        "part_salvage": True,
        "experimental_part_salvage": bool(experimental_part_salvage),
    }


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


async def _create_and_enqueue_decompose(
    image_asset_id: str,
    options: dict[str, Any],
    *,
    http_request: FastAPIRequest | None = None,
) -> dict[str, Any]:
    quota = _consume_job_quota(http_request) if http_request is not None else None
    job_type = str(options.pop("job_type", "decompose.full"))
    job = storage.create_job(
        job_type,
        inputs={"image": image_asset_id},
        options=options,
    )
    if quota is not None:
        job["quota"] = quota
        storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return storage.get_job(job["job_id"])


async def _create_and_enqueue_inpaint(
    image_asset_id: str,
    mask_asset_id: str,
    options: dict[str, Any],
    *,
    http_request: FastAPIRequest | None = None,
) -> dict[str, Any]:
    quota = _consume_job_quota(http_request) if http_request is not None else None
    job = storage.create_job(
        "edit.inpaint",
        inputs={"image": image_asset_id, "mask": mask_asset_id},
        options=options,
    )
    if quota is not None:
        job["quota"] = quota
        storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return storage.get_job(job["job_id"])


async def _enqueue_job(job_id: str) -> dict[str, Any]:
    try:
        return await worker.enqueue(job_id)
    except QueueFullError as exc:
        job = storage.update_job(
            job_id,
            status="failed",
            stage="queue_full",
            finished_at=storage.now_iso(),
            error={"code": "queue_full", "message": str(exc)},
        )
        raise HTTPException(status_code=429, detail={"code": "queue_full", "job_id": job["job_id"], "message": str(exc)}) from exc


def _batch_item_inputs(item: BatchItemRequest) -> dict[str, Any]:
    inputs = dict(item.inputs)
    if item.asset_id:
        storage.get_asset(item.asset_id)
        inputs.setdefault("image", item.asset_id)
    if not inputs:
        raise HTTPException(
            status_code=400,
            detail={"code": "invalid_request", "message": "Batch item requires either asset_id or inputs."},
        )
    return inputs


async def _create_batch_item_job(
    *,
    batch: dict[str, Any],
    item: BatchItemRequest,
    index: int,
    http_request: FastAPIRequest,
    webhook_url: str | None,
) -> dict[str, Any]:
    item_id = item.item_id or f"item_{index + 1:04d}"
    try:
        inputs = _batch_item_inputs(item)
        options = {**dict(batch.get("options") or {}), **dict(item.options)}
        quota = _consume_job_quota(http_request)
        job = storage.create_job(str(batch["type"]), inputs=inputs, options=options)
        job["quota"] = quota
        job["batch"] = {"batch_id": batch["batch_id"], "item_id": item_id, "index": index}
        if webhook_url:
            job["webhook_url"] = webhook_url
        storage.write_job(job)
        await _enqueue_job(job["job_id"])
        return {
            "item_id": item_id,
            "index": index,
            "status": "queued",
            "job_id": job["job_id"],
            "job_url": job["status_url"],
            "asset_id": item.asset_id,
            "inputs": inputs,
            "options": options,
            "metadata": item.metadata,
        }
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
        return {
            "item_id": item_id,
            "index": index,
            "status": "failed",
            "asset_id": item.asset_id,
            "inputs": item.inputs,
            "options": item.options,
            "metadata": item.metadata,
            "error": {
                "code": str(detail.get("code") or _error_code_for_status(exc.status_code)),
                "message": str(detail.get("message") or detail.get("detail") or exc.detail),
                "details": {key: value for key, value in detail.items() if key not in {"code", "message", "detail"}},
            },
        }


@app.get("/health")
def legacy_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/health")
def health() -> dict[str, Any]:
    return ok({"status": "ok"})


@app.get("/v1/system/info")
def system_info() -> dict[str, Any]:
    config = get_config()
    return ok(
        {
            "name": "SeeThrough API",
            "version": app.version,
            "workspace": "workspace/api",
            "job_types": sorted(SUPPORTED_JOB_TYPES),
            "auth_enabled": config.auth_enabled,
            "config": config.public_dict(),
        }
    )


@app.get("/v1/system/queue")
def system_queue() -> dict[str, Any]:
    return ok(worker.snapshot())


@app.get("/v1/system/config")
def system_config() -> dict[str, Any]:
    return ok(get_config().public_dict())


@app.post("/v1/system/cleanup")
def system_cleanup(request: CleanupRequest) -> dict[str, Any]:
    config = get_config()
    retention_days = config.retention_days if request.retention_days is None else request.retention_days
    return ok(storage.cleanup_api_storage(retention_days=retention_days, dry_run=request.dry_run))


@app.get("/v1/system/quota")
def system_quota(request: FastAPIRequest) -> dict[str, Any]:
    return ok(_quota_payload(_principal_from_request(request)))


@app.get("/v1/system/ai-provider")
def system_ai_provider() -> dict[str, Any]:
    return ok(ai_provider.provider_status())


@app.get("/v1/system/gpu")
def system_gpu() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return ok({"available": False, "error": str(exc), "devices": []})

    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
            )
    return ok({"available": bool(torch.cuda.is_available()), "devices": devices})


@app.get("/v1/system/capabilities")
def system_capabilities() -> dict[str, Any]:
    config = get_config()
    return ok(
        {
            "job_types": sorted(SUPPORTED_JOB_TYPES),
            "quick_endpoints": [
                "/v1/quick/psd",
                "/v1/quick/psd:sync",
                "/v1/quick/analyze",
                "/v1/quick/masks",
                "/v1/quick/inpaint",
                "/v1/quick/package",
                "/v1/quick/remove-background",
            ],
            "stable_features": {
                "remove_background": True,
                "visible_backfill": True,
                "layer_order_resolver": True,
                "missing_part_diagnostics": True,
                "part_salvage": True,
                "part_cutouts": True,
                "part_masks": True,
                "part_metadata_patch": True,
                "parts_index": True,
                "analyze_only_worker": True,
                "mask_compose": True,
                "mask_refine": True,
                "mask_split": True,
                "masks_index": True,
                "opencv_inpaint": True,
                "layer_order_patch": True,
                "layer_rebuild_psd": True,
                "queue_limit": True,
                "list_pagination": True,
                "retention_cleanup": True,
                "webhooks": True,
                "batches": True,
                "batch_exports": True,
                "batch_webhooks": True,
                "quick_package": True,
                "part_variants": True,
                "variant_accept_rebuild": True,
                "part_regenerate_prepare": True,
                "quota": True,
                "assemble_psd": True,
                "assemble_layer_order": True,
                "exports": True,
                "presets": True,
            },
            "experimental_features": {
                "source_color_layer_order": False,
                "ai_inpaint": ai_provider.provider_status()["capabilities"]["inpaint"],
                "part_regenerate": ai_provider.provider_status()["capabilities"]["part_regenerate"],
            },
            "workflow_endpoints": [
                "/v1/workflows/decompose",
                "/v1/workflows/analyze",
                "/v1/workflows/inpaint",
                "/v1/workflows/assemble",
                "/v1/workflows/layer-order",
                "/v1/workflows/export",
            ],
            "auth": {
                "enabled": config.auth_enabled,
                "env": API_KEY_ENV,
                "headers": ["Authorization: Bearer <key>", "X-API-Key: <key>"],
            },
            "config": config.public_dict(),
            "ai_provider": ai_provider.provider_status(),
            "queue": worker.snapshot(),
        }
    )


@app.post("/v1/assets")
async def upload_asset(file: UploadFile = File(...)) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    return ok(_public_asset(asset))


@app.get("/v1/assets")
def list_assets(
    asset_type: str | None = Query(None, alias="type"),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    assets = [_public_asset(asset) for asset in storage.list_assets()]
    if asset_type:
        allowed_types = {item.strip() for item in asset_type.split(",") if item.strip()}
        assets = [asset for asset in assets if str(asset.get("type")) in allowed_types]
    page = storage.paginate(assets, limit=effective_limit, offset=offset)
    return ok(page)


@app.post("/v1/assets:from-url")
def create_asset_from_url(request: AssetFromUrlRequest) -> dict[str, Any]:
    data, filename = _read_remote_image(request)
    asset = storage.create_asset_from_bytes(data, filename=filename, asset_type="image")
    return ok(_public_asset(asset))


@app.get("/v1/assets/{asset_id}")
def get_asset(asset_id: str) -> dict[str, Any]:
    asset = storage.get_asset(asset_id)
    return ok(_public_asset(asset))


@app.get("/v1/assets/{asset_id}/download")
def download_asset(asset_id: str) -> FileResponse:
    asset = storage.get_asset(asset_id)
    path = storage.asset_data_path(asset_id)
    return FileResponse(path, media_type=asset.get("mime_type"), filename=asset.get("filename") or path.name)


@app.delete("/v1/assets/{asset_id}")
def delete_asset(asset_id: str) -> dict[str, Any]:
    storage.delete_asset(asset_id)
    return ok({"deleted": True, "asset_id": asset_id})


@app.get("/v1/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str) -> FileResponse:
    artifact = storage.get_artifact(artifact_id)
    return _artifact_file_response(artifact)


@app.post("/v1/jobs")
async def create_job(payload: JobCreateRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    if payload.type not in SUPPORTED_JOB_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported job type: {payload.type}")
    quota = _consume_job_quota(http_request)
    job = storage.create_job(payload.type, inputs=payload.inputs, options=payload.options)
    job["quota"] = quota
    if payload.webhook_url:
        job["webhook_url"] = payload.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.get("/v1/jobs")
def list_v1_jobs(
    status: str | None = Query(None),
    job_type: str | None = Query(None, alias="type"),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    jobs = storage.filter_jobs(storage.list_jobs(), status=status, job_type=job_type)
    page = storage.paginate([_public_job(job) for job in jobs], limit=effective_limit, offset=offset)
    return ok(page)


@app.get("/v1/jobs/{job_id}")
def get_v1_job(job_id: str) -> dict[str, Any]:
    return ok(_public_job(storage.get_job(job_id)))


@app.post("/v1/batches")
async def create_batch(payload: BatchCreateRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    if payload.type not in SUPPORTED_JOB_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported job type: {payload.type}")
    batch = storage.create_batch(batch_type=payload.type, options=payload.options, metadata=payload.metadata)
    items = []
    for index, item in enumerate(payload.items):
        item_record = await _create_batch_item_job(
            batch=batch,
            item=item,
            index=index,
            http_request=http_request,
            webhook_url=payload.webhook_url,
        )
        items.append(item_record)
        if item_record.get("status") == "failed" and not payload.continue_on_error:
            break
    batch["items"] = items
    batch["continue_on_error"] = payload.continue_on_error
    batch["webhook_url"] = payload.webhook_url
    storage.write_batch(batch)
    return ok(_public_batch(batch))


@app.get("/v1/batches")
def list_batches(
    status: str | None = Query(None),
    batch_type: str | None = Query(None, alias="type"),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    batches = [_public_batch(batch) for batch in storage.list_batches()]
    if status:
        allowed_statuses = {item.strip() for item in status.split(",") if item.strip()}
        batches = [batch for batch in batches if str(batch.get("status")) in allowed_statuses]
    if batch_type:
        allowed_types = {item.strip() for item in batch_type.split(",") if item.strip()}
        batches = [batch for batch in batches if str(batch.get("type")) in allowed_types]
    return ok(storage.paginate(batches, limit=effective_limit, offset=offset))


@app.get("/v1/batches/{batch_id}")
def get_batch(batch_id: str) -> dict[str, Any]:
    return ok(_public_batch(storage.get_batch(batch_id)))


@app.post("/v1/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str) -> dict[str, Any]:
    batch = storage.get_batch(batch_id)
    cancelled = []
    for item in batch.get("items") or []:
        job_id = item.get("job_id")
        if not job_id:
            continue
        job = storage.get_job(str(job_id))
        if job.get("status") in {"created", "queued", "running"}:
            cancelled.append(_public_job(worker.cancel(str(job_id))))
    return ok({"batch": _public_batch(storage.get_batch(batch_id)), "cancelled_jobs": cancelled})


@app.get("/v1/batches/{batch_id}/artifacts")
def get_batch_artifacts(batch_id: str, succeeded_only: bool = Query(True)) -> dict[str, Any]:
    batch = storage.get_batch(batch_id)
    request = BatchExportRequest(format="package_zip", succeeded_only=succeeded_only)
    artifacts = [
        {
            "item_id": item.get("item_id"),
            "job_id": job.get("job_id"),
            "job_status": job.get("status"),
            "artifact": artifact,
        }
        for item, job, artifact in _select_batch_artifacts(batch, request)
    ]
    return ok({"batch_id": batch_id, "artifacts": artifacts, "count": len(artifacts)})


@app.post("/v1/batches/{batch_id}/export")
def export_batch(batch_id: str, request: BatchExportRequest) -> dict[str, Any]:
    batch = storage.get_batch(batch_id)
    zip_path = _zip_batch_export(batch, request)
    export = storage.create_export(
        job_id=f"batch:{batch_id}",
        kind=f"batch_{request.format}",
        path=zip_path,
        options=request.model_dump(),
    )
    return ok(_public_export(export))


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    job = worker.cancel(job_id)
    return ok(_public_job(job))


@app.post("/v1/jobs/{job_id}/retry")
async def retry_job(job_id: str, http_request: FastAPIRequest) -> dict[str, Any]:
    old = storage.get_job(job_id)
    quota = _consume_job_quota(http_request)
    job = storage.create_job(old["type"], inputs=old.get("inputs") or {}, options=old.get("options") or {})
    job["quota"] = quota
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.get("/v1/jobs/{job_id}/artifacts")
def get_job_artifacts(job_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    return ok({"artifacts": storage.list_artifacts(job_id)})


@app.get("/v1/jobs/{job_id}/logs")
def get_job_logs(job_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    logs = [artifact for artifact in storage.list_artifacts(job_id) if artifact.get("kind", "").endswith("_log")]
    return ok({"logs": logs})


@app.get("/v1/jobs/{job_id}/preview")
def get_job_preview(job_id: str) -> FileResponse:
    artifact = _artifact_by_kind(job_id, "preview")
    return _artifact_file_response(artifact, filename=f"{job_id}_preview.png")


@app.get("/v1/jobs/{job_id}/psd")
def get_job_psd(job_id: str) -> FileResponse:
    artifact = _artifact_by_kind(job_id, "psd")
    return _artifact_file_response(artifact, filename=f"{job_id}.psd")


@app.get("/v1/jobs/{job_id}/metadata")
def get_job_metadata(job_id: str) -> dict[str, Any]:
    return ok(_artifact_json(job_id, "metadata"))


@app.get("/v1/jobs/{job_id}/diagnostics")
def get_job_diagnostics(job_id: str) -> dict[str, Any]:
    return ok(_artifact_json(job_id, "diagnostics"))


@app.get("/v1/jobs/{job_id}/parts")
def get_job_parts(job_id: str) -> dict[str, Any]:
    return ok(_artifact_json(job_id, "parts"))


@app.get("/v1/parts")
def list_parts(
    job_id: str | None = Query(None),
    status: str | None = Query(None),
    job_type: str | None = Query(None, alias="type"),
    part_id: str | None = Query(None),
    tag: str | None = Query(None),
    name: str | None = Query(None),
    q: str | None = Query(None),
    visible: bool | None = Query(None),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    jobs = storage.filter_jobs(storage.list_jobs(), status=status, job_type=job_type)
    if job_id:
        allowed_jobs = {item.strip() for item in job_id.split(",") if item.strip()}
        jobs = [job for job in jobs if str(job.get("job_id")) in allowed_jobs]

    allowed_part_ids = {item.strip() for item in (part_id or "").split(",") if item.strip()}
    records: list[dict[str, Any]] = []
    for job in jobs:
        try:
            payload = assembly.parts_payload(str(job["job_id"]))
        except Exception:
            continue
        for part in payload.get("parts") or []:
            if allowed_part_ids and str(part.get("part_id")) not in allowed_part_ids:
                continue
            if visible is not None and (part.get("visible", True) is not bool(visible)):
                continue
            if not _text_contains(part.get("tag"), tag):
                continue
            if not _text_contains(part.get("name"), name):
                continue
            if q and not (
                _text_contains(part.get("part_id"), q)
                or _text_contains(part.get("name"), q)
                or _text_contains(part.get("tag"), q)
            ):
                continue
            records.append(_public_part_record(job, part))
    return ok(storage.paginate(records, limit=effective_limit, offset=offset))


@app.get("/v1/jobs/{job_id}/parts/{part_id}")
def get_job_part(job_id: str, part_id: str) -> dict[str, Any]:
    return ok(_find_part(job_id, part_id))


@app.patch("/v1/jobs/{job_id}/parts/{part_id}")
def patch_job_part(job_id: str, part_id: str, request: PartUpdateRequest) -> dict[str, Any]:
    storage.get_job(job_id)
    _payload, part = assembly.update_part_metadata(
        job_id,
        part_id,
        name=request.name,
        tag=request.tag,
        visible=request.visible,
        locked=request.locked,
        metadata=request.metadata,
        replace_metadata=request.replace_metadata,
    )
    return ok({"job_id": job_id, "part": part})


@app.get("/v1/jobs/{job_id}/parts/{part_id}/cutout")
def get_job_part_cutout(job_id: str, part_id: str) -> FileResponse:
    artifact = _part_artifact(job_id, part_id, "cutout")
    return _artifact_file_response(artifact)


@app.get("/v1/jobs/{job_id}/parts/{part_id}/mask")
def get_job_part_mask(job_id: str, part_id: str) -> FileResponse:
    artifact = _part_artifact(job_id, part_id, "mask")
    return _artifact_file_response(artifact)


@app.get("/v1/jobs/{job_id}/parts/{part_id}/alpha")
def get_job_part_alpha(job_id: str, part_id: str) -> FileResponse:
    artifact = _part_artifact(job_id, part_id, "alpha")
    return _artifact_file_response(artifact)


@app.get("/v1/jobs/{job_id}/parts/{part_id}/depth")
def get_job_part_depth(job_id: str, part_id: str) -> FileResponse:
    artifact = _part_artifact(job_id, part_id, "depth")
    return _artifact_file_response(artifact)


@app.get("/v1/masks")
def list_masks(
    job_id: str | None = Query(None),
    status: str | None = Query(None),
    job_type: str | None = Query(None, alias="type"),
    part_id: str | None = Query(None),
    tag: str | None = Query(None),
    name: str | None = Query(None),
    q: str | None = Query(None),
    visible: bool | None = Query(None),
    has_depth: bool | None = Query(None),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    jobs = storage.filter_jobs(storage.list_jobs(), status=status, job_type=job_type)
    if job_id:
        allowed_jobs = {item.strip() for item in job_id.split(",") if item.strip()}
        jobs = [job for job in jobs if str(job.get("job_id")) in allowed_jobs]

    allowed_part_ids = {item.strip() for item in (part_id or "").split(",") if item.strip()}
    records: list[dict[str, Any]] = []
    for job in jobs:
        try:
            payload = assembly.parts_payload(str(job["job_id"]))
        except Exception:
            continue
        for part in payload.get("parts") or []:
            if allowed_part_ids and str(part.get("part_id")) not in allowed_part_ids:
                continue
            if visible is not None and (part.get("visible", True) is not bool(visible)):
                continue
            if not _text_contains(part.get("tag"), tag):
                continue
            if not _text_contains(part.get("name"), name):
                continue
            if q and not (
                _text_contains(part.get("part_id"), q)
                or _text_contains(part.get("name"), q)
                or _text_contains(part.get("tag"), q)
            ):
                continue
            record = _public_mask_record(job, part)
            if record is None:
                continue
            if has_depth is not None and bool(record.get("depth_artifact")) is not bool(has_depth):
                continue
            records.append(record)
    return ok(storage.paginate(records, limit=effective_limit, offset=offset))


@app.get("/v1/jobs/{job_id}/masks")
def get_job_masks(job_id: str) -> dict[str, Any]:
    payload = _parts_payload(job_id)
    masks = []
    for part in payload.get("parts") or []:
        downloads = part.get("downloads") or {}
        artifacts = part.get("artifacts") or {}
        masks.append(
            {
                "part_id": part.get("part_id"),
                "name": part.get("name"),
                "index": part.get("index"),
                "mask_artifact": artifacts.get("mask"),
                "alpha_artifact": artifacts.get("alpha"),
                "depth_artifact": artifacts.get("depth"),
                "mask_url": downloads.get("mask"),
                "alpha_url": downloads.get("alpha"),
                "depth_url": downloads.get("depth"),
            }
        )
    return ok({"job_id": job_id, "masks": masks})


@app.get("/v1/jobs/{job_id}/masks/{mask_id}")
def get_job_mask(job_id: str, mask_id: str) -> dict[str, Any]:
    part = _find_part(job_id, mask_id)
    return ok(
        {
            "job_id": job_id,
            "part_id": part.get("part_id"),
            "name": part.get("name"),
            "mask_artifact": (part.get("artifacts") or {}).get("mask"),
            "alpha_artifact": (part.get("artifacts") or {}).get("alpha"),
            "depth_artifact": (part.get("artifacts") or {}).get("depth"),
            "downloads": part.get("downloads") or {},
        }
    )


@app.get("/v1/jobs/{job_id}/layers")
def get_job_layers(job_id: str) -> dict[str, Any]:
    payload = _parts_payload(job_id)
    parts = sorted(payload.get("parts") or [], key=lambda part: int(part.get("index", 0)))
    return ok(
        {
            "job_id": job_id,
            "frame_size": payload.get("frame_size"),
            "layers": [
                {
                    "layer_id": part.get("part_id"),
                    "name": part.get("name"),
                    "index": part.get("index"),
                    "visible": part.get("visible", True),
                    "locked": part.get("locked", False),
                    "bounds": part.get("bounds"),
                    "cutout_url": (part.get("downloads") or {}).get("cutout"),
                    "mask_url": (part.get("downloads") or {}).get("mask"),
                    "alpha_url": (part.get("downloads") or {}).get("alpha"),
                    "depth_url": (part.get("downloads") or {}).get("depth"),
                }
                for part in parts
            ],
            "layer_order": payload.get("layer_order"),
        }
    )


@app.patch("/v1/jobs/{job_id}/layers/order")
def patch_layer_order(job_id: str, request: LayerOrderRequest) -> dict[str, Any]:
    storage.get_job(job_id)
    sources, canvas_size, order = _resolve_layer_sources(job_id, request.layers, append_missing=request.append_missing)
    report_dir = storage.job_dir(job_id) / "layer_rebuilds" / storage.make_id("order")
    report_path = report_dir / "layer_order_patch.json"
    storage.write_json(
        report_path,
        {
            "job_id": job_id,
            "order": order,
            "append_missing": request.append_missing,
            "rebuild_psd": request.rebuild_psd,
        },
    )
    artifacts: dict[str, Any] = {
        "metadata": storage.add_artifact(
            job_id,
            kind="layer_order_patch",
            path=report_path,
            asset_type="metadata",
            filename="layer_order_patch.json",
        )
    }
    if request.rebuild_psd:
        artifacts.update(_rebuild_psd_for_job(job_id, sources, canvas_size, "reordered.psd", order))
    return ok({"job_id": job_id, "order": order, "artifacts": artifacts})


@app.post("/v1/jobs/{job_id}/layers/rebuild-psd")
def rebuild_job_layers_psd(job_id: str, request: LayerRebuildRequest) -> dict[str, Any]:
    storage.get_job(job_id)
    sources, canvas_size, order = _resolve_layer_sources(job_id, request.layers, append_missing=True)
    artifacts = _rebuild_psd_for_job(job_id, sources, canvas_size, request.filename, order)
    return ok({"job_id": job_id, "order": order, "artifacts": artifacts})


@app.post("/v1/masks/compose")
def compose_mask_assets(request: MaskComposeRequest) -> dict[str, Any]:
    paths = [storage.asset_data_path(mask_id) for mask_id in request.masks]
    try:
        image = compose_masks(paths, operation=request.operation, threshold=request.threshold, invert=request.invert)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    asset = _create_png_asset(image, filename=request.filename or "composed_mask.png", asset_type="mask")
    return ok({"asset": _public_asset(asset), "operation": request.operation})


@app.post("/v1/masks/refine")
def refine_mask_asset(request: MaskRefineRequest) -> dict[str, Any]:
    try:
        image = refine_mask(
            storage.asset_data_path(request.mask),
            threshold=request.threshold,
            dilate=request.dilate,
            erode=request.erode,
            blur_radius=request.blur_radius,
            invert=request.invert,
            binarize=request.binarize,
            remove_small_components=request.remove_small_components,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    asset = _create_png_asset(image, filename=request.filename or "refined_mask.png", asset_type="mask")
    return ok({"asset": _public_asset(asset)})


@app.post("/v1/masks/split")
def split_mask_asset(request: MaskSplitRequest) -> dict[str, Any]:
    try:
        components = split_mask(
            storage.asset_data_path(request.mask),
            threshold=request.threshold,
            min_area=request.min_area,
            max_components=request.max_components,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parts = []
    for index, component in enumerate(components):
        asset = _create_png_asset(
            component.image,
            filename=f"component_{index + 1:03d}.png",
            asset_type="mask",
        )
        parts.append(
            {
                "component_id": component.component_id,
                "asset": _public_asset(asset),
                "area": component.area,
                "bbox": list(component.bbox),
            }
        )
    return ok({"components": parts, "count": len(parts)})


@app.post("/v1/masks/export")
def export_mask_assets(request: MaskExportRequest) -> dict[str, Any]:
    export_dir = storage.API_EXPORTS_DIR / "_tmp"
    export_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(request.filename or "masks.zip").name
    if not filename.lower().endswith(".zip"):
        filename += ".zip"
    zip_path = export_dir / f"{storage.make_id('masks')}_{filename}"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, mask_id in enumerate(request.masks):
            asset = storage.get_asset(mask_id)
            path = storage.asset_data_path(mask_id)
            archive.write(path, arcname=f"{index + 1:03d}_{asset.get('filename') or path.name}")
    export = storage.create_export(
        job_id="standalone",
        kind="masks_zip",
        path=zip_path,
        options=request.model_dump(),
    )
    return ok(_public_export(export))


@app.post("/v1/jobs/{job_id}/parts/{part_id}/regenerate")
async def regenerate_part(
    job_id: str,
    part_id: str,
    http_request: FastAPIRequest,
    request: PartRegenerateRequest = PartRegenerateRequest(),
) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    if request.engine == "ai":
        _require_ai_provider_http()
    quota = _consume_job_quota(http_request)
    options = request.model_dump(exclude={"webhook_url"})
    job = storage.create_job(
        "edit.part_regenerate",
        inputs={"source_job": job_id, "part_id": str(part["part_id"])},
        options=options,
    )
    job["quota"] = quota
    if request.webhook_url:
        job["webhook_url"] = request.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(
        {
            "job_id": job["job_id"],
            "status": "queued",
            "status_url": job["status_url"],
            "source_job_id": job_id,
            "part_id": str(part["part_id"]),
            "variant_id": None,
            "engine": request.engine,
            "mode": request.mode,
        }
    )


@app.get("/v1/jobs/{job_id}/parts/{part_id}/variants")
def list_part_variants(job_id: str, part_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    return ok({"job_id": job_id, "part_id": part["part_id"], "variants": storage.list_variants(job_id, part_id=str(part["part_id"]))})


@app.post("/v1/jobs/{job_id}/parts/{part_id}/variants")
def create_part_variant(job_id: str, part_id: str, request: PartVariantCreateRequest) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    original_artifact = _part_artifact(job_id, str(part["part_id"]), "cutout")
    original_asset = storage.get_asset(original_artifact["asset_id"])
    variant_asset = storage.get_asset(request.cutout_asset_id)
    original_size = (int(original_asset.get("width", 0)), int(original_asset.get("height", 0)))
    variant_size = (int(variant_asset.get("width", 0)), int(variant_asset.get("height", 0)))
    if original_size != variant_size:
        raise HTTPException(
            status_code=400,
            detail=f"Variant cutout size must match original cutout size: variant={variant_size}, original={original_size}",
        )
    variant = storage.create_variant(
        job_id,
        part_id=str(part["part_id"]),
        cutout_asset_id=request.cutout_asset_id,
        label=request.label,
        source=request.source,
        metadata=request.metadata,
    )
    return ok(variant)


@app.get("/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}")
def get_part_variant(job_id: str, part_id: str, variant_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    return ok(storage.get_variant(job_id, variant_id, part_id=str(part["part_id"])))


@app.post("/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept")
def accept_part_variant(job_id: str, part_id: str, variant_id: str, request: PartVariantAcceptRequest = PartVariantAcceptRequest()) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    variant = storage.get_variant(job_id, variant_id, part_id=str(part["part_id"]))
    artifacts: dict[str, Any] = {}
    if request.rebuild_psd:
        sources, canvas_size, order = _resolve_variant_rebuild_sources(job_id, str(part["part_id"]), variant)
        artifacts = _rebuild_psd_for_job(job_id, sources, canvas_size, request.filename, order)
    accepted = storage.update_variant(
        job_id,
        variant_id,
        status="accepted",
        accepted_at=storage.now_iso(),
        artifacts={key: value["artifact_id"] for key, value in artifacts.items()},
        accept_options=request.model_dump(),
    )
    return ok({"variant": accepted, "artifacts": artifacts})


@app.delete("/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}")
def delete_part_variant(job_id: str, part_id: str, variant_id: str) -> dict[str, Any]:
    storage.get_job(job_id)
    part = _find_part(job_id, part_id)
    deleted = storage.delete_variant(job_id, variant_id, part_id=str(part["part_id"]))
    return ok({"deleted": True, "variant": deleted})


def _select_export_artifacts(job_id: str, export_format: str, include: list[str]) -> list[dict[str, Any]]:
    artifacts = storage.list_artifacts(job_id)
    if include:
        include_set = set(include)
        artifacts = [artifact for artifact in artifacts if artifact.get("kind") in include_set]
    if export_format == "package_zip":
        return artifacts
    if export_format == "masks_zip":
        return [artifact for artifact in artifacts if artifact.get("kind") in {"part_mask", "part_alpha"}]
    if export_format == "layer_pngs_zip":
        return [artifact for artifact in artifacts if artifact.get("kind") == "part_cutout"]
    if export_format == "diagnostics_zip":
        return [
            artifact
            for artifact in artifacts
            if artifact.get("kind")
            in {"metadata", "parts", "diagnostics", "layer_order", "part_salvage", "instance_split", "stats", "stdout_log", "stderr_log"}
        ]
    raise HTTPException(status_code=400, detail=f"Unsupported zip export format: {export_format}")


def _zip_export(job_id: str, export_format: str, artifacts: list[dict[str, Any]]) -> Path:
    if not artifacts:
        raise HTTPException(status_code=404, detail="No artifacts available for this export.")
    export_dir = storage.job_dir(job_id) / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    zip_path = export_dir / f"{export_format}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        used_names: set[str] = set()
        for artifact in artifacts:
            path = storage.asset_data_path(artifact["asset_id"])
            kind = str(artifact.get("kind") or "artifact")
            name = f"{kind}/{artifact.get('filename') or path.name}"
            if name in used_names:
                name = f"{kind}/{artifact['artifact_id']}_{artifact.get('filename') or path.name}"
            used_names.add(name)
            archive.write(path, arcname=name)
    return zip_path


@app.post("/v1/jobs/{job_id}/export")
def export_job(job_id: str, request: ExportRequest) -> dict[str, Any]:
    storage.get_job(job_id)
    if request.format == "psd":
        artifact = _artifact_by_kind(job_id, "psd")
        export = storage.create_export(
            job_id=job_id,
            kind="psd",
            path=storage.asset_data_path(artifact["asset_id"]),
            options=request.model_dump(),
        )
        return ok({key: value for key, value in export.items() if key != "path"})
    if request.format == "preview":
        artifact = _artifact_by_kind(job_id, "preview")
        export = storage.create_export(
            job_id=job_id,
            kind="preview",
            path=storage.asset_data_path(artifact["asset_id"]),
            options=request.model_dump(),
        )
        return ok({key: value for key, value in export.items() if key != "path"})

    artifacts = _select_export_artifacts(job_id, request.format, request.include)
    zip_path = _zip_export(job_id, request.format, artifacts)
    export = storage.create_export(job_id=job_id, kind=request.format, path=zip_path, options=request.model_dump())
    return ok({key: value for key, value in export.items() if key != "path"})


@app.get("/v1/exports/{export_id}")
def get_export(export_id: str) -> dict[str, Any]:
    export = storage.get_export(export_id)
    return ok({key: value for key, value in export.items() if key != "path"})


@app.get("/v1/exports")
def list_exports(
    kind: str | None = Query(None),
    limit: int | None = Query(None, ge=1),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    config = get_config()
    effective_limit = min(limit or config.default_list_limit, config.max_list_limit)
    exports = [_public_export(export) for export in storage.list_exports()]
    if kind:
        allowed_kinds = {item.strip() for item in kind.split(",") if item.strip()}
        exports = [export for export in exports if str(export.get("kind")) in allowed_kinds]
    return ok(storage.paginate(exports, limit=effective_limit, offset=offset))


@app.get("/v1/exports/{export_id}/download")
def download_export(export_id: str) -> FileResponse:
    export = storage.get_export(export_id)
    path = storage.export_data_path(export_id)
    return FileResponse(path, media_type=export.get("mime_type"), filename=export.get("filename") or path.name)


async def _handle_inpaint(payload: EditInpaintRequest, http_request: FastAPIRequest | None = None) -> dict[str, Any]:
    storage.get_asset(payload.image)
    storage.get_asset(payload.mask)
    if payload.engine == "ai":
        _require_ai_provider_http()
    options = {
        "engine": payload.engine,
        "algorithm": payload.algorithm,
        "radius": payload.radius,
        "threshold": payload.threshold,
        "prompt": payload.prompt,
        "negative_prompt": payload.negative_prompt,
        "seed": payload.seed,
        "strength": payload.strength,
        "provider_options": payload.provider_options,
    }
    if payload.async_job:
        job = await _create_and_enqueue_inpaint(payload.image, payload.mask, options, http_request=http_request)
        return ok(
            {
                "job_id": job["job_id"],
                "status": job["status"],
                "status_url": job["status_url"],
                "engine": payload.engine,
            }
        )
    if payload.engine == "ai":
        raise HTTPException(status_code=400, detail="Synchronous AI inpaint is not supported; set async_job=true.")

    try:
        image = inpaint_image(
            storage.asset_data_path(payload.image),
            storage.asset_data_path(payload.mask),
            threshold=payload.threshold,
            radius=payload.radius,
            algorithm=payload.algorithm,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    asset = _create_png_asset(image, filename="inpaint.png", asset_type="image")
    return ok({"asset": _public_asset(asset), "engine": "opencv"})


@app.post("/v1/edits/inpaint")
async def edit_inpaint(payload: EditInpaintRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    return await _handle_inpaint(payload, http_request)


@app.post("/v1/workflows/decompose")
async def workflow_decompose(payload: WorkflowDecomposeRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    storage.get_asset(payload.image)
    quota = _consume_job_quota(http_request)
    job = storage.create_job("decompose.full", inputs={"image": payload.image}, options=payload.options)
    job["quota"] = quota
    if payload.webhook_url:
        job["webhook_url"] = payload.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.post("/v1/workflows/analyze")
async def workflow_analyze(payload: WorkflowAnalyzeRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    storage.get_asset(payload.image)
    quota = _consume_job_quota(http_request)
    options = dict(payload.options)
    options["requested_outputs"] = payload.outputs
    job_type = "analyze.masks" if payload.outputs == ["masks"] else "analyze.parts"
    job = storage.create_job(job_type, inputs={"image": payload.image}, options=options)
    job["quota"] = quota
    if payload.webhook_url:
        job["webhook_url"] = payload.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.post("/v1/workflows/inpaint")
async def workflow_inpaint(payload: EditInpaintRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    return await _handle_inpaint(payload, http_request)


@app.post("/v1/workflows/assemble")
async def workflow_assemble(payload: WorkflowAssembleRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    storage.get_job(payload.job_id)
    quota = _consume_job_quota(http_request)
    job = storage.create_job(
        "assemble.psd",
        inputs={"source_job": payload.job_id},
        options={
            "layers": payload.layers,
            "append_missing": payload.append_missing,
            "filename": payload.filename,
        },
    )
    job["quota"] = quota
    if payload.webhook_url:
        job["webhook_url"] = payload.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.post("/v1/workflows/layer-order")
async def workflow_layer_order(payload: WorkflowLayerOrderRequest, http_request: FastAPIRequest) -> dict[str, Any]:
    storage.get_job(payload.job_id)
    quota = _consume_job_quota(http_request)
    job = storage.create_job(
        "assemble.layer_order",
        inputs={"source_job": payload.job_id},
        options={
            "layers": payload.layers,
            "append_missing": payload.append_missing,
        },
    )
    job["quota"] = quota
    if payload.webhook_url:
        job["webhook_url"] = payload.webhook_url
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(_public_job(storage.get_job(job["job_id"])))


@app.post("/v1/workflows/export")
def workflow_export(request: WorkflowExportRequest) -> dict[str, Any]:
    export_request = ExportRequest(format=request.format, include=request.include)
    return export_job(request.job_id, export_request)


@app.get("/v1/presets")
def list_presets() -> dict[str, Any]:
    presets = sorted(_all_presets().values(), key=lambda preset: (str(preset.get("category")), str(preset.get("preset_id"))))
    return ok({"presets": presets})


@app.get("/v1/presets/{preset_id}")
def get_preset(preset_id: str) -> dict[str, Any]:
    preset = _all_presets().get(preset_id)
    if not preset:
        raise HTTPException(status_code=404, detail=f"Preset not found: {preset_id}")
    return ok(preset)


@app.post("/v1/presets")
def create_preset(request: PresetCreateRequest) -> dict[str, Any]:
    preset = storage.write_preset(request.model_dump())
    return ok({**preset, "builtin": False})


@app.post("/v1/quick/psd")
async def quick_psd(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    remove_background: str = Form("auto"),
    resolution: int = Form(1024),
    resolution_depth: int = Form(720),
    steps: int = Form(30),
    seed: int = Form(42),
    experimental_part_salvage: bool = Form(True),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    options = _job_options(
        profile=profile,
        remove_background=remove_background,
        resolution=resolution,
        resolution_depth=resolution_depth,
        steps=steps,
        seed=seed,
        experimental_part_salvage=experimental_part_salvage,
    )
    job = await _create_and_enqueue_decompose(asset["asset_id"], options, http_request=http_request)
    return ok(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "status_url": job["status_url"],
            "asset_id": asset["asset_id"],
            "preview_url": None,
            "psd_url": None,
        }
    )


@app.post("/v1/quick/analyze")
async def quick_analyze(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    remove_background: str = Form("auto"),
    resolution: int = Form(1024),
    resolution_depth: int = Form(720),
    steps: int = Form(30),
    seed: int = Form(42),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    options = _job_options(
        profile=profile,
        remove_background=remove_background,
        resolution=resolution,
        resolution_depth=resolution_depth,
        steps=steps,
        seed=seed,
        experimental_part_salvage=True,
    )
    options["job_type"] = "analyze.parts"
    options["requested_outputs"] = ["parts", "masks", "depth", "diagnostics"]
    job = await _create_and_enqueue_decompose(asset["asset_id"], options, http_request=http_request)
    return ok(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "status_url": job["status_url"],
            "asset_id": asset["asset_id"],
            "parts_url": f"/v1/jobs/{job['job_id']}/parts",
            "masks_url": f"/v1/jobs/{job['job_id']}/masks",
        }
    )


@app.post("/v1/quick/masks")
async def quick_masks(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    remove_background: str = Form("auto"),
    resolution: int = Form(1024),
    resolution_depth: int = Form(720),
    steps: int = Form(30),
    seed: int = Form(42),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    options = _job_options(
        profile=profile,
        remove_background=remove_background,
        resolution=resolution,
        resolution_depth=resolution_depth,
        steps=steps,
        seed=seed,
        experimental_part_salvage=True,
    )
    options["job_type"] = "analyze.masks"
    options["requested_outputs"] = ["masks", "parts"]
    job = await _create_and_enqueue_decompose(asset["asset_id"], options, http_request=http_request)
    return ok(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "status_url": job["status_url"],
            "asset_id": asset["asset_id"],
            "masks_url": f"/v1/jobs/{job['job_id']}/masks",
        }
    )


@app.post("/v1/quick/inpaint")
async def quick_inpaint(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    mask: UploadFile = File(...),
    engine: str = Form("opencv"),
    algorithm: str = Form("telea"),
    radius: float = Form(3.0),
    threshold: int = Form(0),
    prompt: str = Form(""),
    negative_prompt: str = Form(""),
    seed: int | None = Form(None),
    strength: float = Form(0.65),
) -> dict[str, Any]:
    if engine not in {"opencv", "ai"}:
        raise HTTPException(status_code=400, detail="engine must be 'opencv' or 'ai'.")
    if algorithm not in {"telea", "ns"}:
        raise HTTPException(status_code=400, detail="algorithm must be 'telea' or 'ns'.")
    if engine == "ai":
        _require_ai_provider_http()
    image_asset = storage.create_asset_from_upload(file)
    mask_data = await mask.read()
    mask_asset = storage.create_asset_from_bytes(
        mask_data,
        filename=mask.filename or "mask.png",
        asset_type="mask",
    )
    job = await _create_and_enqueue_inpaint(
        image_asset["asset_id"],
        mask_asset["asset_id"],
        {
            "engine": engine,
            "algorithm": algorithm,
            "radius": radius,
            "threshold": threshold,
            "prompt": prompt or None,
            "negative_prompt": negative_prompt or None,
            "seed": seed,
            "strength": strength,
            "provider_options": {},
        },
        http_request=http_request,
    )
    return ok(
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "status_url": job["status_url"],
            "image_asset_id": image_asset["asset_id"],
            "mask_asset_id": mask_asset["asset_id"],
            "engine": engine,
        }
    )


@app.post("/v1/quick/psd:sync")
async def quick_psd_sync(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    remove_background: str = Form("auto"),
    resolution: int = Form(1024),
    resolution_depth: int = Form(720),
    steps: int = Form(30),
    seed: int = Form(42),
    experimental_part_salvage: bool = Form(True),
    wait_timeout_s: int = Form(900),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    options = _job_options(
        profile=profile,
        remove_background=remove_background,
        resolution=resolution,
        resolution_depth=resolution_depth,
        steps=steps,
        seed=seed,
        experimental_part_salvage=experimental_part_salvage,
    )
    job = await _create_and_enqueue_decompose(asset["asset_id"], options, http_request=http_request)
    try:
        job = await worker.wait(job["job_id"], timeout_s=float(wait_timeout_s))
    except asyncio.TimeoutError:
        job = storage.get_job(job["job_id"])
    return ok(_public_job(job))


@app.post("/v1/quick/package")
async def quick_package(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    profile: str = Form("balanced"),
    remove_background: str = Form("auto"),
    resolution: int = Form(1024),
    resolution_depth: int = Form(720),
    steps: int = Form(30),
    seed: int = Form(42),
    experimental_part_salvage: bool = Form(True),
    wait_timeout_s: int = Form(900),
    format: Literal["package_zip", "masks_zip", "layer_pngs_zip", "diagnostics_zip"] = Form("package_zip"),
    include: str = Form(""),
    filename: str = Form("quick_package.zip"),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    options = _job_options(
        profile=profile,
        remove_background=remove_background,
        resolution=resolution,
        resolution_depth=resolution_depth,
        steps=steps,
        seed=seed,
        experimental_part_salvage=experimental_part_salvage,
    )
    job = await _create_and_enqueue_decompose(asset["asset_id"], options, http_request=http_request)
    try:
        job = await worker.wait(job["job_id"], timeout_s=float(wait_timeout_s))
    except asyncio.TimeoutError:
        job = storage.get_job(job["job_id"])

    public_job = _public_job(job)
    if job.get("status") != "succeeded":
        return ok(
            {
                "asset_id": asset["asset_id"],
                "job": public_job,
                "export": None,
                "status": job.get("status"),
                "status_url": job.get("status_url"),
            }
        )

    include_list = _split_csv(include)
    artifacts = _select_export_artifacts(job["job_id"], format, include_list)
    zip_path = _zip_export(job["job_id"], format, artifacts)
    requested_name = Path(filename or "quick_package.zip").name
    if not requested_name.lower().endswith(".zip"):
        requested_name += ".zip"
    if requested_name != zip_path.name:
        renamed_path = zip_path.with_name(requested_name)
        zip_path.replace(renamed_path)
        zip_path = renamed_path
    export = storage.create_export(
        job_id=job["job_id"],
        kind=format,
        path=zip_path,
        options={
            "format": format,
            "include": include_list,
            "filename": filename,
            "quick": True,
        },
    )
    return ok(
        {
            "asset_id": asset["asset_id"],
            "job": public_job,
            "export": _public_export(export),
            "status": "succeeded",
            "download_url": export["download_url"],
        }
    )


@app.post("/v1/quick/remove-background")
async def quick_remove_background(
    http_request: FastAPIRequest,
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    t0: float = Form(24.0),
    t1: float = Form(95.0),
    feather: float = Form(0.8),
    despill: float = Form(0.75),
) -> dict[str, Any]:
    asset = storage.create_asset_from_upload(file)
    job = storage.create_job(
        "preprocess.background",
        inputs={"image": asset["asset_id"]},
        options={
            "mode": mode,
            "t0": float(t0),
            "t1": float(t1),
            "feather": float(feather),
            "despill": float(despill),
        },
    )
    job["quota"] = _consume_job_quota(http_request)
    storage.write_job(job)
    await _enqueue_job(job["job_id"])
    return ok(
        {
            "job_id": job["job_id"],
            "status": "queued",
            "status_url": job["status_url"],
            "asset_id": asset["asset_id"],
        }
    )


# ---------------------------------------------------------------------------
# Legacy compatibility endpoints.


def _resolve_source(psd_path: Path, source_path: str | None) -> Path:
    if source_path:
        return project_path(source_path)
    inferred = infer_see_through_source(psd_path)
    if inferred:
        return inferred
    raise HTTPException(status_code=400, detail="source_path is required and could not be inferred.")


@app.get("/jobs")
def legacy_list_jobs() -> list[dict[str, str]]:
    if not JOBS_DIR.exists():
        return []
    jobs = []
    for path in sorted(JOBS_DIR.iterdir(), reverse=True):
        if path.is_dir():
            jobs.append({"job_id": path.name, "path": str(path)})
    return jobs


@app.get("/jobs/{job_id}")
def legacy_get_job(job_id: str) -> dict:
    job_path = JOBS_DIR / job_id / "job.json"
    if not job_path.exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    return read_json(job_path)


@app.post("/images/remove-green-bg")
def remove_green_background(request: RemoveGreenBackgroundRequest) -> dict:
    source_path = project_path(request.source_path)
    if not source_path.exists():
        raise HTTPException(status_code=404, detail=f"Source not found: {source_path}")

    job_dir = project_path(request.job_dir) if request.job_dir else create_job_dir("remove_bg", source_path.stem)
    output_path = project_path(request.output_path) if request.output_path else job_dir / source_path.with_suffix(".png").name
    if output_path.exists() and not request.overwrite:
        raise HTTPException(status_code=409, detail=f"Output already exists: {output_path}")

    try:
        result = preprocess_green_background(
            source_path,
            output_path.parent,
            mode=request.mode,
            output_path=output_path,
            t0=request.t0,
            t1=request.t1,
            feather=request.feather,
            despill=request.despill,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    metadata = {
        "job_type": "remove_green_background",
        "source": str(source_path),
        "output": result.output_path,
        "report": result.to_dict(),
    }
    write_json(job_dir / "job.json", metadata)
    return {"job_id": job_dir.name, **metadata}


@app.post("/psd/enhance")
def enhance_psd(request: EnhancePsdRequest) -> dict:
    psd_path = project_path(request.psd_path)
    if not psd_path.exists():
        raise HTTPException(status_code=404, detail=f"PSD not found: {psd_path}")

    source_path = _resolve_source(psd_path, request.source_path)
    if not source_path.exists():
        raise HTTPException(status_code=404, detail=f"Source not found: {source_path}")

    job_dir = project_path(request.job_dir) if request.job_dir else create_job_dir("fpld", psd_path.stem)
    output_path = project_path(request.output_path) if request.output_path else job_dir / psd_path.name
    if output_path.exists() and not request.overwrite:
        raise HTTPException(status_code=409, detail=f"Output already exists: {output_path}")

    if psd_path.resolve() != output_path.resolve():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(psd_path.read_bytes())
        input_psd = output_path
    else:
        input_psd = psd_path

    try:
        result = enhance_psd_fidelity(
            psd_path=input_psd,
            source_path=source_path,
            output_path=output_path,
            work_dir=job_dir / "diagnostics",
            scope=request.scope,
            threshold=request.threshold,
            opacity=request.opacity,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    metadata = {
        "job_type": "fpld_enhance_psd",
        "source": str(source_path),
        "input_psd": str(psd_path),
        "output_psd": str(output_path),
        "diagnostics": str(job_dir / "diagnostics"),
        "report": result.to_dict(),
    }
    write_json(job_dir / "job.json", metadata)
    return {"job_id": job_dir.name, **metadata}


@app.post("/psd/backfill-visible")
def backfill_visible(request: BackfillVisibleRequest) -> dict:
    psd_path = project_path(request.psd_path)
    if not psd_path.exists():
        raise HTTPException(status_code=404, detail=f"PSD not found: {psd_path}")

    source_path = _resolve_source(psd_path, request.source_path)
    if not source_path.exists():
        raise HTTPException(status_code=404, detail=f"Source not found: {source_path}")

    job_dir = project_path(request.job_dir) if request.job_dir else create_job_dir("backfill", psd_path.stem)
    output_path = project_path(request.output_path) if request.output_path else job_dir / psd_path.name
    if output_path.exists() and not request.overwrite:
        raise HTTPException(status_code=409, detail=f"Output already exists: {output_path}")

    if psd_path.resolve() != output_path.resolve():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(psd_path.read_bytes())
        input_psd = output_path
    else:
        input_psd = psd_path

    try:
        result = backfill_visible_pixels(
            psd_path=input_psd,
            source_path=source_path,
            output_path=output_path,
            work_dir=job_dir / "diagnostics",
            alpha_threshold=request.alpha_threshold,
            source_alpha_threshold=request.source_alpha_threshold,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    metadata = {
        "job_type": "fpld_backfill_visible",
        "source": str(source_path),
        "input_psd": str(psd_path),
        "output_psd": str(output_path),
        "diagnostics": str(job_dir / "diagnostics"),
        "report": result.to_dict(),
    }
    write_json(job_dir / "job.json", metadata)
    return {"job_id": job_dir.name, **metadata}
