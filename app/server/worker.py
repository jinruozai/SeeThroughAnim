from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image

from app.core.fidelity import flatten_psd_rgba
from app.core.background import preprocess_green_background
from app.core.jobs import safe_slug
from app.core.masks import inpaint_image
from app.core.paths import PROJECT_HOME
from app.core.psd_parts import ExportedPsdPart, export_psd_parts

from . import ai_provider, assembly, regeneration, storage
from .config import get_config


DECOMPOSE_ENGINE_JOB_TYPES = {
    "decompose.full",
    "analyze.parts",
    "analyze.masks",
    "analyze.depth",
    "diagnose.parts",
}
ASSEMBLE_JOB_TYPES = {"assemble.psd", "assemble.layer_order"}
EDIT_JOB_TYPES = {"edit.inpaint", "edit.part_regenerate"}
SUPPORTED_JOB_TYPES = DECOMPOSE_ENGINE_JOB_TYPES | ASSEMBLE_JOB_TYPES | EDIT_JOB_TYPES | {"preprocess.background"}


class QueueFullError(RuntimeError):
    pass


class ApiWorker:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None
        self.running_job_id: str | None = None
        self._events: dict[str, asyncio.Event] = {}
        self._processes: dict[str, subprocess.Popen] = {}

    def start(self) -> None:
        if self.worker_task is None or self.worker_task.done():
            self.queue = asyncio.Queue()
            self._events = {}
            self._processes = {}
            self._mark_interrupted_jobs()
            self.worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        for process in list(self._processes.values()):
            terminate_process_tree(process)
        self._processes = {}
        if self.worker_task is not None:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None

    async def enqueue(self, job_id: str) -> dict[str, Any]:
        job = storage.get_job(job_id)
        if job["type"] not in SUPPORTED_JOB_TYPES:
            raise ValueError(f"Unsupported job type: {job['type']}")
        config = get_config()
        if self.queue.qsize() >= config.max_pending_jobs:
            raise QueueFullError(f"Queue is full: max_pending_jobs={config.max_pending_jobs}")

        event = self._events.setdefault(job_id, asyncio.Event())
        if event.is_set():
            event.clear()
        storage.update_job(
            job_id,
            status="queued",
            stage="queued",
            progress=0.0,
            queued_at=storage.now_iso(),
        )
        await self.queue.put(job_id)
        return storage.get_job(job_id)

    async def wait(self, job_id: str, timeout_s: float | None = None) -> dict[str, Any]:
        job = storage.get_job(job_id)
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job

        event = self._events.setdefault(job_id, asyncio.Event())
        await asyncio.wait_for(event.wait(), timeout=timeout_s)
        return storage.get_job(job_id)

    def snapshot(self) -> dict[str, Any]:
        queued = list(getattr(self.queue, "_queue", []))
        return {
            "mode": "single_gpu_worker",
            "running_job_id": self.running_job_id,
            "queued_job_ids": queued,
            "queued_count": len(queued),
            "max_pending_jobs": get_config().max_pending_jobs,
        }

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = storage.get_job(job_id)
        if job["status"] == "queued":
            job.update(
                {
                    "status": "cancelled",
                    "stage": "cancelled",
                    "progress": 0.0,
                    "finished_at": storage.now_iso(),
                    "error": {"code": "job_cancelled", "message": "Job cancelled while queued."},
                }
            )
            storage.write_job(job)
            self._events.setdefault(job_id, asyncio.Event()).set()
            return job
        if job["status"] == "running":
            job["cancel_requested"] = True
            job["stage"] = "cancelling"
            storage.write_job(job)
            process = self._processes.get(job_id)
            if process and process.poll() is None:
                terminate_process_tree(process)
            return job
        return job

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self.queue.get()
            try:
                job = storage.get_job(job_id)
                if job["status"] == "cancelled":
                    continue
                self.running_job_id = job_id
                await asyncio.to_thread(run_job, job_id)
            except Exception as exc:
                fail_job(job_id, exc)
            finally:
                self.running_job_id = None
                deliver_webhook(job_id)
                refresh_batch_after_job(job_id)
                self._events.setdefault(job_id, asyncio.Event()).set()
                self.queue.task_done()

    def _mark_interrupted_jobs(self) -> None:
        for job in storage.list_jobs():
            if job.get("status") in {"created", "queued", "running"}:
                job.update(
                    {
                        "status": "failed",
                        "stage": "interrupted",
                        "finished_at": storage.now_iso(),
                        "error": {
                            "code": "server_restarted",
                            "message": "Server restarted before this in-process job finished.",
                        },
                    }
                )
                storage.write_job(job)


worker = ApiWorker()


def fail_job(job_id: str, exc: Exception) -> None:
    job = storage.get_job(job_id)
    job.update(
        {
            "status": "failed",
            "stage": "failed",
            "finished_at": storage.now_iso(),
            "error": {"code": type(exc).__name__, "message": str(exc)},
        }
    )
    storage.write_job(job)


def terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    process.terminate()


def _public_webhook_job(job: dict[str, Any]) -> dict[str, Any]:
    public = dict(job)
    public.pop("job_dir", None)
    public.pop("command", None)
    return public


def deliver_webhook(job_id: str) -> None:
    try:
        job = storage.get_job(job_id)
    except Exception:
        return
    webhook_url = job.get("webhook_url")
    if not webhook_url:
        return

    payload = {
        "event": f"job.{job.get('status')}",
        "job_id": job_id,
        "status": job.get("status"),
        "data": _public_webhook_job(job),
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    delivery = {"delivered_at": storage.now_iso(), "url": webhook_url}
    try:
        request = Request(
            str(webhook_url),
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "SeeThroughAPI/1.0"},
        )
        with urlopen(request, timeout=5) as response:
            delivery["status_code"] = int(response.status)
            delivery["ok"] = 200 <= int(response.status) < 300
    except Exception as exc:
        delivery["ok"] = False
        delivery["error"] = str(exc)
    try:
        job = storage.get_job(job_id)
        job["webhook_delivery"] = delivery
        storage.write_job(job)
    except Exception:
        pass


def refresh_batch_after_job(job_id: str) -> dict[str, Any] | None:
    try:
        job = storage.get_job(job_id)
    except Exception:
        return None
    batch_ref = job.get("batch") if isinstance(job.get("batch"), dict) else None
    if not batch_ref:
        return None
    batch_id = batch_ref.get("batch_id")
    if not batch_id:
        return None
    try:
        batch = storage.get_batch(str(batch_id))
    except Exception:
        return None

    batch = _refresh_batch_state(batch)
    storage.write_batch(batch)
    if batch.get("status") in {"succeeded", "failed", "cancelled", "partial"}:
        deliver_batch_webhook(batch)
    return storage.get_batch(str(batch_id))


def _refresh_batch_state(batch: dict[str, Any]) -> dict[str, Any]:
    summary = {"total": len(batch.get("items") or []), "created": 0, "queued": 0, "running": 0, "succeeded": 0, "failed": 0, "cancelled": 0}
    refreshed_items = []
    for item in batch.get("items") or []:
        item = dict(item)
        job_id = item.get("job_id")
        if job_id:
            try:
                job = storage.get_job(str(job_id))
                item["job_status"] = job.get("status")
                item["job_stage"] = job.get("stage")
                item["job_progress"] = job.get("progress")
                item["status"] = job.get("status")
                if job.get("finished_at"):
                    item["finished_at"] = job.get("finished_at")
            except Exception:
                item["status"] = "failed"
                item["error"] = {"code": "job_missing", "message": "Batch job is missing."}
        status = str(item.get("status") or "created")
        if status in summary:
            summary[status] += 1
        refreshed_items.append(item)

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

    batch["items"] = refreshed_items
    batch["summary"] = summary
    previous_status = batch.get("status")
    batch["status"] = batch_status
    if batch_status in {"succeeded", "failed", "cancelled", "partial"}:
        batch.setdefault("finished_at", storage.now_iso())
        if previous_status != batch_status:
            batch["finished_at"] = storage.now_iso()
    return batch


def _public_webhook_batch(batch: dict[str, Any]) -> dict[str, Any]:
    public = dict(batch)
    public.pop("batch_dir", None)
    return public


def deliver_batch_webhook(batch: dict[str, Any]) -> None:
    webhook_url = batch.get("webhook_url")
    if not webhook_url:
        return
    event = f"batch.{batch.get('status')}"
    previous = batch.get("webhook_delivery") if isinstance(batch.get("webhook_delivery"), dict) else {}
    if previous.get("event") == event and previous.get("ok") is True:
        return

    payload = {
        "event": event,
        "batch_id": batch.get("batch_id"),
        "status": batch.get("status"),
        "data": _public_webhook_batch(batch),
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    delivery = {"event": event, "delivered_at": storage.now_iso(), "url": webhook_url}
    try:
        request = Request(
            str(webhook_url),
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "SeeThroughAPI/1.0"},
        )
        with urlopen(request, timeout=5) as response:
            delivery["status_code"] = int(response.status)
            delivery["ok"] = 200 <= int(response.status) < 300
    except Exception as exc:
        delivery["ok"] = False
        delivery["error"] = str(exc)
    try:
        latest = storage.get_batch(str(batch["batch_id"]))
        latest["webhook_delivery"] = delivery
        storage.write_batch(latest)
    except Exception:
        pass


def run_job(job_id: str) -> None:
    job = storage.get_job(job_id)
    if job["type"] == "decompose.full":
        run_decompose_full(job)
        return
    if job["type"] in DECOMPOSE_ENGINE_JOB_TYPES:
        run_analyze(job)
        return
    if job["type"] == "preprocess.background":
        run_preprocess_background(job)
        return
    if job["type"] == "edit.inpaint":
        run_edit_inpaint(job)
        return
    if job["type"] == "edit.part_regenerate":
        run_edit_part_regenerate(job)
        return
    if job["type"] == "assemble.psd":
        run_assemble_psd(job)
        return
    if job["type"] == "assemble.layer_order":
        run_assemble_layer_order(job)
        return
    raise ValueError(f"Unsupported job type: {job['type']}")


def _option(options: dict[str, Any], name: str, default: Any) -> Any:
    value = options.get(name, default)
    return default if value is None else value


def _bool_option(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _part_salvage_enabled(options: dict[str, Any]) -> bool:
    if _bool_option(options.get("disable_part_salvage", False)):
        return False
    if "part_salvage" in options:
        return _bool_option(options.get("part_salvage"))
    legacy = options.get("experimental_part_salvage")
    if _bool_option(legacy):
        return True
    return True


def _build_inference_command(image_path: Path, run_dir: Path, options: dict[str, Any], *, save_to_psd: bool) -> list[str]:
    runner = PROJECT_HOME / "app" / "bin" / "run_inference_quantized.bat"
    command = [
        str(runner),
        "--srcp",
        str(image_path),
        "--save_dir",
        str(run_dir),
        "--resolution",
        str(int(_option(options, "resolution", 1024))),
        "--resolution_depth",
        str(int(_option(options, "resolution_depth", 720))),
        "--num_inference_steps",
        str(int(_option(options, "steps", 30))),
        "--seed",
        str(int(_option(options, "seed", 42))),
        "--preprocess_background",
        str(_option(options, "remove_background", "auto")),
        "--no_group_offload",
    ]
    if save_to_psd:
        command.append("--save_to_psd")
    if _part_salvage_enabled(options):
        command.append("--part_salvage")
    else:
        command.append("--no_part_salvage")
    return command


def _run_inference_subprocess(job: dict[str, Any], *, stage: str, save_to_psd: bool) -> tuple[Path, float, int, Path, Path]:
    job_id = job["job_id"]
    options = dict(job.get("options") or {})
    inputs = dict(job.get("inputs") or {})
    image_asset_id = inputs.get("image")
    if not image_asset_id:
        raise ValueError("inputs.image is required")

    image_path = storage.asset_data_path(str(image_asset_id))
    job_dir = storage.job_dir(job_id)
    run_dir = job_dir / "run"
    log_dir = job_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_stem = str(job.get("type") or stage).replace(".", "_")
    stdout_path = log_dir / f"{log_stem}.out.log"
    stderr_path = log_dir / f"{log_stem}.err.log"
    command = _build_inference_command(image_path, run_dir, options, save_to_psd=save_to_psd)

    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage=stage,
        progress=0.05,
        started_at=storage.now_iso(),
        command=command,
    )

    with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
        "w",
        encoding="utf-8",
        errors="replace",
    ) as stderr:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_HOME,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        worker._processes[job_id] = process
        storage.update_job(job_id, process_id=process.pid)
        returncode = process.wait()
        worker._processes.pop(job_id, None)

    elapsed = time.perf_counter() - started
    storage.add_artifact(job_id, kind="stdout_log", path=stdout_path, asset_type="log")
    storage.add_artifact(job_id, kind="stderr_log", path=stderr_path, asset_type="log")
    return run_dir, elapsed, returncode, stdout_path, stderr_path


def _finish_cancelled_process(job_id: str, *, elapsed: float, returncode: int) -> bool:
    latest_job = storage.get_job(job_id)
    if not latest_job.get("cancel_requested"):
        return False

    latest_job.update(
        {
            "status": "cancelled",
            "stage": "cancelled",
            "progress": 0.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed, "returncode": returncode},
            "error": {"code": "job_cancelled", "message": "Job cancelled while running."},
        }
    )
    storage.write_job(latest_job)
    return True


def run_decompose_full(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    run_dir, elapsed, returncode, _stdout_path, _stderr_path = _run_inference_subprocess(
        job,
        stage="decompose.full",
        save_to_psd=True,
    )

    if _finish_cancelled_process(job_id, elapsed=elapsed, returncode=returncode):
        return

    if returncode != 0:
        raise RuntimeError(f"decompose.full failed with exit code {returncode}")

    storage.update_job(job_id, stage="collecting_artifacts", progress=0.9)
    artifacts = collect_decompose_artifacts(job_id, run_dir)
    job = storage.get_job(job_id)
    stats = dict(job.get("stats") or {})
    stats.update({"total_time_s": elapsed, "returncode": returncode})
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": stats,
            "result": artifacts,
        }
    )
    storage.write_job(job)


def run_analyze(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    run_dir, elapsed, returncode, _stdout_path, _stderr_path = _run_inference_subprocess(
        job,
        stage=str(job["type"]),
        save_to_psd=False,
    )

    if _finish_cancelled_process(job_id, elapsed=elapsed, returncode=returncode):
        return

    if returncode != 0:
        raise RuntimeError(f"{job['type']} failed with exit code {returncode}")

    storage.update_job(job_id, stage="collecting_artifacts", progress=0.9)
    artifacts = collect_analyze_artifacts(job_id, run_dir)
    job = storage.get_job(job_id)
    stats = dict(job.get("stats") or {})
    stats.update({"total_time_s": elapsed, "returncode": returncode})
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": stats,
            "result": artifacts,
        }
    )
    storage.write_job(job)


def collect_decompose_artifacts(job_id: str, run_dir: Path) -> dict[str, Any]:
    psd_candidates = sorted(path for path in run_dir.glob("*.psd") if not path.name.endswith("_depth.psd"))
    if not psd_candidates:
        raise FileNotFoundError(f"No PSD output found under {run_dir}")

    psd_path = psd_candidates[0]
    stem = psd_path.stem
    saved_dir = run_dir / stem
    job_dir = storage.job_dir(job_id)
    preview_path = job_dir / "preview.png"
    metadata_path = Path(str(psd_path) + ".json")
    depth_psd = run_dir / f"{stem}_depth.psd"

    preview = flatten_psd_rgba(psd_path)
    preview.save(preview_path)

    created: dict[str, Any] = {}
    created["psd"] = storage.add_artifact(job_id, kind="psd", path=psd_path, asset_type="psd")
    created["preview"] = storage.add_artifact(job_id, kind="preview", path=preview_path, asset_type="preview")

    if metadata_path.exists():
        created["metadata"] = storage.add_artifact(
            job_id,
            kind="metadata",
            path=metadata_path,
            asset_type="metadata",
            filename="metadata.json",
        )
        parts_path = job_dir / "parts.json"
        metadata = storage.read_json(metadata_path)
        parts_payload = collect_part_assets(
            job_id,
            psd_path=psd_path,
            depth_psd_path=depth_psd if depth_psd.exists() else None,
            metadata=metadata,
        )
        storage.write_json(parts_path, parts_payload)
        created["parts"] = storage.add_artifact(job_id, kind="parts", path=parts_path, asset_type="metadata")

    diagnostics = {"job_id": job_id, "reports": {}}
    for name, kind in (
        ("layer_order.json", "layer_order"),
        ("part_salvage.json", "part_salvage"),
        ("instance_split.json", "instance_split"),
        ("stats.json", "stats"),
    ):
        path = saved_dir / name
        if path.exists():
            created[kind] = storage.add_artifact(job_id, kind=kind, path=path, asset_type="metadata", filename=name)
            try:
                diagnostics["reports"][kind] = storage.read_json(path)
            except Exception:
                pass

    diagnostics_path = job_dir / "diagnostics.json"
    storage.write_json(diagnostics_path, diagnostics)
    created["diagnostics"] = storage.add_artifact(
        job_id,
        kind="diagnostics",
        path=diagnostics_path,
        asset_type="diagnostics",
    )

    if depth_psd.exists():
        created["depth_psd"] = storage.add_artifact(job_id, kind="depth_psd", path=depth_psd, asset_type="psd")

    return {
        "output_dir": str(run_dir),
        "saved_dir": str(saved_dir),
        "psd_path": str(psd_path),
        "preview_path": str(preview_path),
        "artifacts": created,
    }


def collect_analyze_artifacts(job_id: str, run_dir: Path) -> dict[str, Any]:
    info_candidates = sorted(run_dir.glob("*/optimized/info.json"))
    if not info_candidates:
        raise FileNotFoundError(f"No analyze metadata found under {run_dir}")

    metadata_path = info_candidates[0]
    optimized_dir = metadata_path.parent
    saved_dir = optimized_dir.parent
    job_dir = storage.job_dir(job_id)
    metadata = storage.read_json(metadata_path)

    created: dict[str, Any] = {}
    created["metadata"] = storage.add_artifact(
        job_id,
        kind="metadata",
        path=metadata_path,
        asset_type="metadata",
        filename="metadata.json",
    )

    parts_path = job_dir / "parts.json"
    parts_payload = collect_folder_part_assets(
        job_id,
        optimized_dir=optimized_dir,
        saved_dir=saved_dir,
        metadata=metadata,
    )
    storage.write_json(parts_path, parts_payload)
    created["parts"] = storage.add_artifact(job_id, kind="parts", path=parts_path, asset_type="metadata")

    diagnostics = {"job_id": job_id, "reports": {}}
    for name, kind in (
        ("head_crop.json", "head_crop"),
        ("part_salvage.json", "part_salvage"),
        ("instance_split.json", "instance_split"),
        ("stats.json", "stats"),
    ):
        path = saved_dir / name
        if path.exists():
            created[kind] = storage.add_artifact(job_id, kind=kind, path=path, asset_type="metadata", filename=name)
            try:
                diagnostics["reports"][kind] = storage.read_json(path)
            except Exception:
                pass

    reconstruction_path = saved_dir / "reconstruction.png"
    if reconstruction_path.exists():
        created["reconstruction"] = storage.add_artifact(
            job_id,
            kind="reconstruction",
            path=reconstruction_path,
            asset_type="preview",
            filename="reconstruction.png",
        )

    diagnostics_path = job_dir / "diagnostics.json"
    storage.write_json(diagnostics_path, diagnostics)
    created["diagnostics"] = storage.add_artifact(
        job_id,
        kind="diagnostics",
        path=diagnostics_path,
        asset_type="diagnostics",
    )

    return {
        "output_dir": str(run_dir),
        "saved_dir": str(saved_dir),
        "optimized_dir": str(optimized_dir),
        "metadata_path": str(metadata_path),
        "artifacts": created,
    }


def collect_part_assets(
    job_id: str,
    *,
    psd_path: Path,
    depth_psd_path: Path | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    raw_parts = metadata.get("parts") if isinstance(metadata.get("parts"), dict) else {}
    exported_parts = export_psd_parts(psd_path, storage.job_dir(job_id) / "parts", depth_psd_path=depth_psd_path)
    part_records = []

    for exported in exported_parts:
        source_meta = dict(raw_parts.get(exported.name) or {})
        artifact_map = _register_part_artifacts(job_id, exported)
        part_url_id = quote(exported.part_id, safe="")
        record = {
            "part_id": exported.part_id,
            "name": exported.name,
            "tag": source_meta.get("tag", exported.name),
            "index": exported.index,
            "bounds": list(exported.bounds),
            "xyxy": source_meta.get("xyxy", list(exported.bounds)),
            "depth_median": source_meta.get("depth_median"),
            "metadata": source_meta,
            "artifacts": {role: artifact["artifact_id"] for role, artifact in artifact_map.items()},
            "downloads": {
                role: f"/v1/jobs/{job_id}/parts/{part_url_id}/{role}"
                for role in artifact_map
            },
        }
        part_records.append(record)

    return {
        "job_id": job_id,
        "frame_size": metadata.get("frame_size"),
        "parts": part_records,
        "parts_by_id": {part["part_id"]: part for part in part_records},
        "parts_map": raw_parts,
        "instance_split": metadata.get("instance_split"),
        "part_salvage": metadata.get("part_salvage"),
        "layer_order": metadata.get("layer_order"),
    }


def collect_folder_part_assets(
    job_id: str,
    *,
    optimized_dir: Path,
    saved_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    raw_parts = metadata.get("parts") if isinstance(metadata.get("parts"), dict) else {}
    canvas_size = _source_canvas_size(saved_dir, metadata)
    part_records = []

    for index, (name, raw_meta) in enumerate(raw_parts.items()):
        source_meta = dict(raw_meta or {})
        cutout_path = optimized_dir / f"{name}.png"
        depth_path = optimized_dir / f"{name}_depth.png"
        if not cutout_path.exists():
            continue

        part_id = str(source_meta.get("tag") or name)
        bounds = _part_bounds(source_meta, cutout_path, canvas_size)
        artifact_map = _register_folder_part_artifacts(
            job_id,
            part_id=part_id,
            name=str(name),
            index=index,
            bounds=bounds,
            cutout_path=cutout_path,
            depth_path=depth_path if depth_path.exists() else None,
            canvas_size=canvas_size,
        )
        part_url_id = quote(part_id, safe="")
        record = {
            "part_id": part_id,
            "name": str(name),
            "tag": source_meta.get("tag", name),
            "index": index,
            "bounds": list(bounds),
            "xyxy": source_meta.get("xyxy", list(bounds)),
            "depth_median": source_meta.get("depth_median"),
            "metadata": source_meta,
            "artifacts": {role: artifact["artifact_id"] for role, artifact in artifact_map.items()},
            "downloads": {
                role: f"/v1/jobs/{job_id}/parts/{part_url_id}/{role}"
                for role in artifact_map
            },
        }
        part_records.append(record)

    return {
        "job_id": job_id,
        "frame_size": metadata.get("frame_size"),
        "parts": part_records,
        "parts_by_id": {part["part_id"]: part for part in part_records},
        "parts_map": raw_parts,
        "instance_split": metadata.get("instance_split"),
        "part_salvage": metadata.get("part_salvage"),
        "layer_order": metadata.get("layer_order"),
    }


def _register_part_artifacts(job_id: str, exported: ExportedPsdPart) -> dict[str, dict[str, Any]]:
    common = {
        "part_id": exported.part_id,
        "name": exported.name,
        "index": exported.index,
    }
    artifacts = {
        "cutout": storage.add_artifact(
            job_id,
            kind="part_cutout",
            path=exported.cutout_path,
            asset_type="part_cutout",
            metadata={**common, "role": "cutout"},
        ),
        "alpha": storage.add_artifact(
            job_id,
            kind="part_alpha",
            path=exported.alpha_path,
            asset_type="part_alpha",
            metadata={**common, "role": "alpha"},
        ),
        "mask": storage.add_artifact(
            job_id,
            kind="part_mask",
            path=exported.mask_path,
            asset_type="part_mask",
            metadata={**common, "role": "mask"},
        ),
    }
    if exported.depth_path:
        artifacts["depth"] = storage.add_artifact(
            job_id,
            kind="part_depth",
            path=exported.depth_path,
            asset_type="part_depth",
            metadata={**common, "role": "depth"},
        )
    return artifacts


def _source_canvas_size(saved_dir: Path, metadata: dict[str, Any]) -> tuple[int, int]:
    source_path = saved_dir / "src_img.png"
    if source_path.exists():
        with Image.open(source_path) as source:
            return (int(source.width), int(source.height))
    frame_size = metadata.get("frame_size")
    if isinstance(frame_size, list) and len(frame_size) >= 2:
        return (int(frame_size[1]), int(frame_size[0]))
    raise FileNotFoundError(f"Cannot resolve analyze canvas size under {saved_dir}")


def _part_bounds(source_meta: dict[str, Any], cutout_path: Path, canvas_size: tuple[int, int]) -> tuple[int, int, int, int]:
    xyxy = source_meta.get("xyxy")
    if isinstance(xyxy, list) and len(xyxy) >= 4:
        left, top, right, bottom = [int(round(float(value))) for value in xyxy[:4]]
        return (
            max(0, min(canvas_size[0], left)),
            max(0, min(canvas_size[1], top)),
            max(0, min(canvas_size[0], right)),
            max(0, min(canvas_size[1], bottom)),
        )
    with Image.open(cutout_path) as cutout:
        return (0, 0, min(canvas_size[0], int(cutout.width)), min(canvas_size[1], int(cutout.height)))


def _paste_part_on_canvas(image: Image.Image, bounds: tuple[int, int, int, int], canvas_size: tuple[int, int], mode: str) -> Image.Image:
    fill = (0, 0, 0, 0) if mode == "RGBA" else 255
    canvas = Image.new(mode, canvas_size, fill)
    left, top, right, bottom = bounds
    if right <= left or bottom <= top:
        return canvas
    if image.mode != mode:
        image = image.convert(mode)
    max_width = max(0, canvas_size[0] - left)
    max_height = max(0, canvas_size[1] - top)
    if image.width > max_width or image.height > max_height:
        image = image.crop((0, 0, min(image.width, max_width), min(image.height, max_height)))
    if mode == "RGBA":
        canvas.alpha_composite(image, (left, top))
    else:
        canvas.paste(image, (left, top))
    return canvas


def _register_folder_part_artifacts(
    job_id: str,
    *,
    part_id: str,
    name: str,
    index: int,
    bounds: tuple[int, int, int, int],
    cutout_path: Path,
    depth_path: Path | None,
    canvas_size: tuple[int, int],
) -> dict[str, dict[str, Any]]:
    part_dir = storage.job_dir(job_id) / "parts" / "analyze"
    cutout_dir = part_dir / "cutouts"
    alpha_dir = part_dir / "alpha"
    mask_dir = part_dir / "masks"
    depth_dir = part_dir / "depth"
    for directory in (cutout_dir, alpha_dir, mask_dir, depth_dir):
        directory.mkdir(parents=True, exist_ok=True)

    stem = f"{index:03d}_{safe_slug(part_id, fallback=f'part_{index:03d}')}"
    with Image.open(cutout_path) as cutout_image:
        full_cutout = _paste_part_on_canvas(cutout_image.convert("RGBA"), bounds, canvas_size, "RGBA")
    alpha = full_cutout.getchannel("A")
    mask = alpha.point(lambda px: 255 if px > 0 else 0)

    full_cutout_path = cutout_dir / f"{stem}.png"
    alpha_path = alpha_dir / f"{stem}_alpha.png"
    mask_path = mask_dir / f"{stem}_mask.png"
    full_cutout.save(full_cutout_path)
    alpha.save(alpha_path)
    mask.save(mask_path)

    common = {
        "part_id": part_id,
        "name": name,
        "index": index,
        "bounds": list(bounds),
    }
    artifacts = {
        "cutout": storage.add_artifact(
            job_id,
            kind="part_cutout",
            path=full_cutout_path,
            asset_type="part_cutout",
            metadata={**common, "role": "cutout"},
        ),
        "alpha": storage.add_artifact(
            job_id,
            kind="part_alpha",
            path=alpha_path,
            asset_type="part_alpha",
            metadata={**common, "role": "alpha"},
        ),
        "mask": storage.add_artifact(
            job_id,
            kind="part_mask",
            path=mask_path,
            asset_type="part_mask",
            metadata={**common, "role": "mask"},
        ),
    }
    if depth_path is not None:
        with Image.open(depth_path) as depth_image:
            full_depth = _paste_part_on_canvas(depth_image.convert("L"), bounds, canvas_size, "L")
        full_depth_path = depth_dir / f"{stem}_depth.png"
        full_depth.save(full_depth_path)
        artifacts["depth"] = storage.add_artifact(
            job_id,
            kind="part_depth",
            path=full_depth_path,
            asset_type="part_depth",
            metadata={**common, "role": "depth"},
        )
    return artifacts


def run_preprocess_background(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    options = dict(job.get("options") or {})
    inputs = dict(job.get("inputs") or {})
    image_asset_id = inputs.get("image")
    if not image_asset_id:
        raise ValueError("inputs.image is required")

    image_path = storage.asset_data_path(str(image_asset_id))
    job_dir = storage.job_dir(job_id)
    run_dir = job_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / f"{image_path.stem}_background.png"
    report_path = job_dir / "background_report.json"

    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage="preprocess.background",
        progress=0.2,
        started_at=storage.now_iso(),
    )
    result = preprocess_green_background(
        image_path,
        run_dir,
        mode=str(_option(options, "mode", _option(options, "remove_background", "auto"))),
        output_path=output_path,
        t0=float(_option(options, "t0", 24.0)),
        t1=float(_option(options, "t1", 95.0)),
        feather=float(_option(options, "feather", 0.8)),
        despill=float(_option(options, "despill", 0.75)),
    )
    if result.output_path is None:
        shutil.copy2(image_path, output_path)
        result.output_path = str(output_path)
    storage.write_json(report_path, result.to_dict())

    elapsed = time.perf_counter() - started
    image_artifact = storage.add_artifact(job_id, kind="image", path=output_path, asset_type="image")
    report_artifact = storage.add_artifact(
        job_id,
        kind="metadata",
        path=report_path,
        asset_type="metadata",
        filename="background_report.json",
    )
    job = storage.get_job(job_id)
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed},
            "result": {
                "applied": result.applied,
                "reason": result.reason,
                "image": image_artifact,
                "metadata": report_artifact,
            },
        }
    )
    storage.write_job(job)


def run_edit_inpaint(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    options = dict(job.get("options") or {})
    inputs = dict(job.get("inputs") or {})
    image_asset_id = inputs.get("image")
    mask_asset_id = inputs.get("mask")
    if not image_asset_id:
        raise ValueError("inputs.image is required")
    if not mask_asset_id:
        raise ValueError("inputs.mask is required")

    image_path = storage.asset_data_path(str(image_asset_id))
    mask_path = storage.asset_data_path(str(mask_asset_id))
    job_dir = storage.job_dir(job_id)
    run_dir = job_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / f"{image_path.stem}_inpaint.png"
    report_path = job_dir / "inpaint_report.json"
    log_dir = job_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    engine = str(_option(options, "engine", "opencv"))

    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage="edit.inpaint",
        progress=0.2,
        started_at=storage.now_iso(),
    )
    provider_report: dict[str, Any] | None = None
    if engine == "ai":
        ai_result = ai_provider.run_ai_inpaint(
            image_path=image_path,
            mask_path=mask_path,
            output_path=output_path,
            prompt=options.get("prompt"),
            negative_prompt=options.get("negative_prompt"),
            seed=options.get("seed"),
            strength=options.get("strength"),
            provider_options=options.get("provider_options") or {},
            log_dir=log_dir,
        )
        provider_report = ai_result.report
    elif engine == "opencv":
        result = inpaint_image(
            image_path,
            mask_path,
            threshold=int(_option(options, "threshold", 0)),
            radius=float(_option(options, "radius", 3.0)),
            algorithm=str(_option(options, "algorithm", "telea")),
        )
        result.save(output_path)
    else:
        raise ValueError(f"Unsupported inpaint engine: {engine}")
    elapsed = time.perf_counter() - started

    report = {
        "job_id": job_id,
        "engine": engine,
        "algorithm": str(_option(options, "algorithm", "telea")),
        "radius": float(_option(options, "radius", 3.0)),
        "threshold": int(_option(options, "threshold", 0)),
        "prompt": options.get("prompt"),
        "negative_prompt": options.get("negative_prompt"),
        "seed": options.get("seed"),
        "strength": options.get("strength"),
        "image_asset_id": str(image_asset_id),
        "mask_asset_id": str(mask_asset_id),
        "output": str(output_path),
        "provider": provider_report,
    }
    storage.write_json(report_path, report)
    image_artifact = storage.add_artifact(job_id, kind="image", path=output_path, asset_type="image")
    report_artifact = storage.add_artifact(
        job_id,
        kind="metadata",
        path=report_path,
        asset_type="metadata",
        filename="inpaint_report.json",
    )

    job = storage.get_job(job_id)
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed},
            "result": {
                "engine": engine,
                "provider": provider_report,
                "image": image_artifact,
                "metadata": report_artifact,
            },
        }
    )
    storage.write_job(job)


def run_edit_part_regenerate(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    inputs = dict(job.get("inputs") or {})
    options = dict(job.get("options") or {})
    source_job_id = _source_job_id(inputs)
    part_id = inputs.get("part_id")
    if not part_id:
        raise ValueError("inputs.part_id is required")
    engine = str(_option(options, "engine", "prepare"))
    if engine not in {"prepare", "mask_prepare", "ai"}:
        raise ValueError(f"Unsupported part regeneration engine: {engine}")

    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage="edit.part_regenerate.prepare",
        progress=0.2,
        started_at=storage.now_iso(),
    )
    preparation = regeneration.prepare_part_regeneration(
        source_job_id,
        str(part_id),
        output_dir=storage.job_dir(job_id) / "run" / "part_regenerate",
        mode=str(_option(options, "mode", "hidden_and_seam")),
        seam_radius=int(_option(options, "seam_radius", 8)),
        alpha_threshold=int(_option(options, "alpha_threshold", 8)),
        use_visible_original_as_lock=bool(_option(options, "use_visible_original_as_lock", True)),
        layer_order=options.get("layer_order"),
        prompt=options.get("prompt"),
        negative_prompt=options.get("negative_prompt"),
        seed=options.get("seed"),
        strength=options.get("strength"),
    )
    storage.update_job(job_id, stage="edit.part_regenerate.artifacts", progress=0.75)
    artifact_specs = {
        "full_part_mask": ("part_regenerate_full_mask", "mask"),
        "visible_mask": ("part_regenerate_visible_mask", "mask"),
        "hidden_mask": ("part_regenerate_hidden_mask", "mask"),
        "seam_mask": ("part_regenerate_seam_mask", "mask"),
        "generation_mask": ("part_regenerate_generation_mask", "mask"),
        "lock_mask": ("part_regenerate_lock_mask", "mask"),
        "context_cutout": ("part_regenerate_context_cutout", "part_cutout"),
        "visible_source_cutout": ("part_regenerate_visible_source_cutout", "part_cutout"),
        "report": ("part_regenerate_prepare", "metadata"),
    }
    artifacts = {}
    for key, (kind, asset_type) in artifact_specs.items():
        path = preparation.paths.get(key)
        if path is not None and path.exists():
            artifacts[key] = storage.add_artifact(
                job_id,
                kind=kind,
                path=path,
                asset_type=asset_type,
                filename=path.name,
                metadata={
                    "source_job_id": source_job_id,
                    "part_id": preparation.part_id,
                    "mode": preparation.mode,
                    "role": key,
                },
            )
    variant = None
    provider_report = None
    if engine == "ai":
        storage.update_job(job_id, stage="edit.part_regenerate.ai", progress=0.85)
        generated_path = storage.job_dir(job_id) / "run" / "part_regenerate" / "generated_cutout.png"
        ai_result = ai_provider.run_ai_inpaint(
            image_path=preparation.paths["context_cutout"],
            mask_path=preparation.paths["generation_mask"],
            output_path=generated_path,
            prompt=options.get("prompt"),
            negative_prompt=options.get("negative_prompt"),
            seed=options.get("seed"),
            strength=options.get("strength"),
            provider_options=options.get("provider_options") or {},
            log_dir=storage.job_dir(job_id) / "logs",
        )
        provider_report = ai_result.report
        generated_artifact = storage.add_artifact(
            job_id,
            kind="part_regenerate_generated_cutout",
            path=generated_path,
            asset_type="part_cutout",
            filename="generated_cutout.png",
            metadata={
                "source_job_id": source_job_id,
                "part_id": preparation.part_id,
                "mode": preparation.mode,
                "role": "generated_cutout",
            },
        )
        original_artifact = assembly.part_artifact(source_job_id, preparation.part_id, "cutout")
        original_asset = storage.get_asset(original_artifact["asset_id"])
        generated_asset = storage.get_asset(generated_artifact["asset_id"])
        original_size = (int(original_asset.get("width", 0)), int(original_asset.get("height", 0)))
        generated_size = (int(generated_asset.get("width", 0)), int(generated_asset.get("height", 0)))
        if generated_size != original_size:
            raise RuntimeError(f"AI generated cutout size must match original: generated={generated_size}, original={original_size}")
        artifacts["generated_cutout"] = generated_artifact
        variant = storage.create_variant(
            source_job_id,
            part_id=preparation.part_id,
            cutout_asset_id=generated_artifact["asset_id"],
            label=f"ai_{job_id}",
            source="ai",
            metadata={
                "regenerate_job_id": job_id,
                "mode": preparation.mode,
                "provider": provider_report,
                "prompt": options.get("prompt"),
                "negative_prompt": options.get("negative_prompt"),
                "seed": options.get("seed"),
                "strength": options.get("strength"),
            },
        )
    elapsed = time.perf_counter() - started

    job = storage.get_job(job_id)
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed},
            "result": {
                "engine": "ai" if engine == "ai" else "prepare",
                "source_job_id": source_job_id,
                "part_id": preparation.part_id,
                "mode": preparation.mode,
                "variant_id": variant["variant_id"] if variant else None,
                "variant": variant,
                "ai_provider": provider_report,
                "artifacts": artifacts,
                "report": preparation.report,
            },
        }
    )
    storage.write_job(job)


def _source_job_id(inputs: dict[str, Any]) -> str:
    source_job_id = inputs.get("source_job") or inputs.get("source_job_id") or inputs.get("job")
    if not source_job_id:
        raise ValueError("inputs.source_job is required")
    return str(source_job_id)


def _optional_layers(value: Any) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("options.layers must be a list when provided")
    return [str(item) for item in value]


def run_assemble_psd(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    inputs = dict(job.get("inputs") or {})
    options = dict(job.get("options") or {})
    source_job_id = _source_job_id(inputs)
    storage.get_job(source_job_id)

    layers = _optional_layers(options.get("layers"))
    append_missing = bool(_option(options, "append_missing", True))
    filename = str(_option(options, "filename", "assembled.psd"))

    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage="assemble.psd",
        progress=0.2,
        started_at=storage.now_iso(),
    )
    sources, canvas_size, order = assembly.resolve_layer_sources(source_job_id, layers, append_missing=append_missing)
    storage.update_job(job_id, stage="assemble.psd.rebuild", progress=0.65)
    artifacts = assembly.rebuild_psd_for_job(
        source_job_id,
        sources,
        canvas_size,
        filename,
        order,
        artifact_job_id=job_id,
    )
    elapsed = time.perf_counter() - started

    job = storage.get_job(job_id)
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed},
            "result": {
                "source_job_id": source_job_id,
                "order": order,
                "canvas_size": list(canvas_size),
                "artifacts": artifacts,
                "psd_url": artifacts["psd"]["download_url"],
                "preview_url": artifacts["preview"]["download_url"],
            },
        }
    )
    storage.write_job(job)


def run_assemble_layer_order(job: dict[str, Any]) -> None:
    job_id = job["job_id"]
    inputs = dict(job.get("inputs") or {})
    options = dict(job.get("options") or {})
    source_job_id = _source_job_id(inputs)
    storage.get_job(source_job_id)

    layers = _optional_layers(options.get("layers"))
    append_missing = bool(_option(options, "append_missing", True))
    started = time.perf_counter()
    storage.update_job(
        job_id,
        status="running",
        stage="assemble.layer_order",
        progress=0.3,
        started_at=storage.now_iso(),
    )
    _sources, canvas_size, order = assembly.resolve_layer_sources(source_job_id, layers, append_missing=append_missing)
    report_path = storage.job_dir(job_id) / "run" / "layer_order.json"
    storage.write_json(
        report_path,
        {
            "source_job_id": source_job_id,
            "order": order,
            "canvas_size": list(canvas_size),
            "append_missing": append_missing,
        },
    )
    artifact = storage.add_artifact(
        job_id,
        kind="layer_order",
        path=report_path,
        asset_type="metadata",
        filename="layer_order.json",
    )
    elapsed = time.perf_counter() - started

    job = storage.get_job(job_id)
    job.update(
        {
            "status": "succeeded",
            "stage": "completed",
            "progress": 1.0,
            "finished_at": storage.now_iso(),
            "stats": {"total_time_s": elapsed},
            "result": {
                "source_job_id": source_job_id,
                "order": order,
                "canvas_size": list(canvas_size),
                "metadata": artifact,
            },
        }
    )
    storage.write_job(job)
