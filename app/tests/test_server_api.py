from __future__ import annotations

import tempfile
import unittest
import os
import asyncio
import json
import threading
import time
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
from psd_tools import PSDImage

from app.server import main, storage
from app.server.worker import ApiWorker, QueueFullError, collect_analyze_artifacts, collect_part_assets, deliver_webhook, refresh_batch_after_job


class ServerApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.old_storage_paths = (
            storage.API_ASSETS_DIR,
            storage.API_JOBS_DIR,
            storage.API_EXPORTS_DIR,
            storage.API_PRESETS_DIR,
            storage.API_QUOTA_DIR,
            storage.API_BATCHES_DIR,
        )
        self.old_main_paths = (
            main.API_ASSETS_DIR,
            main.API_JOBS_DIR,
            main.API_EXPORTS_DIR,
            main.API_PRESETS_DIR,
            main.API_QUOTA_DIR,
            main.API_BATCHES_DIR,
        )
        storage.API_ASSETS_DIR = root / "assets"
        storage.API_JOBS_DIR = root / "jobs"
        storage.API_EXPORTS_DIR = root / "exports"
        storage.API_PRESETS_DIR = root / "presets"
        storage.API_QUOTA_DIR = root / "quota"
        storage.API_BATCHES_DIR = root / "batches"
        main.API_ASSETS_DIR = storage.API_ASSETS_DIR
        main.API_JOBS_DIR = storage.API_JOBS_DIR
        main.API_EXPORTS_DIR = storage.API_EXPORTS_DIR
        main.API_PRESETS_DIR = storage.API_PRESETS_DIR
        main.API_QUOTA_DIR = storage.API_QUOTA_DIR
        main.API_BATCHES_DIR = storage.API_BATCHES_DIR
        for path in (
            storage.API_ASSETS_DIR,
            storage.API_JOBS_DIR,
            storage.API_EXPORTS_DIR,
            storage.API_PRESETS_DIR,
            storage.API_QUOTA_DIR,
            storage.API_BATCHES_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        (
            storage.API_ASSETS_DIR,
            storage.API_JOBS_DIR,
            storage.API_EXPORTS_DIR,
            storage.API_PRESETS_DIR,
            storage.API_QUOTA_DIR,
            storage.API_BATCHES_DIR,
        ) = self.old_storage_paths
        (
            main.API_ASSETS_DIR,
            main.API_JOBS_DIR,
            main.API_EXPORTS_DIR,
            main.API_PRESETS_DIR,
            main.API_QUOTA_DIR,
            main.API_BATCHES_DIR,
        ) = self.old_main_paths
        self.tmp.cleanup()

    def test_asset_upload_and_delete(self) -> None:
        with TestClient(main.app) as client:
            response = client.post(
                "/v1/assets",
                files={"file": ("green.png", _png_bytes(), "image/png")},
            )
            self.assertEqual(response.status_code, 200)
            asset = response.json()["data"]
            self.assertIn("asset_id", asset)
            self.assertNotIn("path", asset)

            delete_response = client.delete(f"/v1/assets/{asset['asset_id']}")
            self.assertEqual(delete_response.status_code, 200)
            self.assertTrue(delete_response.json()["data"]["deleted"])

    def test_request_id_and_error_envelope(self) -> None:
        request_id = "req-unit-test"
        with TestClient(main.app) as client:
            health = client.get("/v1/health", headers={"X-Request-ID": request_id})
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.headers["X-Request-ID"], request_id)
            self.assertEqual(health.json()["request_id"], request_id)

            missing = client.get("/v1/assets/asset_missing", headers={"X-Request-ID": request_id})
            self.assertEqual(missing.status_code, 404)
            payload = missing.json()
            self.assertEqual(payload["request_id"], request_id)
            self.assertEqual(payload["error"]["code"], "not_found")
            self.assertIn("message", payload["error"])

    def test_optional_api_key_auth(self) -> None:
        os.environ["SEETHROUGH_API_KEY"] = "secret"
        try:
            with TestClient(main.app) as client:
                self.assertEqual(client.get("/v1/health").status_code, 200)
                self.assertEqual(client.get("/v1/system/info").status_code, 401)
                self.assertEqual(client.get("/v1/system/info").json()["error"]["code"], "unauthorized")
                response = client.get("/v1/system/info", headers={"X-API-Key": "secret"})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["data"]["auth_enabled"])
        finally:
            os.environ.pop("SEETHROUGH_API_KEY", None)

    def test_daily_job_quota(self) -> None:
        os.environ["SEETHROUGH_QUOTA_ENABLED"] = "true"
        os.environ["SEETHROUGH_QUOTA_DAILY_JOBS"] = "1"
        headers = {"X-API-Key": "quota-principal"}
        try:
            with TestClient(main.app) as client:
                quota_response = client.get("/v1/system/quota", headers=headers)
                self.assertEqual(quota_response.status_code, 200)
                self.assertEqual(quota_response.json()["data"]["usage"]["jobs"], 0)

                first = client.post(
                    "/v1/jobs",
                    headers=headers,
                    json={"type": "preprocess.background", "inputs": {"image": "asset_missing"}},
                )
                self.assertEqual(first.status_code, 200)
                self.assertEqual(first.json()["data"]["quota"]["usage"]["jobs"], 1)
                self.assertEqual(first.json()["data"]["quota"]["remaining"]["jobs"], 0)

                second = client.post(
                    "/v1/jobs",
                    headers=headers,
                    json={"type": "preprocess.background", "inputs": {"image": "asset_missing"}},
                )
                self.assertEqual(second.status_code, 429)
                self.assertEqual(second.json()["error"]["code"], "quota_exceeded")

                quota_response = client.get("/v1/system/quota", headers=headers)
                self.assertEqual(quota_response.json()["data"]["usage"]["jobs"], 1)
        finally:
            os.environ.pop("SEETHROUGH_QUOTA_ENABLED", None)
            os.environ.pop("SEETHROUGH_QUOTA_DAILY_JOBS", None)

    def test_queue_limit(self) -> None:
        os.environ["SEETHROUGH_MAX_PENDING_JOBS"] = "1"
        try:
            job = storage.create_job("preprocess.background", inputs={"image": "asset_missing"}, options={})

            async def run_check() -> None:
                api_worker = ApiWorker()
                await api_worker.queue.put("already_queued")
                with self.assertRaises(QueueFullError):
                    await api_worker.enqueue(job["job_id"])

            asyncio.run(run_check())
        finally:
            os.environ.pop("SEETHROUGH_MAX_PENDING_JOBS", None)

    def test_webhook_delivery(self) -> None:
        received: dict[str, object] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received["payload"] = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, _format: str, *args: object) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        try:
            job = storage.create_job("preprocess.background", inputs={}, options={})
            job.update(
                {
                    "status": "succeeded",
                    "finished_at": storage.now_iso(),
                    "webhook_url": f"http://127.0.0.1:{server.server_port}/hook",
                }
            )
            storage.write_job(job)
            deliver_webhook(job["job_id"])
            thread.join(timeout=5)
        finally:
            server.server_close()

        self.assertEqual(received["payload"]["event"], "job.succeeded")
        updated = storage.get_job(job["job_id"])
        self.assertTrue(updated["webhook_delivery"]["ok"])

    def test_job_list_pagination_and_cleanup(self) -> None:
        old = (datetime.now(timezone.utc).astimezone() - timedelta(days=30)).isoformat(timespec="seconds")
        job = storage.create_job("preprocess.background", inputs={}, options={})
        job.update({"status": "succeeded", "finished_at": old})
        storage.write_job(job)
        storage.create_job("edit.inpaint", inputs={}, options={})

        orphan = storage.create_asset_from_bytes(_png_bytes(), filename="orphan.png")
        orphan["created_at"] = old
        storage.write_json(storage.API_ASSETS_DIR / orphan["asset_id"] / "asset.json", orphan)

        with TestClient(main.app) as client:
            list_response = client.get("/v1/jobs", params={"status": "succeeded", "limit": 1})
            self.assertEqual(list_response.status_code, 200)
            page = list_response.json()["data"]
            self.assertEqual(page["total"], 1)
            self.assertEqual(len(page["items"]), 1)

            dry_run = client.post("/v1/system/cleanup", json={"retention_days": 14, "dry_run": True})
            self.assertEqual(dry_run.status_code, 200)
            candidates = dry_run.json()["data"]["candidates"]
            self.assertTrue(any(candidate["kind"] == "job" for candidate in candidates))
            self.assertTrue(any(candidate["kind"] == "asset" for candidate in candidates))

            cleanup = client.post("/v1/system/cleanup", json={"retention_days": 14, "dry_run": False})
            self.assertEqual(cleanup.status_code, 200)
            self.assertGreaterEqual(cleanup.json()["data"]["deleted_count"], 2)

    def test_batch_create_list_and_status(self) -> None:
        asset_a = storage.create_asset_from_bytes(_png_bytes(size=(4, 4)), filename="a.png")
        asset_b = storage.create_asset_from_bytes(_png_bytes(size=(4, 4), color=(0, 0, 255, 255)), filename="b.png")

        with TestClient(main.app) as client:
            create_response = client.post(
                "/v1/batches",
                json={
                    "type": "preprocess.background",
                    "items": [{"asset_id": asset_a["asset_id"]}, {"asset_id": asset_b["asset_id"]}],
                    "options": {"mode": "none"},
                    "metadata": {"label": "unit"},
                },
            )
            self.assertEqual(create_response.status_code, 200)
            batch = create_response.json()["data"]
            self.assertEqual(batch["summary"]["total"], 2)
            self.assertEqual(len(batch["items"]), 2)
            self.assertTrue(all(item.get("job_id") for item in batch["items"]))

            for item in batch["items"]:
                job = _wait_for_terminal_job(client, item["job_id"])
                self.assertEqual(job["status"], "succeeded")

            get_response = client.get(f"/v1/batches/{batch['batch_id']}")
            self.assertEqual(get_response.status_code, 200)
            refreshed = get_response.json()["data"]
            self.assertEqual(refreshed["summary"]["succeeded"], 2)
            self.assertEqual(refreshed["status"], "succeeded")

            list_response = client.get("/v1/batches", params={"type": "preprocess.background"})
            self.assertEqual(list_response.status_code, 200)
            self.assertEqual(list_response.json()["data"]["total"], 1)

            artifacts_response = client.get(f"/v1/batches/{batch['batch_id']}/artifacts")
            self.assertEqual(artifacts_response.status_code, 200)
            self.assertGreaterEqual(artifacts_response.json()["data"]["count"], 4)

            export_response = client.post(
                f"/v1/batches/{batch['batch_id']}/export",
                json={"format": "package_zip", "filename": "batch.zip"},
            )
            self.assertEqual(export_response.status_code, 200)
            export = export_response.json()["data"]
            self.assertEqual(export["kind"], "batch_package_zip")
            zip_path = storage.export_data_path(export["export_id"])
            with zipfile.ZipFile(zip_path) as archive:
                names = archive.namelist()
                self.assertIn("manifest.json", names)
                self.assertTrue(any(name.endswith("background_report.json") for name in names))

    def test_batch_terminal_webhook_delivery(self) -> None:
        received: dict[str, object] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received["payload"] = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.end_headers()

            def log_message(self, _format: str, *args: object) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        try:
            batch = storage.create_batch(batch_type="preprocess.background", options={}, metadata={"label": "batch-hook"})
            batch["webhook_url"] = f"http://127.0.0.1:{server.server_port}/batch"
            jobs = []
            for index, status in enumerate(("succeeded", "failed")):
                job = storage.create_job("preprocess.background", inputs={}, options={})
                job.update(
                    {
                        "status": status,
                        "stage": "completed" if status == "succeeded" else "failed",
                        "progress": 1.0,
                        "finished_at": storage.now_iso(),
                        "batch": {"batch_id": batch["batch_id"], "item_id": f"item-{index}", "index": index},
                    }
                )
                storage.write_job(job)
                jobs.append(job)
            batch["items"] = [
                {"item_id": f"item-{index}", "index": index, "job_id": job["job_id"], "status": "queued"}
                for index, job in enumerate(jobs)
            ]
            storage.write_batch(batch)

            refreshed = refresh_batch_after_job(jobs[-1]["job_id"])
            thread.join(timeout=5)
        finally:
            server.server_close()

        self.assertIsNotNone(refreshed)
        self.assertEqual(refreshed["status"], "partial")
        self.assertEqual(received["payload"]["event"], "batch.partial")
        self.assertEqual(received["payload"]["batch_id"], batch["batch_id"])
        updated = storage.get_batch(batch["batch_id"])
        self.assertTrue(updated["webhook_delivery"]["ok"])
        self.assertEqual(updated["webhook_delivery"]["event"], "batch.partial")

    def test_part_mask_and_export_endpoints(self) -> None:
        job = storage.create_job("decompose.full", inputs={}, options={})
        work_dir = storage.job_dir(job["job_id"]) / "synthetic"
        work_dir.mkdir(parents=True)
        psd_path = work_dir / "sample.psd"
        depth_path = work_dir / "sample_depth.psd"
        _write_sample_psd(psd_path, depth_path)

        payload = collect_part_assets(
            job["job_id"],
            psd_path=psd_path,
            depth_psd_path=depth_path,
            metadata={
                "frame_size": [4, 4],
                "parts": {
                    "hand-r": {
                        "tag": "hand-r",
                        "xyxy": [1, 1, 3, 3],
                        "depth_median": 0.5,
                    }
                },
            },
        )
        parts_path = storage.job_dir(job["job_id"]) / "parts.json"
        storage.write_json(parts_path, payload)
        storage.add_artifact(job["job_id"], kind="parts", path=parts_path, asset_type="metadata")

        with TestClient(main.app) as client:
            parts_response = client.get(f"/v1/jobs/{job['job_id']}/parts")
            self.assertEqual(parts_response.status_code, 200)
            parts = parts_response.json()["data"]["parts"]
            self.assertEqual(parts[0]["part_id"], "hand-r")

            patch_response = client.patch(
                f"/v1/jobs/{job['job_id']}/parts/hand-r",
                json={
                    "name": "Right hand",
                    "tag": "hand",
                    "visible": True,
                    "locked": True,
                    "metadata": {"user_label": "primary"},
                },
            )
            self.assertEqual(patch_response.status_code, 200)
            patched = patch_response.json()["data"]["part"]
            self.assertEqual(patched["name"], "Right hand")
            self.assertEqual(patched["tag"], "hand")
            self.assertTrue(patched["locked"])
            self.assertEqual(patched["metadata"]["user_label"], "primary")

            part_response = client.get(f"/v1/jobs/{job['job_id']}/parts/hand-r")
            self.assertEqual(part_response.status_code, 200)
            self.assertEqual(part_response.json()["data"]["name"], "Right hand")

            index_response = client.get("/v1/parts", params={"tag": "hand", "visible": True})
            self.assertEqual(index_response.status_code, 200)
            index_payload = index_response.json()["data"]
            self.assertEqual(index_payload["total"], 1)
            self.assertEqual(index_payload["items"][0]["job_id"], job["job_id"])
            self.assertEqual(index_payload["items"][0]["name"], "Right hand")
            self.assertTrue(index_payload["items"][0]["part_url"].endswith("/parts/hand-r"))

            cutout_response = client.get(f"/v1/jobs/{job['job_id']}/parts/hand-r/cutout")
            self.assertEqual(cutout_response.status_code, 200)
            self.assertEqual(cutout_response.headers["content-type"], "image/png")

            masks_response = client.get(f"/v1/jobs/{job['job_id']}/masks")
            self.assertEqual(masks_response.status_code, 200)
            self.assertEqual(masks_response.json()["data"]["masks"][0]["part_id"], "hand-r")

            mask_index_response = client.get("/v1/masks", params={"tag": "hand", "has_depth": True})
            self.assertEqual(mask_index_response.status_code, 200)
            mask_index = mask_index_response.json()["data"]
            self.assertEqual(mask_index["total"], 1)
            self.assertEqual(mask_index["items"][0]["job_id"], job["job_id"])
            self.assertEqual(mask_index["items"][0]["part_id"], "hand-r")
            self.assertIsNotNone(mask_index["items"][0]["depth_artifact"])

            export_response = client.post(
                f"/v1/jobs/{job['job_id']}/export",
                json={"format": "layer_pngs_zip"},
            )
            self.assertEqual(export_response.status_code, 200)
            export = export_response.json()["data"]
            self.assertTrue(export["download_url"].endswith("/download"))

            rebuild_response = client.post(
                f"/v1/jobs/{job['job_id']}/layers/rebuild-psd",
                json={"layers": ["hand-r"], "filename": "rebuilt.psd"},
            )
            self.assertEqual(rebuild_response.status_code, 200)
            self.assertIn("rebuilt_psd", [artifact["kind"] for artifact in storage.list_artifacts(job["job_id"])])

            order_response = client.patch(
                f"/v1/jobs/{job['job_id']}/layers/order",
                json={"layers": ["hand-r"], "rebuild_psd": False},
            )
            self.assertEqual(order_response.status_code, 200)
            self.assertEqual(order_response.json()["data"]["order"], ["hand-r"])

            assemble_response = client.post(
                "/v1/workflows/assemble",
                json={"job_id": job["job_id"], "layers": ["hand-r"], "filename": "assembled.psd"},
            )
            self.assertEqual(assemble_response.status_code, 200)
            assemble_job_id = assemble_response.json()["data"]["job_id"]
            assemble_job = _wait_for_terminal_job(client, assemble_job_id)
            self.assertEqual(assemble_job["status"], "succeeded")
            self.assertEqual(assemble_job["result"]["source_job_id"], job["job_id"])
            self.assertIn("rebuilt_psd", [artifact["kind"] for artifact in storage.list_artifacts(assemble_job_id)])

            layer_order_response = client.post(
                "/v1/workflows/layer-order",
                json={"job_id": job["job_id"], "layers": ["hand-r"]},
            )
            self.assertEqual(layer_order_response.status_code, 200)
            layer_order_job_id = layer_order_response.json()["data"]["job_id"]
            layer_order_job = _wait_for_terminal_job(client, layer_order_job_id)
            self.assertEqual(layer_order_job["status"], "succeeded")
            self.assertEqual(layer_order_job["result"]["order"], ["hand-r"])

            variant_asset = storage.create_asset_from_bytes(
                _png_bytes(size=(4, 4), color=(0, 0, 255, 128)),
                filename="variant.png",
                asset_type="part_cutout",
            )
            create_variant_response = client.post(
                f"/v1/jobs/{job['job_id']}/parts/hand-r/variants",
                json={"cutout_asset_id": variant_asset["asset_id"], "label": "blue"},
            )
            self.assertEqual(create_variant_response.status_code, 200)
            variant = create_variant_response.json()["data"]
            self.assertEqual(variant["status"], "candidate")

            list_variants_response = client.get(f"/v1/jobs/{job['job_id']}/parts/hand-r/variants")
            self.assertEqual(list_variants_response.status_code, 200)
            self.assertEqual(len(list_variants_response.json()["data"]["variants"]), 1)

            accept_response = client.post(
                f"/v1/jobs/{job['job_id']}/parts/hand-r/variants/{variant['variant_id']}/accept",
                json={"rebuild_psd": True, "filename": "accepted.psd"},
            )
            self.assertEqual(accept_response.status_code, 200)
            self.assertEqual(accept_response.json()["data"]["variant"]["status"], "accepted")
            self.assertIn("rebuilt_psd", [artifact["kind"] for artifact in storage.list_artifacts(job["job_id"])])

            delete_response = client.delete(f"/v1/jobs/{job['job_id']}/parts/hand-r/variants/{variant['variant_id']}")
            self.assertEqual(delete_response.status_code, 200)
            self.assertTrue(delete_response.json()["data"]["deleted"])

    def test_part_visibility_patch_controls_default_rebuild(self) -> None:
        job = _create_occluded_part_job()

        with TestClient(main.app) as client:
            patch_response = client.patch(
                f"/v1/jobs/{job['job_id']}/parts/sleeve",
                json={"visible": False, "metadata": {"reason": "temporarily hidden"}},
            )
            self.assertEqual(patch_response.status_code, 200)
            self.assertFalse(patch_response.json()["data"]["part"]["visible"])

            layers_response = client.get(f"/v1/jobs/{job['job_id']}/layers")
            self.assertEqual(layers_response.status_code, 200)
            by_id = {layer["layer_id"]: layer for layer in layers_response.json()["data"]["layers"]}
            self.assertFalse(by_id["sleeve"]["visible"])

            hidden_parts_response = client.get("/v1/parts", params={"visible": False, "q": "sleeve"})
            self.assertEqual(hidden_parts_response.status_code, 200)
            hidden_parts = hidden_parts_response.json()["data"]["items"]
            self.assertEqual(len(hidden_parts), 1)
            self.assertEqual(hidden_parts[0]["part_id"], "sleeve")

            hidden_masks_response = client.get("/v1/masks", params={"visible": False, "q": "sleeve", "has_depth": False})
            self.assertEqual(hidden_masks_response.status_code, 200)
            hidden_masks = hidden_masks_response.json()["data"]["items"]
            self.assertEqual(len(hidden_masks), 1)
            self.assertEqual(hidden_masks[0]["part_id"], "sleeve")

            rebuild_response = client.post(
                f"/v1/jobs/{job['job_id']}/layers/rebuild-psd",
                json={"filename": "visible_only.psd"},
            )
            self.assertEqual(rebuild_response.status_code, 200)
            self.assertEqual(rebuild_response.json()["data"]["order"], ["hand-r"])

    def test_analyze_artifact_collection_uses_full_canvas_parts(self) -> None:
        job = storage.create_job("analyze.parts", inputs={}, options={})
        run_dir = storage.job_dir(job["job_id"]) / "run"
        saved_dir = run_dir / "sample"
        optimized_dir = saved_dir / "optimized"
        optimized_dir.mkdir(parents=True)
        Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(saved_dir / "src_img.png")
        Image.new("RGBA", (2, 2), (255, 0, 0, 255)).save(optimized_dir / "hand-r.png")
        Image.new("L", (2, 2), 128).save(optimized_dir / "hand-r_depth.png")
        storage.write_json(
            optimized_dir / "info.json",
            {
                "frame_size": [4, 4],
                "parts": {
                    "hand-r": {
                        "tag": "hand-r",
                        "xyxy": [1, 1, 3, 3],
                        "depth_median": 0.5,
                    }
                },
                "instance_split": {"enabled": True},
                "part_salvage": {"enabled": False},
                "layer_order": None,
            },
        )

        result = collect_analyze_artifacts(job["job_id"], run_dir)
        self.assertIn("parts", result["artifacts"])
        self.assertNotIn("psd", result["artifacts"])

        with TestClient(main.app) as client:
            parts_response = client.get(f"/v1/jobs/{job['job_id']}/parts")
            self.assertEqual(parts_response.status_code, 200)
            part = parts_response.json()["data"]["parts"][0]
            self.assertEqual(part["part_id"], "hand-r")
            cutout_asset = storage.get_asset(storage.get_artifact(part["artifacts"]["cutout"])["asset_id"])
            self.assertEqual((cutout_asset["width"], cutout_asset["height"]), (4, 4))

            masks_response = client.get(f"/v1/jobs/{job['job_id']}/masks")
            self.assertEqual(masks_response.status_code, 200)
            self.assertEqual(masks_response.json()["data"]["masks"][0]["depth_artifact"], part["artifacts"]["depth"])

            rebuild_response = client.post(
                f"/v1/jobs/{job['job_id']}/layers/rebuild-psd",
                json={"layers": ["hand-r"], "filename": "from_analyze.psd"},
            )
            self.assertEqual(rebuild_response.status_code, 200)
            self.assertIn("rebuilt_psd", [artifact["kind"] for artifact in storage.list_artifacts(job["job_id"])])

    def test_part_regenerate_prepare_job(self) -> None:
        job = _create_occluded_part_job()

        with TestClient(main.app) as client:
            provider_response = client.get("/v1/system/ai-provider")
            self.assertEqual(provider_response.status_code, 200)
            self.assertFalse(provider_response.json()["data"]["available"])

            response = client.post(
                f"/v1/jobs/{job['job_id']}/parts/hand-r/regenerate",
                json={
                    "engine": "prepare",
                    "mode": "hidden_and_seam",
                    "seam_radius": 1,
                    "alpha_threshold": 0,
                    "use_visible_original_as_lock": True,
                },
            )
            self.assertEqual(response.status_code, 200)
            regen_job_id = response.json()["data"]["job_id"]
            regen_job = _wait_for_terminal_job(client, regen_job_id)
            self.assertEqual(regen_job["status"], "succeeded")
            self.assertEqual(regen_job["type"], "edit.part_regenerate")
            self.assertEqual(regen_job["result"]["engine"], "prepare")
            self.assertEqual(regen_job["result"]["report"]["counts"]["hidden_pixels"], 4)
            self.assertGreaterEqual(regen_job["result"]["report"]["counts"]["generation_pixels"], 4)
            artifact_kinds = {artifact["kind"] for artifact in storage.list_artifacts(regen_job_id)}
            self.assertIn("part_regenerate_hidden_mask", artifact_kinds)
            self.assertIn("part_regenerate_generation_mask", artifact_kinds)
            self.assertIn("part_regenerate_context_cutout", artifact_kinds)

            ai_response = client.post(
                f"/v1/jobs/{job['job_id']}/parts/hand-r/regenerate",
                json={"engine": "ai"},
            )
            self.assertEqual(ai_response.status_code, 503)
            self.assertEqual(ai_response.json()["error"]["code"], "ai_provider_unavailable")

    def test_command_ai_provider_inpaint_and_part_variant(self) -> None:
        script = Path(self.tmp.name) / "fake_ai_provider.py"
        script.write_text(
            "\n".join(
                [
                    "import argparse",
                    "from PIL import Image",
                    "parser = argparse.ArgumentParser()",
                    "parser.add_argument('--image')",
                    "parser.add_argument('--mask')",
                    "parser.add_argument('--output')",
                    "parser.add_argument('--prompt', default='')",
                    "args = parser.parse_args()",
                    "Image.open(args.image).convert('RGBA').save(args.output)",
                ]
            ),
            encoding="utf-8",
        )
        os.environ["SEETHROUGH_AI_PROVIDER"] = "command"
        os.environ["SEETHROUGH_AI_INPAINT_COMMAND"] = json.dumps(
            [
                sys.executable,
                str(script),
                "--image",
                "{image}",
                "--mask",
                "{mask}",
                "--output",
                "{output}",
                "--prompt",
                "{prompt}",
            ]
        )
        try:
            image = storage.create_asset_from_bytes(_png_bytes(size=(4, 4), color=(255, 0, 0, 255)), filename="image.png")
            mask = storage.create_asset_from_bytes(_mask_bytes([(1, 1, 3, 3)], size=(4, 4)), filename="mask.png", asset_type="mask")
            part_job = _create_occluded_part_job()
            with TestClient(main.app) as client:
                provider_response = client.get("/v1/system/ai-provider")
                self.assertTrue(provider_response.json()["data"]["available"])

                inpaint_response = client.post(
                    "/v1/edits/inpaint",
                    json={
                        "image": image["asset_id"],
                        "mask": mask["asset_id"],
                        "engine": "ai",
                        "prompt": "restore texture",
                        "async_job": True,
                    },
                )
                self.assertEqual(inpaint_response.status_code, 200)
                inpaint_job = _wait_for_terminal_job(client, inpaint_response.json()["data"]["job_id"])
                self.assertEqual(inpaint_job["status"], "succeeded")
                self.assertEqual(inpaint_job["result"]["engine"], "ai")
                self.assertEqual(inpaint_job["result"]["provider"]["provider"], "command")

                regen_response = client.post(
                    f"/v1/jobs/{part_job['job_id']}/parts/hand-r/regenerate",
                    json={"engine": "ai", "mode": "hidden_and_seam", "prompt": "continue hand"},
                )
                self.assertEqual(regen_response.status_code, 200)
                regen_job = _wait_for_terminal_job(client, regen_response.json()["data"]["job_id"])
                self.assertEqual(regen_job["status"], "succeeded")
                self.assertEqual(regen_job["result"]["engine"], "ai")
                self.assertIsNotNone(regen_job["result"]["variant_id"])
                variants = storage.list_variants(part_job["job_id"], part_id="hand-r")
                self.assertEqual(len(variants), 1)
                self.assertEqual(variants[0]["source"], "ai")
        finally:
            os.environ.pop("SEETHROUGH_AI_PROVIDER", None)
            os.environ.pop("SEETHROUGH_AI_INPAINT_COMMAND", None)

    def test_mask_apis(self) -> None:
        mask_a = storage.create_asset_from_bytes(_mask_bytes([(0, 0, 2, 2)]), filename="a.png", asset_type="mask")
        mask_b = storage.create_asset_from_bytes(_mask_bytes([(4, 4, 6, 6)]), filename="b.png", asset_type="mask")

        with TestClient(main.app) as client:
            compose_response = client.post(
                "/v1/masks/compose",
                json={
                    "masks": [mask_a["asset_id"], mask_b["asset_id"]],
                    "operation": "union",
                },
            )
            self.assertEqual(compose_response.status_code, 200)
            composed = compose_response.json()["data"]["asset"]

            refine_response = client.post(
                "/v1/masks/refine",
                json={"mask": composed["asset_id"], "dilate": 1, "binarize": True},
            )
            self.assertEqual(refine_response.status_code, 200)
            self.assertIn("asset_id", refine_response.json()["data"]["asset"])

            split_response = client.post(
                "/v1/masks/split",
                json={"mask": composed["asset_id"], "min_area": 1},
            )
            self.assertEqual(split_response.status_code, 200)
            self.assertEqual(split_response.json()["data"]["count"], 2)

            export_response = client.post(
                "/v1/masks/export",
                json={"masks": [mask_a["asset_id"], mask_b["asset_id"]]},
            )
            self.assertEqual(export_response.status_code, 200)
            self.assertEqual(export_response.json()["data"]["kind"], "masks_zip")

    def test_sync_inpaint_presets_and_workflow(self) -> None:
        image = storage.create_asset_from_bytes(_png_bytes(size=(4, 4), color=(255, 0, 0, 255)), filename="image.png")
        mask = storage.create_asset_from_bytes(_mask_bytes([(1, 1, 3, 3)], size=(4, 4)), filename="mask.png", asset_type="mask")

        with TestClient(main.app) as client:
            inpaint_response = client.post(
                "/v1/edits/inpaint",
                json={
                    "image": image["asset_id"],
                    "mask": mask["asset_id"],
                    "async_job": False,
                },
            )
            self.assertEqual(inpaint_response.status_code, 200)
            self.assertEqual(inpaint_response.json()["data"]["engine"], "opencv")

            workflow_response = client.post(
                "/v1/workflows/inpaint",
                json={
                    "image": image["asset_id"],
                    "mask": mask["asset_id"],
                    "async_job": False,
                },
            )
            self.assertEqual(workflow_response.status_code, 200)
            self.assertIn("asset_id", workflow_response.json()["data"]["asset"])

            presets_response = client.get("/v1/presets")
            self.assertEqual(presets_response.status_code, 200)
            preset_ids = {preset["preset_id"] for preset in presets_response.json()["data"]["presets"]}
            self.assertIn("balanced", preset_ids)

            create_preset_response = client.post(
                "/v1/presets",
                json={"name": "Unit Test", "options": {"steps": 1}},
            )
            self.assertEqual(create_preset_response.status_code, 200)
            preset_id = create_preset_response.json()["data"]["preset_id"]
            self.assertEqual(client.get(f"/v1/presets/{preset_id}").status_code, 200)

    def test_quick_package_creates_export_after_successful_job(self) -> None:
        async def fake_create_decompose(asset_id: str, options: dict, *, http_request=None) -> dict:
            job = storage.create_job("decompose.full", inputs={"image": asset_id}, options=options)
            metadata_path = storage.job_dir(job["job_id"]) / "metadata.json"
            storage.write_json(metadata_path, {"job_id": job["job_id"], "ok": True})
            storage.add_artifact(
                job["job_id"],
                kind="metadata",
                path=metadata_path,
                asset_type="metadata",
                filename="metadata.json",
            )
            job = storage.get_job(job["job_id"])
            job.update(
                {
                    "status": "succeeded",
                    "stage": "completed",
                    "progress": 1.0,
                    "finished_at": storage.now_iso(),
                }
            )
            storage.write_job(job)
            return job

        with patch.object(main, "_create_and_enqueue_decompose", side_effect=fake_create_decompose):
            with TestClient(main.app) as client:
                response = client.post(
                    "/v1/quick/package",
                    files={"file": ("input.png", _png_bytes(), "image/png")},
                    data={
                        "wait_timeout_s": "1",
                        "format": "package_zip",
                        "filename": "quick.zip",
                    },
                )
        self.assertEqual(response.status_code, 200)
        payload = response.json()["data"]
        self.assertEqual(payload["status"], "succeeded")
        self.assertEqual(payload["export"]["kind"], "package_zip")
        self.assertEqual(payload["export"]["filename"], "quick.zip")
        with zipfile.ZipFile(storage.export_data_path(payload["export"]["export_id"])) as archive:
            self.assertIn("metadata/metadata.json", archive.namelist())


def _png_bytes(size: tuple[int, int] = (2, 2), color: tuple[int, int, int, int] = (0, 255, 0, 255)) -> bytes:
    import io

    image = Image.new("RGBA", size, color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _wait_for_terminal_job(client: TestClient, job_id: str, *, timeout_s: float = 5.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        response = client.get(f"/v1/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()["data"]
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job did not finish before timeout: {job_id}")


def _create_occluded_part_job() -> dict:
    source = storage.create_asset_from_bytes(
        _png_bytes(size=(4, 4), color=(180, 180, 180, 255)),
        filename="source.png",
        asset_type="image",
    )
    job = storage.create_job("decompose.full", inputs={"image": source["asset_id"]}, options={})
    hand = _add_synthetic_part(job["job_id"], "hand-r", 0, (0, 0, 4, 4), (255, 0, 0, 255))
    sleeve = _add_synthetic_part(job["job_id"], "sleeve", 1, (0, 0, 2, 2), (0, 0, 255, 255))
    parts_payload = {
        "job_id": job["job_id"],
        "frame_size": [4, 4],
        "parts": [hand, sleeve],
        "parts_by_id": {"hand-r": hand, "sleeve": sleeve},
        "layer_order": ["hand-r", "sleeve"],
    }
    parts_path = storage.job_dir(job["job_id"]) / "parts.json"
    storage.write_json(parts_path, parts_payload)
    storage.add_artifact(job["job_id"], kind="parts", path=parts_path, asset_type="metadata")
    return job


def _mask_bytes(rects: list[tuple[int, int, int, int]], size: tuple[int, int] = (6, 6)) -> bytes:
    import io

    image = Image.new("L", size, 0)
    for x1, y1, x2, y2 in rects:
        for y in range(y1, y2):
            for x in range(x1, x2):
                image.putpixel((x, y), 255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _add_synthetic_part(
    job_id: str,
    part_id: str,
    index: int,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int, int],
) -> dict:
    part_dir = storage.job_dir(job_id) / "synthetic_parts" / part_id
    part_dir.mkdir(parents=True, exist_ok=True)
    cutout_path = part_dir / f"{part_id}_cutout.png"
    alpha_path = part_dir / f"{part_id}_alpha.png"
    mask_path = part_dir / f"{part_id}_mask.png"

    cutout = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    cutout.paste(Image.new("RGBA", (rect[2] - rect[0], rect[3] - rect[1]), color), (rect[0], rect[1]))
    cutout.save(cutout_path)

    alpha = Image.new("L", (4, 4), 0)
    alpha.paste(255, rect)
    alpha.save(alpha_path)
    alpha.save(mask_path)

    common = {"part_id": part_id, "name": part_id, "index": index}
    artifacts = {
        "cutout": storage.add_artifact(
            job_id,
            kind="part_cutout",
            path=cutout_path,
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
    return {
        "part_id": part_id,
        "name": part_id,
        "tag": part_id,
        "index": index,
        "bounds": list(rect),
        "xyxy": list(rect),
        "depth_median": None,
        "metadata": {},
        "artifacts": {role: artifact["artifact_id"] for role, artifact in artifacts.items()},
        "downloads": {},
    }


def _write_sample_psd(psd_path: Path, depth_path: Path) -> None:
    psd = PSDImage.new(mode="RGBA", size=(4, 4), depth=8)
    layer = Image.new("RGBA", (2, 2), (255, 0, 0, 255))
    psd.create_pixel_layer(layer, name="hand-r", top=1, left=1, opacity=255)
    psd.save(psd_path)

    depth = PSDImage.new(mode="L", size=(4, 4), depth=8)
    depth_layer = Image.new("L", (2, 2), 128)
    depth.create_pixel_layer(depth_layer, name="hand-r", top=1, left=1, opacity=255)
    depth.save(depth_path)


if __name__ == "__main__":
    unittest.main()
