---
name: seethrough-api
description: Use this skill when an agent needs to call the SeeThrough API server from the local machine or another machine to decompose images into layered PSDs, analyze semantic parts and masks, export artifacts, run batch jobs, remove backgrounds, inpaint masks, rebuild layers, or manage part variants.
---

# SeeThrough API Skill

Use this skill to operate a running SeeThrough API server over HTTP. The server turns images into editable PSD/layer packages and exposes separate analysis, mask, part, export, batch, and edit endpoints.

## First Move

1. Get the server base URL from the user, environment, or local convention.
   - Common local URL: `http://127.0.0.1:7860`
   - Common LAN URL for this workspace: `http://192.168.0.183:7860`
   - Normalize it without a trailing slash.
2. Check health before doing work:
   - `GET {base_url}/v1/health`
   - A healthy response is wrapped as `{"data":{"status":"ok"},"request_id":"..."}`
3. Check capabilities when a task depends on optional behavior:
   - `GET {base_url}/v1/system/capabilities`
   - `ai_provider.available` must be true before using `engine=ai`.
4. If auth is enabled, send either:
   - `Authorization: Bearer <api_key>`
   - `X-API-Key: <api_key>`

If health fails, ask the user for the correct server URL or ask them to start the server. Do not assume a client machine path is readable by the server; upload files or use `assets:from-url`.

## Core Rules

- Always unwrap JSON responses from the `data` field.
- Errors are wrapped as `{"error":{"code","message","details"},"request_id":"..."}`. Report the code, message, and request ID.
- Downloads are not JSON. Save the response body directly.
- Relative URLs returned by the API, such as `/v1/jobs/{job_id}/psd`, must be joined with `base_url`.
- Long work is queued through a single GPU worker. Poll job or batch status every 2 to 5 seconds.
- Terminal job statuses are `succeeded`, `failed`, and `cancelled`.
- For one-upload-one-output workflows, prefer quick endpoints.
- For composable automation, upload an asset first, then call workflow or job endpoints with asset IDs.
- Request bodies that ask for `image`, `mask`, or `cutout_asset_id` usually expect asset IDs, not filesystem paths or download URLs.
- Prefer `/v1` endpoints. Legacy endpoints exist only for compatibility.

## What To Use

- Need a PSD quickly: `POST /v1/quick/package` and download the returned `download_url`, or `POST /v1/quick/psd` then poll and download `/v1/jobs/{job_id}/psd`.
- Need semantic parts, masks, and depth without PSD: `POST /v1/quick/analyze`, then `GET /v1/jobs/{job_id}/parts` or `/masks`.
- Need only masks: `POST /v1/quick/masks`.
- Need many images: upload each image, `POST /v1/batches`, poll `/v1/batches/{batch_id}`, then `POST /v1/batches/{batch_id}/export`.
- Need a list of all parts or masks across jobs: `GET /v1/parts` or `GET /v1/masks`.
- Need to hide, rename, tag, or lock a layer part: `PATCH /v1/jobs/{job_id}/parts/{part_id}`.
- Need a new PSD with a different order: `PATCH /v1/jobs/{job_id}/layers/order` or `POST /v1/jobs/{job_id}/layers/rebuild-psd`.
- Need ordinary mask inpaint: `POST /v1/edits/inpaint` with `engine=opencv`.
- Need AI inpaint or part regeneration: first check `/v1/system/ai-provider`; if unavailable, explain that only `opencv` inpaint and `prepare` regenerate are available.

## References

Load only what you need:

- `references/api_reference.md`: endpoint inventory, payload fields, response shapes, and parameter notes.
- `references/workflows.md`: copyable remote-agent workflows for PSD export, analysis, batch export, inpaint, masks, variants, and polling.

## Minimal HTTP Pattern

```python
import time
from pathlib import Path
import requests

base_url = "http://192.168.0.183:7860"
headers = {}  # or {"Authorization": "Bearer <api_key>"}

def api(method, path, **kwargs):
    response = requests.request(method, base_url + path, headers=headers, timeout=kwargs.pop("timeout", 60), **kwargs)
    if response.headers.get("content-type", "").startswith("application/json"):
        payload = response.json()
        if response.status_code >= 400:
            error = payload.get("error", {})
            raise RuntimeError(f"{response.status_code} {error.get('code')}: {error.get('message')} request_id={payload.get('request_id')}")
        return payload["data"]
    response.raise_for_status()
    return response.content

def wait_job(job_id, timeout_s=900):
    deadline = time.time() + timeout_s
    while True:
        job = api("GET", f"/v1/jobs/{job_id}", timeout=30)
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        if time.time() > deadline:
            raise TimeoutError(job_id)
        time.sleep(2)

with open(r"D:\images\input.png", "rb") as f:
    result = api(
        "POST",
        "/v1/quick/psd",
        files={"file": ("input.png", f, "image/png")},
        data={"profile": "balanced", "resolution": 1024, "steps": 30},
        timeout=60,
    )

job = wait_job(result["job_id"])
if job["status"] != "succeeded":
    raise RuntimeError(job.get("error"))

Path("result.psd").write_bytes(api("GET", f"/v1/jobs/{job['job_id']}/psd", timeout=300))
```
