# SeeThrough Remote-Agent Workflows

These workflows assume:

- `BASE_URL` is the server URL without a trailing slash.
- `API_KEY` is optional.
- The client machine uploads files with multipart form data. The server cannot read arbitrary local paths on another machine.
- Join relative download URLs with `BASE_URL`.

## Reusable Python Client

```python
import time
from pathlib import Path
import requests

BASE_URL = "http://192.168.0.183:7860"
API_KEY = None

HEADERS = {}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"

def url(path):
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return BASE_URL.rstrip("/") + "/" + path.lstrip("/")

def request_json(method, path, **kwargs):
    response = requests.request(method, url(path), headers=HEADERS, timeout=kwargs.pop("timeout", 60), **kwargs)
    payload = response.json()
    if response.status_code >= 400:
        error = payload.get("error", {})
        raise RuntimeError(f"{response.status_code} {error.get('code')}: {error.get('message')} request_id={payload.get('request_id')}")
    return payload["data"]

def download(path, output):
    response = requests.get(url(path), headers=HEADERS, timeout=300)
    response.raise_for_status()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(response.content)
    return output

def wait_job(job_id, timeout_s=900, interval_s=2):
    deadline = time.time() + timeout_s
    while True:
        job = request_json("GET", f"/v1/jobs/{job_id}", timeout=30)
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        if time.time() >= deadline:
            raise TimeoutError(f"Job timed out: {job_id}")
        time.sleep(interval_s)

def wait_batch(batch_id, timeout_s=3600, interval_s=5):
    deadline = time.time() + timeout_s
    while True:
        batch = request_json("GET", f"/v1/batches/{batch_id}", timeout=30)
        if batch["status"] in {"succeeded", "failed", "cancelled", "partial"}:
            return batch
        if time.time() >= deadline:
            raise TimeoutError(f"Batch timed out: {batch_id}")
        time.sleep(interval_s)
```

## 1. Smoke Test

```python
health = request_json("GET", "/v1/health")
assert health["status"] == "ok"

capabilities = request_json("GET", "/v1/system/capabilities")
print(capabilities["queue"])
print(capabilities["ai_provider"])
```

Use this before every long workflow. If `auth.enabled` is true in capabilities and you do not have a key, ask the user for the API key.

## 2. One Image To PSD

Use this when the user specifically wants a `.psd`.

```python
image_path = r"D:\images\input.png"

with open(image_path, "rb") as f:
    started = request_json(
        "POST",
        "/v1/quick/psd",
        files={"file": ("input.png", f, "image/png")},
        data={
            "profile": "balanced",
            "remove_background": "auto",
            "resolution": 1024,
            "resolution_depth": 720,
            "steps": 30,
            "seed": 42,
        },
        timeout=60,
    )

job = wait_job(started["job_id"])
if job["status"] != "succeeded":
    raise RuntimeError(job.get("error"))

download(f"/v1/jobs/{job['job_id']}/psd", "result.psd")
download(f"/v1/jobs/{job['job_id']}/preview", "preview.png")
```

PowerShell equivalent:

```powershell
curl.exe -X POST "$env:BASE_URL/v1/quick/psd" `
  -F "file=@D:\images\input.png" `
  -F "profile=balanced" `
  -F "remove_background=auto" `
  -F "resolution=1024" `
  -F "resolution_depth=720" `
  -F "steps=30" `
  -F "seed=42"
```

Poll with `GET /v1/jobs/{job_id}`, then download:

```powershell
curl.exe -L -o result.psd "$env:BASE_URL/v1/jobs/<job_id>/psd"
```

## 3. One Image To Package Zip

Use this when the user wants everything useful in one downloadable file. This is the safest shortcut for remote agents.

```python
with open(r"D:\images\input.png", "rb") as f:
    result = request_json(
        "POST",
        "/v1/quick/package",
        files={"file": ("input.png", f, "image/png")},
        data={
            "profile": "balanced",
            "remove_background": "auto",
            "resolution": 1024,
            "resolution_depth": 720,
            "steps": 30,
            "seed": 42,
            "wait_timeout_s": 900,
            "format": "package_zip",
            "filename": "result.zip",
        },
        timeout=930,
    )

if result["status"] != "succeeded":
    raise RuntimeError(result["job"].get("error"))

download(result["download_url"], "result.zip")
```

Useful package formats:

- `package_zip`: all artifacts
- `masks_zip`: masks and alpha masks
- `layer_pngs_zip`: full-canvas layer cutouts
- `diagnostics_zip`: JSON metadata, diagnostics, logs

## 4. Analyze Parts And Masks Without PSD

Use this when the caller wants semantic structure, masks, depth, or part metadata.

```python
with open(r"D:\images\input.png", "rb") as f:
    started = request_json(
        "POST",
        "/v1/quick/analyze",
        files={"file": ("input.png", f, "image/png")},
        data={"profile": "balanced", "remove_background": "auto", "resolution": 1024},
        timeout=60,
    )

job = wait_job(started["job_id"])
if job["status"] != "succeeded":
    raise RuntimeError(job.get("error"))

parts = request_json("GET", f"/v1/jobs/{job['job_id']}/parts")
masks = request_json("GET", f"/v1/jobs/{job['job_id']}/masks")
```

Find likely hand parts across all successful jobs:

```python
hands = request_json("GET", "/v1/parts", params={"q": "hand", "status": "succeeded", "limit": 50})
```

Download one part cutout and mask:

```python
part_id = hands["items"][0]["part_id"]
job_id = hands["items"][0]["job_id"]
download(f"/v1/jobs/{job_id}/parts/{part_id}/cutout", f"{part_id}_cutout.png")
download(f"/v1/jobs/{job_id}/parts/{part_id}/mask", f"{part_id}_mask.png")
```

## 5. Patch Parts And Rebuild PSD

Use this to rename, tag, hide, lock, or attach metadata to a semantic layer.

```python
updated = request_json(
    "PATCH",
    f"/v1/jobs/{job_id}/parts/{part_id}",
    json={
        "name": "right hand",
        "tag": "hand-r",
        "visible": True,
        "locked": False,
        "metadata": {"reviewed_by": "agent"},
        "replace_metadata": False,
    },
)
```

Rebuild a PSD with a chosen bottom-to-top order:

```python
rebuilt = request_json(
    "PATCH",
    f"/v1/jobs/{job_id}/layers/order",
    json={
        "layers": ["body", "arm-l", "hand-l", "arm-r", "hand-r", "hair-front"],
        "append_missing": True,
        "rebuild_psd": True,
    },
)

psd_artifact = rebuilt["artifacts"].get("psd")
if psd_artifact:
    download(psd_artifact["download_url"], "reordered.psd")
```

If you do not know all layer IDs, call:

```python
layers = request_json("GET", f"/v1/jobs/{job_id}/layers")
print([layer["layer_id"] for layer in layers["layers"]])
```

## 6. Batch Decompose Many Images

Upload files first:

```python
asset_ids = []
for path in [r"D:\images\a.png", r"D:\images\b.png"]:
    with open(path, "rb") as f:
        asset = request_json("POST", "/v1/assets", files={"file": (Path(path).name, f, "image/png")}, timeout=60)
    asset_ids.append(asset["asset_id"])
```

Create the batch:

```python
batch = request_json(
    "POST",
    "/v1/batches",
    json={
        "type": "decompose.full",
        "items": [
            {"item_id": f"img-{i+1:03d}", "asset_id": asset_id, "options": {}, "metadata": {}}
            for i, asset_id in enumerate(asset_ids)
        ],
        "options": {"resolution": 1024, "resolution_depth": 720, "steps": 30, "remove_background": "auto"},
        "metadata": {"source": "remote-agent"},
        "continue_on_error": True,
    },
)
```

Poll and export:

```python
batch = wait_batch(batch["batch_id"])
export = request_json(
    "POST",
    f"/v1/batches/{batch['batch_id']}/export",
    json={"format": "package_zip", "succeeded_only": True, "filename": "batch.zip"},
    timeout=60,
)
download(export["download_url"], "batch.zip")
```

Use `format="psd_zip"` for only PSD files, or `format="masks_zip"` for masks.

## 7. Upload From URL

Use this only when the server can access the URL.

```python
asset = request_json(
    "POST",
    "/v1/assets:from-url",
    json={"url": "https://example.com/input.png", "filename": "input.png"},
    timeout=120,
)

job = request_json(
    "POST",
    "/v1/workflows/decompose",
    json={"image": asset["asset_id"], "options": {"resolution": 1024, "steps": 30}},
)
```

## 8. Remove Background

```python
with open(r"D:\images\green.png", "rb") as f:
    started = request_json(
        "POST",
        "/v1/quick/remove-background",
        files={"file": ("green.png", f, "image/png")},
        data={"mode": "auto", "t0": 24.0, "t1": 95.0, "feather": 0.8, "despill": 0.75},
    )

job = wait_job(started["job_id"])
if job["status"] == "succeeded":
    image_artifact = job["result"]["image"]
    download(image_artifact["download_url"], "background_removed.png")
```

## 9. OpenCV Inpaint

Upload image and mask, then run synchronous OpenCV inpaint:

```python
with open(r"D:\images\image.png", "rb") as f:
    image = request_json("POST", "/v1/assets", files={"file": ("image.png", f, "image/png")})

with open(r"D:\images\mask.png", "rb") as f:
    mask = request_json("POST", "/v1/assets", files={"file": ("mask.png", f, "image/png")})

result = request_json(
    "POST",
    "/v1/edits/inpaint",
    json={
        "image": image["asset_id"],
        "mask": mask["asset_id"],
        "engine": "opencv",
        "algorithm": "telea",
        "radius": 3.0,
        "threshold": 0,
        "async_job": False,
    },
)

download(result["asset"]["download_url"], "inpaint.png")
```

For queued inpaint, set `async_job` to true, poll the returned job, then inspect its artifacts.

## 10. AI Inpaint Or AI Part Regeneration

First check provider status:

```python
provider = request_json("GET", "/v1/system/ai-provider")
if not provider["available"]:
    raise RuntimeError("AI provider is not configured on the SeeThrough server.")
```

Then use `engine="ai"` in `/v1/edits/inpaint` or part regenerate. If unavailable, use:

- `engine="opencv"` for ordinary inpaint
- `engine="prepare"` for part regenerate masks/context only

Prepare hidden-region assets for one part:

```python
started = request_json(
    "POST",
    f"/v1/jobs/{job_id}/parts/{part_id}/regenerate",
    json={
        "mode": "hidden_and_seam",
        "engine": "prepare",
        "prompt": "complete hidden pixels in the same style",
        "seed": 42,
        "strength": 0.65,
        "seam_radius": 8,
        "alpha_threshold": 8,
        "use_visible_original_as_lock": True,
    },
)

regen_job = wait_job(started["job_id"])
artifacts = request_json("GET", f"/v1/jobs/{regen_job['job_id']}/artifacts")
```

## 11. Variants

Use variants when an external tool generated a replacement full-canvas cutout for a part.

1. Download the original part cutout to learn canvas size if needed.
2. Generate replacement cutout with the exact same dimensions.
3. Upload it as an asset.
4. Register it as a variant.
5. Accept it and download rebuilt PSD.

```python
with open(r"D:\images\replacement_cutout.png", "rb") as f:
    replacement = request_json("POST", "/v1/assets", files={"file": ("replacement_cutout.png", f, "image/png")})

variant = request_json(
    "POST",
    f"/v1/jobs/{job_id}/parts/{part_id}/variants",
    json={"cutout_asset_id": replacement["asset_id"], "label": "candidate", "source": "external-ai", "metadata": {}},
)

accepted = request_json(
    "POST",
    f"/v1/jobs/{job_id}/parts/{part_id}/variants/{variant['variant_id']}/accept",
    json={"rebuild_psd": True, "create_version": True, "filename": "variant_accepted.psd"},
)

download(accepted["artifacts"]["psd"]["download_url"], "variant_accepted.psd")
```

## 12. Mask Compose, Refine, Split, Export

Mask endpoints take asset IDs. If you only have part records, use the artifact's `asset_id`.

```python
masks = request_json("GET", "/v1/masks", params={"q": "hand", "status": "succeeded", "limit": 2})
mask_asset_ids = [item["mask_artifact"]["asset_id"] for item in masks["items"]]

composed = request_json(
    "POST",
    "/v1/masks/compose",
    json={"masks": mask_asset_ids, "operation": "union", "threshold": 0, "filename": "hands.png"},
)

refined = request_json(
    "POST",
    "/v1/masks/refine",
    json={
        "mask": composed["asset"]["asset_id"],
        "threshold": 8,
        "dilate": 2,
        "erode": 0,
        "blur_radius": 1.0,
        "binarize": False,
        "remove_small_components": 16,
        "filename": "hands_refined.png",
    },
)

export = request_json(
    "POST",
    "/v1/masks/export",
    json={"masks": [refined["asset"]["asset_id"]], "filename": "masks.zip"},
)

download(export["download_url"], "masks.zip")
```

## 13. Troubleshooting

- `401 invalid_api_key`: ask for the API key and send `Authorization: Bearer <key>`.
- `404`: check whether you passed an asset ID where an artifact ID or part ID was expected.
- `409 queue_full`: wait and retry, or ask the server owner to raise `SEETHROUGH_MAX_PENDING_JOBS`.
- `503 ai_provider_unavailable`: use `opencv` or `prepare`, or ask the server owner to configure the AI provider.
- Job `failed`: inspect `job["error"]`, `GET /v1/jobs/{job_id}/logs`, and `GET /v1/jobs/{job_id}/diagnostics`.
- Download URL starts with `/`: join it with `BASE_URL`.
- PSD endpoint 404 after analyze-only job: analyze jobs do not necessarily produce PSD; use `decompose.full` or quick PSD/package.
- Client path not found by server: upload the file from the client. Do not send local paths inside JSON unless the server is on the same machine and the endpoint explicitly supports paths.
