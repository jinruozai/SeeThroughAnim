# API Service

FastAPI service for SeeThrough local workflows.

The formal API lives under `/v1`. Legacy endpoints remain available for
compatibility.

JSON responses use a stable envelope:

```json
{"data": {}, "request_id": "req_xxx"}
```

Errors use:

```json
{"error": {"code": "invalid_request", "message": "...", "details": {}}, "request_id": "req_xxx"}
```

Clients may send `X-Request-ID`; the server echoes it in JSON bodies and the
`X-Request-ID` response header. File downloads include the header only.

## Start

Local only:

```powershell
app\bin\run_server.bat
```

LAN access:

```powershell
app\bin\run_server.bat --host 0.0.0.0 --port 7860
```

Other machines can then call `http://<server-lan-ip>:7860`.
On Windows, list candidate LAN addresses with:

```powershell
Get-NetIPAddress -AddressFamily IPv4
```

If Windows Firewall blocks the port, allow inbound TCP 7860 from an
administrator PowerShell:

```powershell
New-NetFirewallRule -DisplayName "SeeThrough API 7860" -Direction Inbound -Protocol TCP -LocalPort 7860 -Action Allow
```

Optional API key protection:

```powershell
$env:SEETHROUGH_API_KEY = "change-me"
app\bin\run_server.bat --host 0.0.0.0 --port 7860
```

Clients can then send either `Authorization: Bearer change-me` or
`X-API-Key: change-me`.

Useful service environment variables:

- `SEETHROUGH_MAX_PENDING_JOBS`, default `20`
- `SEETHROUGH_RETENTION_DAYS`, default `14`
- `SEETHROUGH_CLEANUP_ON_STARTUP`, default `false`
- `SEETHROUGH_MAX_REMOTE_ASSET_MB`, default `50`
- `SEETHROUGH_DEFAULT_LIST_LIMIT`, default `50`
- `SEETHROUGH_MAX_LIST_LIMIT`, default `200`
- `SEETHROUGH_QUOTA_ENABLED`, default `false`
- `SEETHROUGH_QUOTA_DAILY_JOBS`, default `100`
- `SEETHROUGH_AI_PROVIDER`, default `none`; set to `command` to enable AI hooks
- `SEETHROUGH_AI_INPAINT_COMMAND`, JSON command template for AI inpaint
- `SEETHROUGH_AI_TIMEOUT_S`, default `900`

`GET /v1/jobs`, `GET /v1/assets`, and `GET /v1/exports` support `limit` and
`offset`. Jobs additionally support `status` and `type` filters. Batches
support `status`, `type`, `limit`, and `offset`.

`POST /v1/jobs`, `/v1/workflows/decompose`, and `/v1/workflows/analyze` accept
`webhook_url`. The worker sends a JSON `POST` when the job reaches a terminal
state and stores the delivery result in `job.webhook_delivery`.

## Current v1 Endpoints

System:

- `GET /v1/health`
- `GET /v1/system/info`
- `GET /v1/system/queue`
- `GET /v1/system/config`
- `POST /v1/system/cleanup`
- `GET /v1/system/quota`
- `GET /v1/system/ai-provider`
- `GET /v1/system/gpu`
- `GET /v1/system/capabilities`

Assets:

- `POST /v1/assets`
- `GET /v1/assets`
- `POST /v1/assets:from-url`
- `GET /v1/assets/{asset_id}`
- `GET /v1/assets/{asset_id}/download`
- `DELETE /v1/assets/{asset_id}`
- `GET /v1/artifacts/{artifact_id}/download`

Jobs:

- `POST /v1/jobs`
- `GET /v1/jobs`
- `GET /v1/jobs/{job_id}`
- `POST /v1/jobs/{job_id}/cancel`
- `POST /v1/jobs/{job_id}/retry`
- `GET /v1/jobs/{job_id}/artifacts`
- `GET /v1/jobs/{job_id}/logs`
- `GET /v1/jobs/{job_id}/preview`
- `GET /v1/jobs/{job_id}/psd`
- `GET /v1/jobs/{job_id}/metadata`
- `GET /v1/jobs/{job_id}/diagnostics`
- `GET /v1/parts`
- `GET /v1/jobs/{job_id}/parts`
- `GET /v1/jobs/{job_id}/parts/{part_id}`
- `PATCH /v1/jobs/{job_id}/parts/{part_id}`
- `GET /v1/jobs/{job_id}/parts/{part_id}/cutout`
- `GET /v1/jobs/{job_id}/parts/{part_id}/mask`
- `GET /v1/jobs/{job_id}/parts/{part_id}/alpha`
- `GET /v1/jobs/{job_id}/parts/{part_id}/depth`
- `GET /v1/jobs/{job_id}/masks`
- `GET /v1/jobs/{job_id}/masks/{mask_id}`
- `GET /v1/jobs/{job_id}/layers`
- `PATCH /v1/jobs/{job_id}/layers/order`
- `POST /v1/jobs/{job_id}/layers/rebuild-psd`
- `POST /v1/jobs/{job_id}/parts/{part_id}/regenerate`
- `GET /v1/jobs/{job_id}/parts/{part_id}/variants`
- `POST /v1/jobs/{job_id}/parts/{part_id}/variants`
- `GET /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}`
- `POST /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept`
- `DELETE /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}`
- `POST /v1/jobs/{job_id}/export`
- `GET /v1/exports`
- `GET /v1/exports/{export_id}`
- `GET /v1/exports/{export_id}/download`

Batches:

- `POST /v1/batches`
- `GET /v1/batches`
- `GET /v1/batches/{batch_id}`
- `POST /v1/batches/{batch_id}/cancel`
- `GET /v1/batches/{batch_id}/artifacts`
- `POST /v1/batches/{batch_id}/export`

Masks:

- `POST /v1/masks/compose`
- `GET /v1/masks`
- `POST /v1/masks/refine`
- `POST /v1/masks/split`
- `POST /v1/masks/export`

Edits:

- `POST /v1/edits/inpaint`

Workflows:

- `POST /v1/workflows/decompose`
- `POST /v1/workflows/analyze`
- `POST /v1/workflows/inpaint`
- `POST /v1/workflows/assemble`
- `POST /v1/workflows/layer-order`
- `POST /v1/workflows/export`

Presets:

- `GET /v1/presets`
- `GET /v1/presets/{preset_id}`
- `POST /v1/presets`

Quick workflows:

- `POST /v1/quick/psd`
- `POST /v1/quick/psd:sync`
- `POST /v1/quick/analyze`
- `POST /v1/quick/masks`
- `POST /v1/quick/inpaint`
- `POST /v1/quick/package`
- `POST /v1/quick/remove-background`

## Quick PSD Example

```powershell
curl.exe -X POST "http://127.0.0.1:7860/v1/quick/psd" `
  -F "file=@workspace\inputs\image.png" `
  -F "profile=balanced" `
  -F "resolution=1024" `
  -F "steps=30"
```

Poll:

```powershell
curl.exe "http://127.0.0.1:7860/v1/jobs/{job_id}"
```

Download:

```powershell
curl.exe -L -o result.psd "http://127.0.0.1:7860/v1/jobs/{job_id}/psd"
```

For one-call PSD workflow packaging, use `POST /v1/quick/package`. It waits for
the uploaded image job, creates a standard export, and returns its
`download_url`.

```powershell
curl.exe -X POST "http://127.0.0.1:7860/v1/quick/package" `
  -F "file=@workspace\inputs\image.png" `
  -F "format=package_zip" `
  -F "filename=result.zip"
```

## Batch Example

Upload images first, then create a batch of standard jobs:

```json
{
  "type": "decompose.full",
  "items": [
    {"asset_id": "asset_img_1"},
    {"asset_id": "asset_img_2"}
  ],
  "options": {"resolution": 1024, "steps": 30},
  "continue_on_error": true
}
```

Each item becomes a normal job with its own `job_id`; poll
`GET /v1/batches/{batch_id}` for aggregate status or poll individual jobs.
If `webhook_url` is set on the batch request, the service sends ordinary
`job.*` webhook events for item jobs and one terminal `batch.*` event when all
items finish.

Batch exports package existing job artifacts without rerunning work:

```json
{
  "format": "package_zip",
  "filename": "batch.zip",
  "succeeded_only": true
}
```

Supported batch export formats are `package_zip`, `psd_zip`, `previews_zip`,
`masks_zip`, `layer_pngs_zip`, and `diagnostics_zip`.

## Remote Client Example

Replace `192.168.0.183` with the server machine's LAN IP.

CLI:

```powershell
$env:SEETHROUGH_API_URL = "http://192.168.0.183:7860"
$env:SEETHROUGH_API_KEY = "change-me"

python -m app.tools.api_client health

python -m app.tools.api_client quick-package "D:\images\input.png" `
  --output result.zip `
  --format package_zip `
  --resolution 1024 `
  --steps 30

python -m app.tools.api_client parts --q hand --limit 20
python -m app.tools.api_client masks --q hand --has-depth --limit 20
```

Raw curl:

```powershell
curl.exe -X POST "http://192.168.0.183:7860/v1/quick/psd" `
  -H "Authorization: Bearer change-me" `
  -F "file=@D:\images\input.png" `
  -F "profile=balanced" `
  -F "resolution=1024" `
  -F "steps=30"
```

Python:

```python
import requests

base_url = "http://192.168.0.183:7860"
headers = {"Authorization": "Bearer change-me"}

with open(r"D:\images\input.png", "rb") as file:
    response = requests.post(
        f"{base_url}/v1/quick/psd",
        headers=headers,
        files={"file": ("input.png", file, "image/png")},
        data={"profile": "balanced", "resolution": 1024, "steps": 30},
        timeout=60,
    )
response.raise_for_status()
job_id = response.json()["data"]["job_id"]

while True:
    job = requests.get(f"{base_url}/v1/jobs/{job_id}", headers=headers, timeout=30).json()["data"]
    if job["status"] in {"succeeded", "failed", "cancelled"}:
        break

psd = requests.get(f"{base_url}/v1/jobs/{job_id}/psd", headers=headers, timeout=300)
psd.raise_for_status()
open("result.psd", "wb").write(psd.content)
```

## Job Types

Currently implemented:

- `decompose.full`
- `analyze.parts`
- `analyze.masks`
- `analyze.depth`
- `diagnose.parts`
- `preprocess.background`
- `edit.inpaint`
- `edit.part_regenerate`
- `assemble.psd`
- `assemble.layer_order`

`analyze.*` and `diagnose.parts` use the same model inference path as
`decompose.full`, but they now run an analyze-only worker mode: PSD files are
not required, and the service collects semantic parts, masks, depth maps, and
diagnostics from the optimized part outputs.

`edit.inpaint` currently uses OpenCV Telea/Navier-Stokes inpaint for ordinary
mask filling by default. When a command AI provider is configured, set
`engine=ai` to run the provider instead.

`edit.part_regenerate` currently implements the preparation engine used before
AI generation. `POST /v1/jobs/{job_id}/parts/{part_id}/regenerate` with
`engine=prepare` creates a queued job that exports full-part, visible, hidden,
seam, generation, and lock masks plus a context cutout. With a command AI
provider configured, `engine=ai` runs the provider over the context cutout and
generation mask, then registers the output as a part variant.

`PATCH /v1/jobs/{job_id}/parts/{part_id}` updates part display metadata such as
`name`, `tag`, `visible`, `locked`, and custom `metadata`. `part_id` remains
stable so existing URLs, variants, and regenerate calls keep working.

`GET /v1/parts` is a cross-job part index. It supports `job_id`, `status`,
`type`, `part_id`, `tag`, `name`, `q`, `visible`, `limit`, and `offset` query
parameters for external tools that need to scan semantic parts across jobs.
`GET /v1/masks` mirrors that cross-job index for mask assets and also supports
`has_depth`.

Conservative missing-footwear salvage is enabled by default. When `footwear`
is empty and a small bottom extremity can be safely carved from `legwear`, the
service moves those existing pixels into a `footwear` layer and records the
decision in `part_salvage.json`. For direct jobs, send `part_salvage=false` or
`disable_part_salvage=true` to disable it. The old
`experimental_part_salvage=false` flag is treated as legacy and does not
disable the stable salvage pass.

## AI Provider Hook

The local server does not bundle an AI inpaint model. It exposes a stable
command provider hook so a local script can wrap Diffusers, ComfyUI, BrushNet,
PowerPaint, or another generator without changing the API.

```powershell
$env:SEETHROUGH_AI_PROVIDER = "command"
$env:SEETHROUGH_AI_INPAINT_COMMAND = '["python","D:\\models\\inpaint.py","--image","{image}","--mask","{mask}","--output","{output}","--prompt","{prompt}","--negative-prompt","{negative_prompt}","--seed","{seed}","--strength","{strength}"]'
app\bin\run_server.bat --host 0.0.0.0 --port 7860
```

The command must create `{output}` as a PNG with the same canvas size as
`{image}`. Supported placeholders are `{image}`, `{mask}`, `{output}`,
`{prompt}`, `{negative_prompt}`, `{seed}`, `{strength}`, and
`{provider_options_json}`.

`assemble.psd` rebuilds a PSD from an existing decomposition job's full-canvas
part cutouts. Use `/v1/workflows/assemble` for the convenient queued workflow:

```json
{
  "job_id": "job_source_xxx",
  "layers": ["back-hair", "body", "hand-r"],
  "append_missing": true,
  "filename": "assembled.psd"
}
```

`assemble.layer_order` normalizes and records a layer order without rebuilding
the PSD; call it through `/v1/workflows/layer-order` or direct `/v1/jobs`.

Part variants are real stored assets: upload or generate a full-canvas cutout
asset, register it with `POST /variants`, then accept it to rebuild a PSD with
that part replaced.

## Legacy Endpoints

- `GET /health`
- `GET /jobs`
- `GET /jobs/{job_id}`
- `POST /images/remove-green-bg`
- `POST /psd/enhance`
- `POST /psd/backfill-visible`
