# SeeThrough API Reference

This reference is for agents calling a running SeeThrough server from another process or machine.

## Connection

- Base URL examples:
  - `http://127.0.0.1:7860`
  - `http://192.168.0.183:7860`
- Health: `GET /v1/health`
- Capabilities: `GET /v1/system/capabilities`
- Interactive docs, when enabled by FastAPI: `/docs` and `/openapi.json`

Authentication is optional. If enabled, send one of:

```http
Authorization: Bearer <api_key>
X-API-Key: <api_key>
```

All JSON responses are wrapped:

```json
{"data": {}, "request_id": "req_xxx"}
```

All JSON errors are wrapped:

```json
{"error": {"code": "invalid_request", "message": "...", "details": {}}, "request_id": "req_xxx"}
```

Clients may send `X-Request-ID`; the server echoes it in JSON and as a response header.

## Concepts

- Asset: an uploaded or generated file. Many API request bodies refer to `asset_id`.
- Job: queued unit of work. Poll `/v1/jobs/{job_id}` until terminal status.
- Artifact: job output backed by an asset, for example PSD, preview, parts JSON, masks, logs, cutouts.
- Export: packaged output such as a zip or direct PSD/preview export.
- Part: semantic layer record inside a decompose/analyze job. A part usually has cutout, mask, alpha, and optional depth artifacts.
- Variant: replacement cutout asset for one part. Accepting a variant can rebuild a PSD.
- Batch: group of ordinary jobs created together. The GPU worker is still single-queue.

Terminal job statuses: `succeeded`, `failed`, `cancelled`.

Non-terminal statuses include `created`, `queued`, and `running`.

## System Endpoints

| Method | Path | Use |
|---|---|---|
| GET | `/v1/health` | Basic liveness check |
| GET | `/v1/system/info` | Runtime/project information |
| GET | `/v1/system/queue` | Current single-worker queue snapshot |
| GET | `/v1/system/config` | Public server config |
| POST | `/v1/system/cleanup` | Dry-run or perform retention cleanup |
| GET | `/v1/system/quota` | Current principal quota state |
| GET | `/v1/system/ai-provider` | AI command-provider status |
| GET | `/v1/system/gpu` | CUDA/GPU summary |
| GET | `/v1/system/capabilities` | Supported job types and feature flags |

Cleanup body:

```json
{"retention_days": 14, "dry_run": true}
```

## Assets

Upload local file from the client machine:

```http
POST /v1/assets
Content-Type: multipart/form-data

file=<binary image>
```

Create asset from a URL visible to the server:

```http
POST /v1/assets:from-url
{
  "url": "https://example.com/image.png",
  "filename": "image.png",
  "max_bytes": 52428800
}
```

Other asset endpoints:

| Method | Path | Use |
|---|---|---|
| GET | `/v1/assets?type=image&limit=50&offset=0` | List assets |
| GET | `/v1/assets/{asset_id}` | Get metadata |
| GET | `/v1/assets/{asset_id}/download` | Download asset bytes |
| DELETE | `/v1/assets/{asset_id}` | Delete unreferenced asset |
| GET | `/v1/artifacts/{artifact_id}/download` | Download any artifact bytes |

## Jobs

Create a direct job:

```http
POST /v1/jobs
{
  "type": "decompose.full",
  "inputs": {"image": "asset_xxx"},
  "options": {
    "profile": "balanced",
    "remove_background": "auto",
    "resolution": 1024,
    "resolution_depth": 720,
    "steps": 30,
    "seed": 42
  },
  "webhook_url": null
}
```

Supported job types:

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

Job endpoints:

| Method | Path | Use |
|---|---|---|
| POST | `/v1/jobs` | Create and enqueue a job |
| GET | `/v1/jobs?status=succeeded&type=decompose.full&limit=50&offset=0` | List jobs |
| GET | `/v1/jobs/{job_id}` | Get job status/result |
| POST | `/v1/jobs/{job_id}/cancel` | Cancel queued/running job |
| POST | `/v1/jobs/{job_id}/retry` | Recreate and enqueue same job |
| GET | `/v1/jobs/{job_id}/artifacts` | List job artifacts |
| GET | `/v1/jobs/{job_id}/logs` | List stdout/stderr log artifacts |
| GET | `/v1/jobs/{job_id}/preview` | Download preview PNG |
| GET | `/v1/jobs/{job_id}/psd` | Download PSD |
| GET | `/v1/jobs/{job_id}/metadata` | Read metadata artifact JSON |
| GET | `/v1/jobs/{job_id}/diagnostics` | Read diagnostics JSON |

Common decompose options:

- `profile`: usually `fast`, `balanced`, or `quality`
- `remove_background`: `auto`, `green`, or `none`
- `resolution`: main inference resolution, default `1024`
- `resolution_depth`: depth pass resolution, default `720`
- `steps`: generation/inference steps, default `30`
- `seed`: deterministic seed, default `42`
- `visible_backfill`: normally true
- `layer_order_resolver`: normally true
- `missing_part_diagnostics`: normally true
- `experimental_part_salvage`: default `true`; conservative missing-footwear reassignment
- `part_salvage`: direct-job opt-out field; set `false` only when intentionally disabling missing-footwear salvage

## Quick Endpoints

Quick endpoints combine upload and job creation. They accept multipart form data.

### `POST /v1/quick/psd`

Uploads an image and queues `decompose.full`.

Fields:

- `file`: image file
- `profile`: default `balanced`
- `remove_background`: default `auto`
- `resolution`: default `1024`
- `resolution_depth`: default `720`
- `steps`: default `30`
- `seed`: default `42`
- `experimental_part_salvage`: default `true`

Response includes `job_id`, `status_url`, and `asset_id`. Poll then download `/v1/jobs/{job_id}/psd`.

### `POST /v1/quick/psd:sync`

Same inputs as quick PSD plus `wait_timeout_s`. It waits for completion and returns the public job object. It does not stream the PSD file; download `/v1/jobs/{job_id}/psd` after success.

### `POST /v1/quick/package`

Best one-call endpoint when the user wants a downloadable result package.

Additional fields:

- `wait_timeout_s`: default `900`
- `format`: `package_zip`, `masks_zip`, `layer_pngs_zip`, or `diagnostics_zip`
- `include`: comma-separated artifact kinds to restrict package contents
- `filename`: default `quick_package.zip`

On success, response includes `download_url`.

### `POST /v1/quick/analyze`

Uploads image and queues analyze-only worker mode. Produces parts, masks, depth, and diagnostics without requiring PSD output.

Response includes `parts_url` and `masks_url`.

### `POST /v1/quick/masks`

Uploads image and queues mask-focused analysis. Response includes `masks_url`.

### `POST /v1/quick/inpaint`

Uploads image and mask, then queues inpaint.

Fields:

- `file`: image file
- `mask`: mask file
- `engine`: `opencv` or `ai`, default `opencv`
- `algorithm`: `telea` or `ns`, default `telea`
- `radius`: default `3.0`
- `threshold`: default `0`
- `prompt`, `negative_prompt`, `seed`, `strength`: used for AI provider

If `engine=ai` and no provider is configured, the server returns 503 with `ai_provider_unavailable`.

### `POST /v1/quick/remove-background`

Uploads image and queues green/auto background removal.

Fields:

- `file`
- `mode`: `auto`, `green`, or `none`
- `t0`, `t1`, `feather`, `despill`

## Parts And Masks

Job-scoped part endpoints:

| Method | Path | Use |
|---|---|---|
| GET | `/v1/jobs/{job_id}/parts` | Read parts JSON |
| GET | `/v1/jobs/{job_id}/parts/{part_id}` | Get one part record |
| PATCH | `/v1/jobs/{job_id}/parts/{part_id}` | Rename, tag, hide, lock, or set metadata |
| GET | `/v1/jobs/{job_id}/parts/{part_id}/cutout` | Download full-canvas part cutout |
| GET | `/v1/jobs/{job_id}/parts/{part_id}/mask` | Download part mask |
| GET | `/v1/jobs/{job_id}/parts/{part_id}/alpha` | Download alpha mask |
| GET | `/v1/jobs/{job_id}/parts/{part_id}/depth` | Download depth map if available |

Patch body:

```json
{
  "name": "right hand",
  "tag": "hand-r",
  "visible": true,
  "locked": false,
  "metadata": {"note": "reviewed"},
  "replace_metadata": false
}
```

Cross-job indexes:

```http
GET /v1/parts?q=hand&status=succeeded&visible=true&limit=20
GET /v1/masks?q=hand&has_depth=true&limit=20
```

Supported filters:

- `job_id`: comma-separated job IDs
- `status`: comma-separated job statuses
- `type`: comma-separated job types
- `part_id`: comma-separated part IDs
- `tag`, `name`, `q`
- `visible`: boolean
- `has_depth`: boolean, masks only
- `limit`, `offset`

Job-scoped masks:

| Method | Path | Use |
|---|---|---|
| GET | `/v1/jobs/{job_id}/masks` | List part masks for a job |
| GET | `/v1/jobs/{job_id}/masks/{mask_id}` | Get one part mask record, where mask ID is the part ID |

Mask operations expect mask asset IDs:

```http
POST /v1/masks/compose
{
  "masks": ["asset_mask_1", "asset_mask_2"],
  "operation": "union",
  "threshold": 0,
  "invert": false,
  "filename": "composed_mask.png"
}
```

```http
POST /v1/masks/refine
{
  "mask": "asset_mask_1",
  "threshold": 8,
  "dilate": 2,
  "erode": 0,
  "blur_radius": 1.0,
  "invert": false,
  "binarize": false,
  "remove_small_components": 16,
  "filename": "refined_mask.png"
}
```

```http
POST /v1/masks/split
{
  "mask": "asset_mask_1",
  "threshold": 8,
  "min_area": 16,
  "max_components": 64
}
```

```http
POST /v1/masks/export
{
  "masks": ["asset_mask_1", "asset_mask_2"],
  "filename": "masks.zip"
}
```

## Layers And Assembly

Layer order is bottom-to-top.

```http
PATCH /v1/jobs/{job_id}/layers/order
{
  "layers": ["body", "hand-l", "hand-r", "hair-front"],
  "append_missing": true,
  "rebuild_psd": true
}
```

Rebuild a PSD without changing stored order:

```http
POST /v1/jobs/{job_id}/layers/rebuild-psd
{
  "layers": ["body", "hand-l", "hand-r", "hair-front"],
  "filename": "rebuilt.psd"
}
```

Workflow equivalents:

```http
POST /v1/workflows/assemble
{
  "job_id": "job_xxx",
  "layers": ["body", "hand-l", "hand-r"],
  "append_missing": true,
  "filename": "assembled.psd"
}
```

```http
POST /v1/workflows/layer-order
{
  "job_id": "job_xxx",
  "layers": ["body", "hand-l", "hand-r"],
  "append_missing": true
}
```

## Edits

Synchronous OpenCV inpaint:

```http
POST /v1/edits/inpaint
{
  "image": "asset_image",
  "mask": "asset_mask",
  "engine": "opencv",
  "algorithm": "telea",
  "radius": 3.0,
  "threshold": 0,
  "async_job": false
}
```

Queued inpaint:

```http
POST /v1/edits/inpaint
{
  "image": "asset_image",
  "mask": "asset_mask",
  "engine": "opencv",
  "algorithm": "telea",
  "radius": 3.0,
  "threshold": 0,
  "async_job": true
}
```

Part regeneration:

```http
POST /v1/jobs/{job_id}/parts/{part_id}/regenerate
{
  "mode": "hidden_and_seam",
  "engine": "prepare",
  "prompt": "complete the hidden part consistently",
  "negative_prompt": "",
  "seed": 42,
  "strength": 0.65,
  "seam_radius": 8,
  "alpha_threshold": 8,
  "use_visible_original_as_lock": true,
  "layer_order": null,
  "provider_options": {},
  "webhook_url": null
}
```

Modes:

- `hidden_only`
- `hidden_and_seam`
- `full_part`
- `visible_source_restore`

Engines:

- `prepare`: creates masks/context assets for external generation.
- `ai`: requires configured command AI provider and registers the output as a variant.

## Variants

Register a replacement cutout asset:

```http
POST /v1/jobs/{job_id}/parts/{part_id}/variants
{
  "cutout_asset_id": "asset_cutout_full_canvas",
  "label": "candidate 1",
  "source": "imported",
  "metadata": {}
}
```

The variant cutout must match the original full-canvas part cutout size.

Accept a variant:

```http
POST /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept
{
  "rebuild_psd": true,
  "create_version": true,
  "filename": "variant_accepted.psd"
}
```

Variant endpoints:

| Method | Path | Use |
|---|---|---|
| GET | `/v1/jobs/{job_id}/parts/{part_id}/variants` | List variants |
| POST | `/v1/jobs/{job_id}/parts/{part_id}/variants` | Register variant |
| GET | `/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}` | Get variant |
| POST | `/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept` | Accept and optionally rebuild |
| DELETE | `/v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}` | Delete variant record |

## Exports

Job export:

```http
POST /v1/jobs/{job_id}/export
{
  "format": "package_zip",
  "include": []
}
```

Formats:

- `package_zip`
- `masks_zip`
- `layer_pngs_zip`
- `diagnostics_zip`
- `psd`
- `preview`

Export endpoints:

| Method | Path | Use |
|---|---|---|
| GET | `/v1/exports?kind=package_zip&limit=50&offset=0` | List exports |
| GET | `/v1/exports/{export_id}` | Get export metadata |
| GET | `/v1/exports/{export_id}/download` | Download export |
| POST | `/v1/workflows/export` | Export by body containing `job_id`, `format`, `include` |

## Batches

Create a batch from uploaded assets:

```http
POST /v1/batches
{
  "type": "decompose.full",
  "items": [
    {"item_id": "img-001", "asset_id": "asset_1", "options": {}, "metadata": {}},
    {"item_id": "img-002", "asset_id": "asset_2", "options": {}, "metadata": {}}
  ],
  "options": {"resolution": 1024, "steps": 30},
  "metadata": {"source": "remote-agent"},
  "webhook_url": null,
  "continue_on_error": true
}
```

Batch endpoints:

| Method | Path | Use |
|---|---|---|
| POST | `/v1/batches` | Create jobs for all items |
| GET | `/v1/batches?status=running&type=decompose.full&limit=50&offset=0` | List batches |
| GET | `/v1/batches/{batch_id}` | Get aggregate status |
| POST | `/v1/batches/{batch_id}/cancel` | Cancel queued/running jobs |
| GET | `/v1/batches/{batch_id}/artifacts?succeeded_only=true` | List selected artifacts |
| POST | `/v1/batches/{batch_id}/export` | Package batch artifacts |

Batch export body:

```json
{
  "format": "package_zip",
  "include": [],
  "succeeded_only": true,
  "filename": "batch.zip"
}
```

Batch export formats:

- `package_zip`
- `psd_zip`
- `previews_zip`
- `masks_zip`
- `layer_pngs_zip`
- `diagnostics_zip`

## Presets

```http
GET /v1/presets
GET /v1/presets/{preset_id}
```

Create custom preset:

```http
POST /v1/presets
{
  "preset_id": "my-balanced",
  "name": "My Balanced",
  "description": "Project default",
  "category": "decompose",
  "options": {"resolution": 1024, "steps": 30}
}
```

Built-in presets include `fast`, `balanced`, `quality`, `analysis-only`, `psd-production`, and `mask-clean`.

## Webhooks

`POST /v1/jobs`, `/v1/workflows/decompose`, `/v1/workflows/analyze`, `/v1/workflows/assemble`, `/v1/workflows/layer-order`, part regenerate, and batches can accept `webhook_url`.

Job terminal webhook payload:

```json
{
  "event": "job.succeeded",
  "request_id": "req_xxx",
  "data": {
    "job_id": "job_xxx",
    "type": "decompose.full",
    "status": "succeeded",
    "stage": "completed",
    "progress": 1.0,
    "outputs": {},
    "artifacts": []
  }
}
```

Batch terminal webhook uses `batch.succeeded`, `batch.failed`, `batch.cancelled`, or `batch.partial`.
