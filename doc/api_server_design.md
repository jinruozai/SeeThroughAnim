# SeeThrough API 服务器完整设计方案

日期：2026-06-04  
项目：SeeThrough 本地部署、图像语义分解、PSD 生成与后续编辑服务

## 1. 定位

这个服务不应该只是“上传图片，导出 PSD”。更准确的定位是：

```text
图像语义分解 + 部件资产生成 + Mask/Depth 分析 + PSD 组装 + 局部编辑/重绘 + 多格式导出
```

PSD 是最重要的输出之一，但不是唯一输出。系统应把 SeeThrough 的能力拆成可复用的原子能力，再提供少量好用的快捷工作流。

最终 API 分两层：

- 快捷接口：给普通调用方直接用，例如上传图片直接生成 PSD、导出 masks、普通重绘。
- 通用任务接口：给系统集成、前端、批处理、后续扩展用，通过 `job.type` 组合各种能力。

## 2. 设计目标

1. 上传一张图即可生成 PSD、预览图、metadata、诊断报告。
2. 支持只分析语义部件，不生成 PSD。
3. 支持导出部件 cutout、mask、soft alpha、depth。
4. 支持普通 inpaint 和基于部件的局部重绘。
5. 支持生成后查看、隐藏、重排、替换、重做部件。
6. 支持多格式导出：PSD、PNG、masks zip、layer pngs、diagnostics zip。
7. 推理任务异步排队，GPU worker 串行处理，避免显存冲突。
8. API 不暴露本机 Windows 路径，对外只暴露 `id` 和下载 URL。
9. 实验功能可通过参数启用，但默认关闭。
10. 第一版可以简单实现，但数据模型必须能支撑最终形态。

## 3. 核心原则

### 3.1 资源统一

所有输入输出都抽象为资源：

- `Asset`：上传或生成的文件。
- `Artifact`：某个 job 产生的产物。
- `Job`：异步任务。
- `Part`：语义部件。
- `Mask`：mask 或 alpha 图。
- `Variant`：局部重绘候选。
- `Export`：导出包。

外部调用方永远通过 `asset_id`、`job_id`、`artifact_id` 访问数据。

### 3.2 工作流可组合

一键 PSD 生成只是组合流程：

```text
upload
-> remove background
-> semantic parts
-> depth
-> left/right split
-> layer order resolve
-> visible backfill
-> missing part diagnostics
-> assemble PSD
-> preview
-> export metadata
```

其中每一步都应能独立作为 job type 提供。

### 3.3 默认稳定，实验显式

默认流程只启用验证过的稳定能力，例如：

- 绿幕/背景预处理。
- 去 PSD layer mask。
- 可见像素回写。
- 稳定图层排序。
- 缺失部件诊断。

实验能力必须显式启用，例如：

- `experimental_part_salvage`
- 颜色相似度排序证据。
- 尚未充分验证的 mask 自动修复。

### 3.4 结果不可变，编辑产生新版本

基础分解结果不直接覆盖。后续操作应生成：

- 新 artifact；
- 新 variant；
- 新 export；
- 或新的 result version。

这样便于回滚、对比、审计，也适合多人服务。

## 4. 资源模型

### 4.1 Asset

`Asset` 表示文件型资源，可以是用户上传，也可以是系统生成。

类型：

```text
image
psd
mask
depth
cutout
preview
metadata
diagnostics
log
zip
```

示例：

```json
{
  "asset_id": "asset_01HX...",
  "type": "image",
  "mime_type": "image/png",
  "filename": "input.png",
  "size_bytes": 1234567,
  "width": 1024,
  "height": 1024,
  "created_at": "2026-06-04T16:00:00+08:00",
  "download_url": "/v1/assets/asset_01HX/download"
}
```

### 4.2 Job

`Job` 表示一次异步任务。

状态：

```text
created
queued
running
succeeded
failed
cancelled
```

阶段：

```text
upload
preprocess
layerdiff
depth
assemble
postprocess
export
completed
```

示例：

```json
{
  "job_id": "job_01HX...",
  "type": "decompose.full",
  "status": "running",
  "stage": "depth",
  "progress": 0.65,
  "created_at": "2026-06-04T16:00:00+08:00",
  "started_at": "2026-06-04T16:01:00+08:00",
  "finished_at": null,
  "inputs": {
    "image": "asset_01HX..."
  },
  "outputs": {},
  "stats": {
    "queue_time_s": 12.4,
    "elapsed_time_s": 82.1
  }
}
```

### 4.3 Artifact

`Artifact` 是 job 的产物。一个 job 可以有很多 artifacts。

常见 artifact：

```text
preview
psd
metadata
parts_json
masks_zip
depth_png
layer_order_json
part_salvage_json
diagnostics_zip
log
```

示例：

```json
{
  "artifact_id": "art_01HX...",
  "job_id": "job_01HX...",
  "kind": "psd",
  "asset_id": "asset_01HY...",
  "download_url": "/v1/artifacts/art_01HX/download"
}
```

### 4.4 Part

`Part` 表示语义部件。

示例：

```json
{
  "part_id": "handwear-l",
  "display_name": "left hand / sleeve",
  "bbox": [490, 385, 642, 639],
  "depth_median": 0.027,
  "order": 23,
  "visible": true,
  "locked": false,
  "status": "accepted",
  "assets": {
    "cutout": "asset_cutout_xxx",
    "alpha": "asset_alpha_xxx",
    "mask": "asset_mask_xxx",
    "depth": "asset_depth_xxx"
  },
  "diagnostics": {
    "empty": false,
    "split_from": "handwear",
    "missing_part": false
  }
}
```

### 4.5 Mask

Mask 是一等资源，不只是 PSD 的副产物。

类型：

```text
binary
soft_alpha
visible
hidden
uncertain
union
intersection
user_brush
```

### 4.6 Variant

`Variant` 表示某个部件或普通重绘产生的候选结果。

```json
{
  "variant_id": "var_01HX...",
  "part_id": "footwear",
  "job_id": "job_01HX...",
  "source_job_id": "job_01HW...",
  "status": "candidate",
  "assets": {
    "cutout": "asset_xxx",
    "preview": "asset_xxx"
  },
  "seed": 12345,
  "prompt": "restore the original shoe shape"
}
```

## 5. 目录结构

内部可以继续使用本地 workspace，但对外不暴露路径。

```text
workspace/
  api/
    assets/
      asset_xxx/
        asset.json
        data.png

    jobs/
      job_xxx/
        job.json
        input.png
        preprocessed.png
        preview.png
        result.psd
        metadata.json
        parts.json
        layer_order.json
        part_salvage.json
        stats.json
        artifacts.json
        logs/
        parts/
        masks/
        variants/

    exports/
      export_xxx/
        export.json
        package.zip
```

## 6. API 版本与响应格式

所有正式接口使用 `/v1` 前缀。

成功响应：

```json
{
  "data": {},
  "request_id": "req_01HX..."
}
```

错误响应：

```json
{
  "error": {
    "code": "invalid_request",
    "message": "asset_id is required",
    "details": {}
  },
  "request_id": "req_01HX..."
}
```

常见错误码：

```text
invalid_request
not_found
conflict
queue_full
unsupported_media_type
job_cancelled
job_failed
gpu_unavailable
internal_error
```

## 7. 快捷接口

快捷接口给调用方直接用。它们内部仍然创建标准 job 和 artifact。

### 7.1 上传即生成 PSD

推荐异步接口：

```http
POST /v1/quick/psd
Content-Type: multipart/form-data
```

表单字段：

```text
file: image
profile: balanced
remove_background: auto | green | none
resolution: 1024
steps: 30
seed: optional
```

返回：

```json
{
  "data": {
    "job_id": "job_xxx",
    "status": "queued",
    "status_url": "/v1/jobs/job_xxx",
    "preview_url": null,
    "psd_url": null
  }
}
```

### 7.2 上传即生成 PSD，同步版

```http
POST /v1/quick/psd:sync
```

说明：

- 适合本地测试、小脚本。
- 生产环境需要 timeout 限制。
- 内部仍然创建 job，只是 HTTP 阻塞等待完成。

返回：

```json
{
  "data": {
    "job_id": "job_xxx",
    "status": "succeeded",
    "preview_url": "/v1/jobs/job_xxx/preview",
    "psd_url": "/v1/jobs/job_xxx/psd",
    "metadata_url": "/v1/jobs/job_xxx/metadata",
    "diagnostics_url": "/v1/jobs/job_xxx/diagnostics"
  }
}
```

### 7.3 上传即分析

```http
POST /v1/quick/analyze
```

用途：

- 语义部件分析。
- mask 导出。
- depth 导出。
- 缺失部件诊断。

请求：

```text
file: image
outputs: parts,masks,depth,diagnostics
```

### 7.4 上传即导出 masks

```http
POST /v1/quick/masks
```

参数：

```text
file: image
parts: all | comma-separated part ids
mask_type: binary | soft_alpha | visible | hidden | uncertain
format: zip | json
```

### 7.5 上传即去背景

```http
POST /v1/quick/remove-background
```

参数：

```text
file: image
mode: auto | green | none
```

### 7.6 上传即普通重绘

```http
POST /v1/quick/inpaint
```

参数：

```text
image: image
mask: mask image
prompt: string
seed: optional
strength: optional
```

### 7.7 上传即完整包

```http
POST /v1/quick/package
```

输出：

```text
result.psd
preview.png
parts.json
masks.zip
depth.png
diagnostics.zip
```

## 8. 通用 Asset API

```http
POST   /v1/assets
POST   /v1/assets:from-url
GET    /v1/assets/{asset_id}
GET    /v1/assets/{asset_id}/download
DELETE /v1/assets/{asset_id}
```

上传返回：

```json
{
  "data": {
    "asset_id": "asset_xxx",
    "type": "image",
    "download_url": "/v1/assets/asset_xxx/download"
  }
}
```

## 9. 通用 Job API

```http
POST /v1/jobs
GET  /v1/jobs
GET  /v1/jobs/{job_id}
POST /v1/jobs/{job_id}/cancel
POST /v1/jobs/{job_id}/retry
GET  /v1/jobs/{job_id}/artifacts
GET  /v1/jobs/{job_id}/logs
```

创建 job：

```json
{
  "type": "decompose.full",
  "inputs": {
    "image": "asset_xxx"
  },
  "options": {
    "profile": "balanced",
    "resolution": 1024,
    "steps": 30,
    "seed": 42,
    "remove_background": "auto",
    "visible_backfill": true,
    "layer_order_resolver": true,
    "missing_part_diagnostics": true,
    "experimental_part_salvage": false
  },
  "webhook_url": null
}
```

返回：

```json
{
  "data": {
    "job_id": "job_xxx",
    "status": "queued",
    "queue_position": 2,
    "status_url": "/v1/jobs/job_xxx"
  }
}
```

## 10. Job Types

### 10.1 完整分解

```text
decompose.full
```

输入：

```text
image
```

输出：

```text
psd
preview
metadata
parts_json
layer_order_json
part_salvage_json
diagnostics
logs
```

### 10.2 只做语义部件分析

```text
analyze.parts
```

输出：

```text
parts.json
part cutouts
part alpha
part masks
missing part diagnostics
```

### 10.3 只做 masks

```text
analyze.masks
```

输出：

```text
binary masks
soft alpha masks
visible masks
hidden masks
uncertain masks
```

### 10.4 只做 depth

```text
analyze.depth
```

输出：

```text
depth.png
depth.json
depth.psd
```

### 10.5 背景预处理

```text
preprocess.background
```

能力：

```text
green screen removal
solid background removal
transparent background normalization
```

### 10.6 PSD 组装

```text
assemble.psd
```

输入：

```text
parts
alpha
depth
layer_order
```

输出：

```text
psd
preview
metadata
```

### 10.7 图层顺序求解

```text
assemble.layer_order
```

输入：

```text
parts
depth
optional source image
```

输出：

```text
layer_order.json
order diagnostics
```

### 10.8 可见像素回写

```text
enhance.visible_backfill
```

输入：

```text
psd
source image
```

输出：

```text
enhanced psd
diff heatmap
backfill report
```

### 10.9 缺失部件诊断

```text
diagnose.parts
```

检测：

```text
empty critical part
merged left/right part
oversized semantic part
missing footwear
layer order conflicts
mask leakage
```

### 10.10 普通重绘

```text
edit.inpaint
```

输入：

```text
image
mask
prompt
```

输出：

```text
edited image
preview
metadata
```

### 10.11 部件重绘

```text
edit.part_regenerate
```

输入：

```text
source job
part_id
mode
prompt
seed
```

模式：

```text
hidden_only
hidden_and_seam
full_part
visible_source_restore
```

输出：

```text
variant
preview
part cutout
updated masks
```

## 11. Workflow API

Workflow 是比 job type 更面向产品的组合入口。

```http
POST /v1/workflows/decompose
POST /v1/workflows/analyze
POST /v1/workflows/inpaint
POST /v1/workflows/export
```

示例：

```json
{
  "image": "asset_xxx",
  "profile": "balanced",
  "outputs": [
    "psd",
    "preview",
    "parts",
    "masks",
    "depth",
    "diagnostics"
  ],
  "options": {
    "remove_background": "auto",
    "split_left_right": true,
    "visible_backfill": true,
    "layer_order_resolver": true,
    "missing_part_diagnostics": true,
    "experimental_part_salvage": false
  }
}
```

## 12. Parts API

```http
GET   /v1/jobs/{job_id}/parts
GET   /v1/jobs/{job_id}/parts/{part_id}
GET   /v1/jobs/{job_id}/parts/{part_id}/cutout
GET   /v1/jobs/{job_id}/parts/{part_id}/mask
GET   /v1/jobs/{job_id}/parts/{part_id}/alpha
GET   /v1/jobs/{job_id}/parts/{part_id}/depth
PATCH /v1/jobs/{job_id}/parts/{part_id}
```

`PATCH` 示例：

```json
{
  "display_name": "left sleeve",
  "visible": true,
  "locked": false,
  "status": "accepted"
}
```

## 13. Layer API

```http
GET   /v1/jobs/{job_id}/layers
PATCH /v1/jobs/{job_id}/layers/order
POST  /v1/jobs/{job_id}/layers/rebuild-psd
```

修改顺序：

```json
{
  "order": [
    "back hair",
    "bottomwear",
    "topwear",
    "face",
    "front hair"
  ],
  "rebuild_psd": true
}
```

## 14. Mask API

```http
GET  /v1/jobs/{job_id}/masks
GET  /v1/jobs/{job_id}/masks/{mask_id}
POST /v1/masks/compose
POST /v1/masks/refine
POST /v1/masks/split
POST /v1/masks/export
```

### 14.1 Mask Compose

```json
{
  "operation": "union",
  "masks": ["mask_a", "mask_b"],
  "output_type": "binary"
}
```

### 14.2 Mask Refine

```json
{
  "mask": "asset_mask_xxx",
  "image": "asset_img_xxx",
  "mode": "soft_alpha",
  "options": {
    "feather": 2,
    "remove_small_components": true
  }
}
```

### 14.3 Mask Split

```json
{
  "mask": "asset_mask_xxx",
  "strategy": "left_right_components",
  "min_area": 48
}
```

## 15. Edit / 重绘 API

### 15.1 普通 Inpaint

```http
POST /v1/edits/inpaint
```

```json
{
  "image": "asset_img_xxx",
  "mask": "asset_mask_xxx",
  "engine": "ai",
  "prompt": "restore the missing fabric pattern",
  "negative_prompt": "",
  "seed": 123,
  "strength": 0.65,
  "outputs": ["image", "preview"]
}
```

### 15.2 部件重绘

```http
POST /v1/jobs/{job_id}/parts/{part_id}/regenerate
```

```json
{
  "mode": "hidden_and_seam",
  "engine": "prepare",
  "prompt": "continue the original fabric pattern",
  "seed": 12345,
  "strength": 0.65,
  "use_visible_original_as_lock": true,
  "seam_radius": 8,
  "alpha_threshold": 8
}
```

返回：

```json
{
  "data": {
    "variant_id": null,
    "status": "queued",
    "job_id": "job_regen_xxx",
    "engine": "prepare"
  }
}
```

当前实现的 `engine=prepare` 不做 AI 生成。它会根据目标部件 alpha 与上方图层 alpha
推导 hidden/seam/generation/lock masks，并产出 context cutout 和报告 JSON。
`engine=ai` 通过当前 command provider hook 启用；未配置 provider 时返回
`ai_provider_unavailable`，配置后会调用外部生成器。

### 15.3 Variant 管理

```http
GET    /v1/jobs/{job_id}/parts/{part_id}/variants
GET    /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}
POST   /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept
DELETE /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}
```

接受 variant：

```json
{
  "rebuild_psd": true,
  "create_version": true
}
```

## 16. Export API

```http
POST /v1/jobs/{job_id}/export
GET  /v1/exports/{export_id}
GET  /v1/exports/{export_id}/download
```

导出格式：

```text
psd
png
layer_pngs
masks_zip
metadata_json
diagnostics_zip
package_zip
```

示例：

```json
{
  "format": "package_zip",
  "include": [
    "psd",
    "preview",
    "parts",
    "masks",
    "depth",
    "diagnostics"
  ],
  "options": {
    "remove_layer_masks": true,
    "mask_type": "soft_alpha"
  }
}
```

## 17. Preset API

```http
GET  /v1/presets
GET  /v1/presets/{preset_id}
POST /v1/presets
```

内置 preset：

```text
fast
balanced
quality
analysis-only
psd-production
experimental
```

示例：

```json
{
  "preset_id": "balanced",
  "resolution": 1024,
  "steps": 30,
  "remove_background": "auto",
  "visible_backfill": true,
  "layer_order_resolver": true,
  "missing_part_diagnostics": true,
  "experimental_part_salvage": false
}
```

## 18. System API

```http
GET /v1/health
GET /v1/system/info
GET /v1/system/queue
GET /v1/system/gpu
GET /v1/system/capabilities
```

`/system/capabilities` 返回当前服务支持的 job types、模型、实验功能开关。

示例：

```json
{
  "data": {
    "job_types": [
      "decompose.full",
      "analyze.parts",
      "analyze.depth",
      "edit.inpaint"
    ],
    "experimental_features": {
      "part_salvage": false,
      "source_color_layer_order": false
    },
    "gpu": {
      "available": true,
      "queue_mode": "single_worker"
    }
  }
}
```

## 19. Webhook 与事件

任务可以传 `webhook_url`。状态变化时发送：

```text
job.queued
job.started
job.progress
job.succeeded
job.failed
job.cancelled
```

Webhook payload：

```json
{
  "event": "job.succeeded",
  "job_id": "job_xxx",
  "status": "succeeded",
  "outputs": {
    "preview_url": "/v1/jobs/job_xxx/preview",
    "psd_url": "/v1/jobs/job_xxx/psd"
  }
}
```

## 20. 第一阶段建议实现范围

第一阶段不要一次做完整平台，先把稳定闭环做扎实。

### 必做接口

```http
GET  /v1/health
GET  /v1/system/info
GET  /v1/system/queue

POST /v1/assets
GET  /v1/assets/{asset_id}
GET  /v1/assets/{asset_id}/download

POST /v1/jobs
GET  /v1/jobs
GET  /v1/jobs/{job_id}
POST /v1/jobs/{job_id}/cancel
GET  /v1/jobs/{job_id}/artifacts
GET  /v1/jobs/{job_id}/logs

POST /v1/quick/psd
POST /v1/quick/psd:sync

GET  /v1/jobs/{job_id}/preview
GET  /v1/jobs/{job_id}/psd
GET  /v1/jobs/{job_id}/metadata
GET  /v1/jobs/{job_id}/diagnostics
GET  /v1/jobs/{job_id}/parts
```

### 第一阶段 job types

```text
decompose.full
preprocess.background
diagnose.parts
assemble.psd
enhance.visible_backfill
```

### 第一阶段输出

```text
result.psd
preview.png
metadata.json
parts.json
layer_order.json
part_salvage.json
stats.json
logs
```

## 21. 第二阶段建议实现范围

```http
POST /v1/quick/analyze
POST /v1/quick/masks
POST /v1/quick/remove-background

GET  /v1/jobs/{job_id}/parts/{part_id}/cutout
GET  /v1/jobs/{job_id}/parts/{part_id}/mask
GET  /v1/jobs/{job_id}/parts/{part_id}/depth

POST /v1/jobs/{job_id}/export
GET  /v1/exports/{export_id}/download
```

增加 job types：

```text
analyze.parts
analyze.masks
analyze.depth
assemble.layer_order
```

## 22. 第三阶段建议实现范围

```http
POST /v1/quick/inpaint
POST /v1/edits/inpaint
POST /v1/jobs/{job_id}/parts/{part_id}/regenerate
GET  /v1/jobs/{job_id}/parts/{part_id}/variants
POST /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept
```

增加 job types：

```text
edit.inpaint
edit.part_regenerate
mask.refine
mask.split
```

## 23. 安全与服务化

第一版本地可不做复杂鉴权，但最终应预留：

- API Key。
- 用户 / 项目隔离。
- 最大上传大小。
- 最大队列长度。
- 单用户并发限制。
- 任务保留天数。
- 输出文件自动清理。
- Webhook 签名。
- 日志脱敏。

## 24. 推荐默认配置

```json
{
  "server": {
    "host": "127.0.0.1",
    "port": 7860,
    "api_prefix": "/v1"
  },
  "queue": {
    "mode": "single_gpu_worker",
    "max_pending_jobs": 20,
    "job_timeout_s": 900
  },
  "decompose": {
    "profile": "balanced",
    "resolution": 1024,
    "resolution_depth": 720,
    "steps": 30,
    "remove_background": "auto",
    "visible_backfill": true,
    "layer_order_resolver": true,
    "missing_part_diagnostics": true,
    "experimental_part_salvage": false
  },
  "storage": {
    "workspace_dir": "workspace/api",
    "retention_days": 14
  }
}
```

## 24.1 当前实现状态

截至 2026-06-04，本地 `app/server` 已落地这些能力：

```text
系统：
GET  /v1/health
GET  /v1/system/info
GET  /v1/system/queue
GET  /v1/system/config
POST /v1/system/cleanup
GET  /v1/system/quota
GET  /v1/system/ai-provider
GET  /v1/system/gpu
GET  /v1/system/capabilities

资产：
POST   /v1/assets
GET    /v1/assets
POST   /v1/assets:from-url
GET    /v1/assets/{asset_id}
GET    /v1/assets/{asset_id}/download
DELETE /v1/assets/{asset_id}
GET    /v1/artifacts/{artifact_id}/download

任务：
POST /v1/jobs
GET  /v1/jobs
GET  /v1/jobs/{job_id}
POST /v1/jobs/{job_id}/cancel
POST /v1/jobs/{job_id}/retry
GET  /v1/jobs/{job_id}/artifacts
GET  /v1/jobs/{job_id}/logs
GET  /v1/jobs/{job_id}/preview
GET  /v1/jobs/{job_id}/psd
GET  /v1/jobs/{job_id}/metadata
GET  /v1/jobs/{job_id}/diagnostics
GET  /v1/jobs/{job_id}/parts

批处理：
POST /v1/batches
GET  /v1/batches
GET  /v1/batches/{batch_id}
POST /v1/batches/{batch_id}/cancel
GET  /v1/batches/{batch_id}/artifacts
POST /v1/batches/{batch_id}/export

部件与 mask：
GET /v1/parts
GET /v1/jobs/{job_id}/parts/{part_id}
PATCH /v1/jobs/{job_id}/parts/{part_id}
GET /v1/jobs/{job_id}/parts/{part_id}/cutout
GET /v1/jobs/{job_id}/parts/{part_id}/mask
GET /v1/jobs/{job_id}/parts/{part_id}/alpha
GET /v1/jobs/{job_id}/parts/{part_id}/depth
GET /v1/jobs/{job_id}/masks
GET /v1/jobs/{job_id}/masks/{mask_id}
GET /v1/jobs/{job_id}/layers
PATCH /v1/jobs/{job_id}/layers/order
POST /v1/jobs/{job_id}/layers/rebuild-psd
POST /v1/jobs/{job_id}/parts/{part_id}/regenerate
GET /v1/jobs/{job_id}/parts/{part_id}/variants
POST /v1/jobs/{job_id}/parts/{part_id}/variants
GET /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}
POST /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}/accept
DELETE /v1/jobs/{job_id}/parts/{part_id}/variants/{variant_id}

独立 mask：
GET /v1/masks
POST /v1/masks/compose
POST /v1/masks/refine
POST /v1/masks/split
POST /v1/masks/export

编辑：
POST /v1/edits/inpaint

Workflow：
POST /v1/workflows/decompose
POST /v1/workflows/analyze
POST /v1/workflows/inpaint
POST /v1/workflows/assemble
POST /v1/workflows/layer-order
POST /v1/workflows/export

Preset：
GET  /v1/presets
GET  /v1/presets/{preset_id}
POST /v1/presets

导出：
POST /v1/jobs/{job_id}/export
GET  /v1/exports
GET  /v1/exports/{export_id}
GET  /v1/exports/{export_id}/download

快捷：
POST /v1/quick/psd
POST /v1/quick/psd:sync
POST /v1/quick/analyze
POST /v1/quick/masks
POST /v1/quick/inpaint
POST /v1/quick/package
POST /v1/quick/remove-background
```

服务化：

```text
可选 API Key：设置 SEETHROUGH_API_KEY 后启用
支持 Authorization: Bearer <key>
支持 X-API-Key: <key>
队列上限：SEETHROUGH_MAX_PENDING_JOBS，默认 20
保留天数：SEETHROUGH_RETENTION_DAYS，默认 14
启动清理：SEETHROUGH_CLEANUP_ON_STARTUP，默认 false
远程上传上限：SEETHROUGH_MAX_REMOTE_ASSET_MB，默认 50
列表分页：GET /v1/jobs、/v1/assets、/v1/exports 支持 limit/offset
任务过滤：GET /v1/jobs 支持 status/type
批处理：/v1/batches 可为每个 item 创建标准 job，并实时汇总状态
批处理导出：/v1/batches/{batch_id}/export 可将成功 item 的现有 artifacts 打包为 zip
Webhook：带 webhook_url 的 job 在 succeeded/failed/cancelled 后发送 JSON POST
Webhook 结果：写回 job.webhook_delivery
Batch webhook：带 webhook_url 的 batch 在所有 item 结束后发送一次 terminal batch.* JSON POST，并写回 batch.webhook_delivery
Quota：SEETHROUGH_QUOTA_ENABLED 启用后按调用方限制每日异步任务数
Quota 上限：SEETHROUGH_QUOTA_DAILY_JOBS，默认 100
Quota 查询：GET /v1/system/quota
Request ID：支持 X-Request-ID，JSON envelope 与响应头都会回传 request_id
AI Provider：SEETHROUGH_AI_PROVIDER=command 可启用外部命令式生成器
AI Command：SEETHROUGH_AI_INPAINT_COMMAND，JSON command template
AI Timeout：SEETHROUGH_AI_TIMEOUT_S，默认 900
```

已实现 job type：

```text
decompose.full
analyze.parts
analyze.masks
analyze.depth
diagnose.parts
preprocess.background
edit.inpaint
edit.part_regenerate
assemble.psd
assemble.layer_order
```

其中 `analyze.*` 和 `diagnose.parts` 仍复用 `decompose.full` 的模型推理路径，
但 worker 已经进入 analyze-only 产物模式：不强制生成 PSD，
而是从 optimized part outputs 收集 semantic parts、part cutouts、masks、depth 和 diagnostics。
这样外部 API 形态已经稳定；后续如果要进一步加速，可以在模型层跳过不需要的阶段，
不需要改调用协议。

`edit.inpaint` 当前使用 OpenCV Telea/Navier-Stokes 作为普通修补基础引擎，
适合小范围背景/纹理补洞。服务现在也提供 command AI provider hook：
配置 `SEETHROUGH_AI_PROVIDER=command` 和 `SEETHROUGH_AI_INPAINT_COMMAND`
后，`engine=ai` 会调用外部命令生成 `{output}`，并继续复用当前 job / asset 协议。

`edit.part_regenerate` 当前已实现 prepare engine：创建标准 job，产出 full-part、
visible、hidden、seam、generation、lock masks、context cutout、visible source cutout
和 prepare report。配置 command AI provider 后，`engine=ai` 会基于 context cutout
和 generation mask 调用外部生成器，输出 full-canvas cutout，并自动登记为该 part 的
variant；accept/rebuild 仍复用当前 variant 协议。

Variant 管理当前已经是真实产物管理：调用方可以上传或生成一个 full-canvas cutout
asset，登记到指定 part 的 variants，accept 时服务会用该 cutout 替换原 part 并重建 PSD。

`assemble.psd` 和 `assemble.layer_order` 已经接入标准 job 队列。
前者从已有分解 job 的 full-canvas part cutouts 按指定 layer order 重建 PSD；
后者只产出规范化 layer_order JSON。二者都支持 quota、cancel、webhook、job polling 和 artifact 下载。

仍未实现的最终形态能力：

```text
内置 AI inpaint 模型
内置 AI 部件 regenerate 模型
模型层轻量 analyze worker：在推理阶段跳过不需要的子阶段
```

## 25. 总结

推荐最终 API 形态：

```text
/v1/quick/*      给人直接用，上传即得到结果
/v1/jobs         给系统组合能力，所有任务统一排队
/v1/batches      批量创建和管理标准 jobs
/v1/assets       管理输入输出文件
/v1/parts        查看和操作语义部件
/v1/masks        单独处理 mask
/v1/edits        普通重绘和部件重绘
/v1/exports      多格式导出
/v1/system       健康、队列、能力查询
```

第一版先实现“上传即 PSD + 标准 job + artifacts + parts/diagnostics”，但底层数据结构按最终形态设计。这样后续增加 mask 导出、语义分析、普通重绘、局部重做时，只是新增 job type 和 artifact，不需要推翻 API。
