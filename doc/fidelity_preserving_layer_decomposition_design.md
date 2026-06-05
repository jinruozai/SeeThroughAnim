# 保真优先的可编辑 PSD 分层方案

日期：2026-06-03  
项目：SeeThrough 本地部署与后续 API 服务

## 1. 背景

当前 See-through 项目的能力很强，但它的核心目标不是“把原图像素无损切开”，而是把单张动漫角色图转成可编辑、可动的 2.5D 语义图层。它会用扩散模型重新生成透明图层，再用深度估计决定图层顺序。

因此，现有 PSD flatten 后和原图不完全一致是预期现象。常见差异包括：

- 细小饰品、发丝、花纹被简化或遗漏。
- 半透明披风、阴影、抗锯齿边缘被错误归属。
- 被遮挡区域由模型补全，和原图风格可能不连续。
- 深度排序错误导致局部前后关系不一致。
- alpha 阈值、裁剪、分辨率变化造成细节丢失。

我们的目标不是否定 See-through，而是把它作为“初始语义分层提案器”，再叠加一套保真重建与局部重做机制。

## 2. 核心目标

最终系统要同时满足两个产品需求：

1. PSD 默认合成后尽量接近原图。
2. 每个部件有合理的隐藏补全，可以编辑和移动。

这里没有理论冲突。被遮挡区域没有唯一真实答案，但这不影响产品目标。隐藏区域只需要是合理补全；用户不满意时，可以按部件重新生成。

系统默认只生成一套结果，不一次性生成多个候选。局部不满意时，由用户触发重新生成。

## 3. 设计原则

### 3.1 可见区域保真

原图里已经看得见、且归属高置信的像素，不应该交给扩散模型重画，而应该直接回写到对应部件图层。

这部分是确定信息，目标是稳定、可复现、接近原图。

### 3.2 隐藏区域生成

原图里被遮挡、缺失、透明未知的区域，由生成模型补全。

这部分不是唯一真相，而是合理猜测。默认生成一次；用户不满意，再按部件局部重做。

### 3.3 边缘区域软处理

发丝、半透明材质、阴影、抗锯齿边缘不能粗暴二值切分。它们应该进入 uncertain 区域，用 soft alpha、matting、transition band 和局部融合处理。

### 3.4 静态保真和可编辑性分离

PSD 可以包含一个可选 correction layer。默认打开时保证 flatten 接近原图；用户做动画、拆层、编辑时可以关闭它。

correction layer 不是失败补丁，而是单图欠定分解问题的产品级保险。

## 4. 最终方案：Confidence-driven FPLD

方案名称：FPLD，Fidelity-Preserving Layer Decomposition。

核心思想：

```text
See-through 初始分层
→ 建立 soft ownership map
→ 高置信可见区域回写原图
→ 隐藏区域单次 inpaint
→ 边界 transition band 融合
→ PSD flatten diff 校验
→ correction layer 兜底
→ 支持按部件局部 regenerate
```

## 5. 系统输出结构

每个语义部件建议输出为 PSD group，而不是单一图层：

```text
topwear/
  visible_original
  hidden_generated
  seam_transition
```

含义：

- `visible_original`：原图中确定属于该部件的可见像素。
- `hidden_generated`：该部件被遮挡或缺失区域的生成补全。
- `seam_transition`：可见区域和生成区域之间的接缝修补。

全局可以额外有：

```text
correction/
  static_diff_fix
```

`correction` 默认开启，用于让 PSD 静态合成尽量接近原图。

## 6. 核心中间数据

### 6.1 Part Layer

每个部件保存：

```json
{
  "part_id": "topwear",
  "bbox": [x1, y1, x2, y2],
  "depth_order": 12,
  "depth_confidence": 0.73,
  "mask": "binary or soft mask",
  "alpha": "soft alpha matte",
  "visible_mask": "high confidence visible pixels",
  "hidden_mask": "occluded or missing pixels",
  "uncertain_mask": "edge, translucent, low-confidence pixels",
  "seed": 42,
  "status": "accepted"
}
```

### 6.2 Soft Ownership Map

这是整个系统最重要的资产。

每个像素不只记录一个 part id，而是记录多个候选归属和置信度：

```text
pixel(x, y):
  candidates:
    topwear: 0.82
    hair: 0.11
    background: 0.07
  alpha: 0.94
  state: visible | hidden | uncertain
```

用途：

- 决定哪些像素可以直接从原图回写。
- 决定哪些区域需要 inpaint。
- 决定哪些边缘要做 transition。
- 帮助计算最终 PSD 和原图的差异来源。

## 7. 初次生成流程

### 7.1 初始分层

调用 See-through：

- 生成语义图层。
- 生成重建图。
- 生成 depth PSD / depth map。
- 得到初始部件 mask 和图层顺序。

See-through 输出不直接作为最终 PSD，而是作为初始提案。

### 7.2 Mask 和 alpha 精修

对每个部件做 mask refinement：

- 语义清晰的大块区域：使用 See-through mask。
- 边缘、发丝、半透明区域：使用 matting 模型或局部 alpha 优化。
- 有明显错误的区域：允许人工或 API 参数 prompt 修正。

建议技术：

- SAM2：交互式或自动 mask refinement。
- ViTMatte / Matte Anything 类模型：细边缘 alpha matte。
- 传统形态学：小孔填补、连通域过滤、边缘扩张/腐蚀。

### 7.3 建立可见、隐藏、不确定区域

对每个部件拆成三类：

```text
visible = 原图可见 + 高置信归属
hidden = 该部件应存在但原图不可见
uncertain = 边缘、半透明、阴影、低置信区域
```

`visible` 用原图回写。  
`hidden` 交给 inpaint。  
`uncertain` 进入 seam/transition 流程。

### 7.4 可见像素回写

对 `visible_original`：

- RGB 直接来自原图。
- alpha 来自 refined alpha。
- 不重画，不扩散，不随机。

这一步保证静态合成的主体部分保真。

### 7.5 隐藏区域生成

对 `hidden_generated`：

- 只生成 hidden mask 内的内容。
- visible 区域作为 locked context。
- 当前部件 mask、邻近边缘、原图风格作为条件。
- 默认只生成一个结果。

可用技术路线：

- 以 See-through 生成图层作为 hidden 草稿。
- 用 BrushNet / PowerPaint / RePaint 类 inpainting 只重绘 hidden 区域。
- 对大块遮挡，LaMa 可作为结构补全 baseline。
- 对完整形状不明确的部件，可引入 amodal completion 思路。

### 7.6 接缝融合

生成区域和原图回写区域之间必须有 transition band：

```text
seam_band = dilate(hidden_mask, r) - erode(hidden_mask, r2)
```

建议半径：

- 小饰品：3-8 px
- 普通服装/头发：8-20 px
- 大块布料/披风：20-40 px

处理方式：

- 色彩匹配：让 hidden 区域颜色统计贴近 visible 区域。
- Laplacian / Poisson blending：修复梯度断裂。
- 局部 diffusion：只重绘 seam band，不碰整层。
- alpha feather：避免硬边。

### 7.7 合成校验

生成 PSD 后 flatten，与原图比较：

```text
diff = original - flatten(psd_without_correction)
```

指标：

- MAE / RMSE / PSNR：像素误差。
- SSIM / LPIPS：感知差异。
- alpha coverage：是否漏部件。
- edge diff：线稿边缘是否断裂。
- part leakage：部件是否跑出 mask。

### 7.8 Correction layer

如果 flatten 和原图仍有局部差异，则生成 correction layer：

```text
correction = original - flatten(base_layers)
```

策略：

- 默认开启，保证静态看起来像原图。
- 可按区域限制，只修可见区域。
- 可降低 opacity，避免过强修正破坏编辑感。
- 用户做动画时可关闭。

## 8. 局部重做流程

默认不生成多个候选。用户不满意时，按部件重做。

### 8.1 API 行为

```text
POST /jobs/{job_id}/parts/{part_id}/regenerate
```

参数：

```json
{
  "mode": "hidden_and_seam",
  "seed": 12345,
  "prompt": "same fabric pattern, continuous golden trim",
  "strength": 0.65
}
```

### 8.2 重做范围

支持三个级别：

- `hidden_only`：只重做隐藏区域。最稳，改动最小。
- `hidden_and_seam`：重做隐藏区域和接缝。默认推荐。
- `full_part`：整个部件重做。破坏最大，作为高级选项。

### 8.3 不动的内容

局部重做时必须保持：

- 其他部件不动。
- 该部件 visible_original 不动。
- depth order 默认不动。
- correction layer 可重新计算。

这样用户可以像 AI 生图抽卡一样局部重做，但系统不用一次性生成多个候选。

## 9. API 服务设计

### 9.1 初次分解

```text
POST /decompose
```

输入：

```json
{
  "image": "upload or workspace path",
  "mode": "balanced",
  "resolution": 1280,
  "seed": 42,
  "generate_psd": true
}
```

输出：

```json
{
  "job_id": "job_20260603_001",
  "status": "completed",
  "psd_path": "workspace/jobs/job_.../result.psd",
  "preview_path": "workspace/jobs/job_.../preview.png",
  "score": {
    "faithfulness": 0.91,
    "editability": 0.78,
    "seam_quality": 0.84
  },
  "parts": [
    {
      "part_id": "topwear",
      "status": "accepted",
      "regeneratable": true
    }
  ]
}
```

### 9.2 查询任务

```text
GET /jobs/{job_id}
```

### 9.3 局部重做

```text
POST /jobs/{job_id}/parts/{part_id}/regenerate
```

### 9.4 接受局部结果

```text
POST /jobs/{job_id}/parts/{part_id}/accept
```

### 9.5 导出 PSD

```text
GET /jobs/{job_id}/psd
```

## 10. 模式设计

### 10.1 faithful-static

优先级：

1. 合成像原图。
2. 可见区域细节保真。
3. 隐藏区域合理即可。

默认开启 correction layer。

适合：

- 修图交付。
- 需要 PSD 默认打开不变图。
- 对静态结果敏感的用户。

### 10.2 balanced

默认推荐模式。

优先级：

1. 可见区域高置信回写。
2. 隐藏区域生成一次。
3. 接缝融合。
4. correction layer 轻度开启。

适合：

- 大多数 API 用户。
- 既要像原图，又要能编辑。

### 10.3 editable-amodal

优先级：

1. 部件完整。
2. 隐藏区域合理。
3. 动画和移动时自然。
4. 静态合成允许轻微偏差。

correction layer 默认保留但关闭。

适合：

- Live2D / 动画。
- 后续 rigging。
- 用户愿意手工修图。

## 11. 技术模块选型

### 11.1 当前必选

- See-through：初始语义分层、透明图层、深度提案。
- PSD 后处理：去冗余 layer mask、组织 group、导出 metadata。
- 原图回写：高置信 visible pixels。
- correction layer：静态保真兜底。

### 11.2 第一阶段增强

- SAM2：mask refinement。
- Matting 模型：alpha 边缘优化。
- 局部 inpaint：hidden only / hidden and seam。
- 自动评分：faithfulness、seam、mask leakage。

### 11.3 第二阶段增强

- Amodal completion：帮助推断完整部件轮廓。
- 多深度模型投票：Marigold + Depth Anything V2。
- 局部 prompt / negative prompt。
- 用户 brush mask 和点选修正。

## 12. 为什么这是最符合需求的方案

### 12.1 不把不确定问题强行一次解决

隐藏区域可以生成，但没有唯一答案。系统默认生成一个合理结果；不满意再按部件重做。这符合 AI 工作流，也控制成本。

### 12.2 不牺牲原图可见细节

用户最先看的不是隐藏区域，而是 PSD 合成后像不像原图。高置信可见区域回写是保真的关键。

### 12.3 不让服务成本爆炸

不默认生成候选池，避免显存、时间、存储成本翻倍。局部重做只在用户需要时触发。

### 12.4 能从当前项目渐进升级

See-through 不需要被重写。我们可以在它输出之后做增强：

1. 先做 diff 评分和 correction layer。
2. 再做 visible pixel 回写。
3. 再做按部件局部 inpaint。
4. 最后引入 SAM/matting/amodal。

## 13. 实施路线

### Phase 0：诊断层

目标：知道差异从哪里来。

- 生成 flatten PSD。
- 对比原图、See-through reconstruction、PSD flatten。
- 输出 diff heatmap。
- 计算 faithfulness score。

### Phase 1：保真兜底

目标：PSD 默认打开接近原图。

- 添加 correction layer。
- 保留 correction 开关。
- 输出评分。

### Phase 2：可见像素回写

目标：减少模型重画导致的细节丢失。

- 根据现有 mask/depth 建立初版 ownership map。
- 高置信 visible 区域回写原图。
- uncertain 区域暂时 feather。

### Phase 3：局部 hidden inpaint

目标：只生成需要补的区域。

- 定义 hidden mask。
- 对单个部件执行 hidden-only inpaint。
- 支持按部件 regenerate。

### Phase 4：mask/matte 精修

目标：优化发丝、半透明、饰品边缘。

- 引入 SAM2 或类似 mask refinement。
- 引入 matting 模型。
- 生成 soft alpha。

### Phase 5：服务化

目标：提供稳定 API。

- job 队列。
- GPU 单任务锁或调度。
- 局部重做接口。
- PSD / preview / metadata 下载。
- 日志和评分可追踪。

## 14. 风险和限制

### 14.1 半透明区域不可完全反解

一个最终像素可能由多层颜色混合得到。单张图无法唯一反推出每层真实颜色。需要 soft ownership、transition 和 correction 共同处理。

### 14.2 隐藏区域质量依赖模型

inpaint 能生成合理结果，但不保证一次满意。因此必须支持局部重做。

### 14.3 Correction layer 会影响编辑感

correction layer 能保证静态保真，但它不是语义部件。动画或移动图层时应允许关闭。

### 14.4 过度回写会导致接缝

不是所有可见像素都应该硬回写。边缘、阴影、半透明区域必须进入 uncertain 流程。

## 15. 推荐默认策略

默认 API 模式使用 `balanced`：

```text
visible high-confidence area: 原图回写
hidden area: 生成一次
uncertain edge: transition band 融合
correction layer: 开启，轻度
regenerate: 用户主动触发，按部件执行
```

默认不生成多个候选。  
默认不重画高置信可见区域。  
默认保留局部重做能力。

## 16. 参考技术

- See-through: Single-image Layer Decomposition for Anime Characters  
  https://arxiv.org/abs/2602.03749
- Segment Anything Model 2  
  https://ai.meta.com/research/sam2/
- ViTMatte  
  https://github.com/hustvl/ViTMatte
- RePaint  
  https://arxiv.org/abs/2201.09865
- BrushNet  
  https://github.com/TencentARC/BrushNet
- PowerPaint  
  https://powerpaint.github.io/
- LaMa  
  https://advimman.github.io/lama-project/
- pix2gestalt  
  https://arxiv.org/abs/2401.14398
- Depth Anything V2  
  https://github.com/DepthAnything/Depth-Anything-V2
- ControlNet  
  https://arxiv.org/abs/2302.05543
- IP-Adapter  
  https://github.com/tencent-ailab/IP-Adapter
- Differential Diffusion  
  https://differential-diffusion.github.io/

## 17. 已落地的稳定收益优化：Layer Order Resolver

当前实现先把遮挡顺序从“单一全局 depth median 排序”升级为“深度基线 + 保守约束求解”。

核心原则：

- 默认仍使用 See-through / Marigold 给出的深度排序，避免推翻模型已有判断。
- 只在证据明确时增加 `below -> above` 约束。
- 约束冲突时保留高优先级证据，低置信约束丢弃并写入报告，不强行重排。
- 每张图输出 `layer_order.json`，记录初始顺序、最终顺序、生效约束和丢弃约束。

默认启用的稳定约束：

- 语义约束：脸在眼白、虹膜、睫毛、眉毛、眼镜、鼻子、嘴、前发下面；眼白在虹膜和睫毛下面；虹膜在睫毛下面；后发在脸、前发、头饰下面。
- 局部重叠深度约束：只有两个图层在同一像素区域都可见，且局部深度中位数差距足够大时，才按局部深度决定前后。深度图必须先统一到 0-1 尺度；对 uint8 depth，`0.035` 阈值约等于 9 个灰度级，避免 1-2 个灰度级的噪声强行改变层序。

暂不默认启用的约束：

- 可见原图颜色证据：保留为实验项。它在理论上可以辅助判断重叠区谁在上方，但比语义和局部深度更容易受生成颜色偶然相似影响；没有充分验证前不进入默认流程。

这项优化属于稳定正向收益，因为它不改变模型生成内容、不扩大 mask、不引入新的随机性，只修正 PSD 装配阶段的图层前后关系。

## 18. 已验证但暂不默认启用：Missing Footwear Salvage

有些图会出现 `footwear` 为空，但鞋/脚的可见像素混在 `legwear`、`bottomwear` 或 `topwear` 里的情况。例子是长袍、裙摆、裤腿遮挡脚部时，模型可能把鞋当作衣物边缘的一部分。

已实现一个保守默认的 `--part_salvage`：

- 只在 `footwear` 为空时触发。
- 默认只尝试从 `legwear` 最底部拆出候选。
- 不生成新内容，只重分配已有像素。
- 输出 `part_salvage.json` 记录是否触发、像素数和原因。

目前它默认启用，但只从 `legwear` 最底端搬运已有像素，且候选必须满足连通块、面积、位置约束；不从 `bottomwear/topwear` 继续扩张，避免把衣摆误拆成鞋。需要关闭时使用 `--no_part_salvage`。

更稳的长期方案应是模型级或交互式局部重做：

- 检测 `footwear` 空层。
- 用下半身 crop 和原图可见上下文做定向 footwear / lower-extremity segmentation。
- 只把高置信可见鞋/脚写入 `footwear.visible_original`。
- 被遮挡部分交给局部 regenerate，而不是从衣摆里硬猜。
