# 去背景工具

本目录提供两种去背景脚本：

- `remove_bg.py`：适合单个角色、建筑、物体图。会自动估计背景并清理碎片，包含“保留最大连通域”的逻辑。
- `remove_solid_bg.py`：适合 UI 素材表、图标合集、多个分散组件。要求背景是纯色或接近纯色，默认纯绿 `#00ff00`，不会删除分散组件。

如果一张图里有很多互不相连的 UI 元素，优先用 `remove_solid_bg.py`。

---

## 1. UI 素材表 / 纯绿背景去背景

```bash
python3 tools/remove_bg/remove_solid_bg.py \
  --in "input_green.png" \
  --out "output.png"
```

批量：

```bash
python3 tools/remove_bg/remove_solid_bg.py \
  --src "input_dir" \
  --dst "output_dir"
```

常用参数：

- `--key "#00ff00"`：指定背景色，默认纯绿。
- `--auto-key`：从四角自动估计背景色。
- `--t0/--t1`：透明度阈值。纯绿 UI 图默认 `18/85` 通常比较稳。
- `--space rgb|lab`：纯绿推荐 `rgb`，复杂光照背景可试 `lab`。
- `--feather`：边缘羽化。UI 素材建议 `0.4~1.0`。
- `--despill`：去绿边强度，默认 `0.75`。
- 默认启用“绿色主导判定”，即使生成图把纯绿画成深浅绿色渐变，也会尽量当背景去掉。
- `--no-green-dominance`：关闭绿色主导判定，仅按色键距离去除。

示例：

```bash
python3 tools/remove_bg/remove_solid_bg.py \
  --in "doc/img/ui/yinya_ui_asset_sheet_green.png" \
  --out "doc/img/ui/yinya_ui_asset_sheet_green_solid_nobg.png" \
  --auto-key --t0 24 --t1 95 --feather 0.6 --despill 0.75
```

---

## 2. 透明 UI 素材表自动切图

先用 `remove_solid_bg.py` 得到透明 PNG，再按 alpha 自动裁成单图：

```bash
python3 tools/remove_bg/split_alpha_components.py \
  --in "doc/img/ui/yinya_ui_asset_sheet_green_solid_nobg.png" \
  --out-dir "doc/img/ui/yinya_ui_asset_sheet_parts" \
  --merge-gap 0 --padding 6 --min-area 160 --pot-canvas
```

输出：

- `ui_000.png`、`ui_001.png` ...：每个组件的透明 PNG。
- `manifest.json`：每个组件在原图里的坐标和尺寸。
- `_preview_boxes.png`：带编号框的预览图。

参数建议：

- `--merge-gap`：合并相邻碎片。UI 挂饰、阴影、边框容易分开时调大，如 `8~12`。
- `--min-area`：过滤小噪点。误切小碎片太多时调大。
- `--padding`：裁切外扩，避免边缘太紧。
- `--pot-canvas`：每个输出图扩展到 2 的整数次幂画布，透明居中。
- `--square-pot`：配合 `--pot-canvas` 输出正方形 2 次幂画布。

UI 素材表如果出现“多个元素被切到一张图里”，优先把 `--merge-gap` 降到 `0`。  
如果挂件或阴影被切散，再对那类图单独用更大的 `--merge-gap` 跑一版。

---

## 3. 单个主体 / 自动背景估计

特点：
- **每张图背景色可不同**：会从图片四周边缘自动估计背景色。
- **边缘更干净**：包含形态学清理、2px 羽化、以及简单 despill（去溢色/去绿边）。
- **不依赖 Pillow**：仅用 OpenCV + NumPy，避免 Pillow 环境问题。

## 依赖

```bash
python3 -m pip install -r tools/remove_bg/requirements.txt --break-system-packages
```

## 用法：`remove_bg.py`

### 1) 单张

```bash
python3 tools/remove_bg/remove_bg.py --in "input.png" --out "output.png"
```

### 2) 批量（保留目录结构）

```bash
python3 tools/remove_bg/remove_bg.py --src "res/data/_img" --dst "res/data/_img_nobg_v2"
```

会把 `src` 下所有 `png/jpg/jpeg/webp` 处理后输出到 `dst`，统一输出为 `.png`（带 alpha）。

## 参数（可选）

- `--t0/--t1`：背景判定阈值（Lab 空间距离），越大越“保守”（更少抠掉前景），默认 `10/45`。
- `--bw`：用于估计背景色的边缘宽度（像素），默认 `12`。
- `--feather`：羽化像素，默认 `2`。

示例（更激进地去背景）：

```bash
python3 tools/remove_bg/remove_bg.py --src "res/data/_img" --dst "res/data/_img_nobg_v2" --t0 8 --t1 38
```

## 输出

批量模式会在目标目录下生成 `_report.json`，记录处理数量与失败文件列表。
