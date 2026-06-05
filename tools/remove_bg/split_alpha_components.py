#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
透明 UI 素材表自动切图。

适用：已经去背景的 PNG 素材表。脚本会根据 alpha 通道寻找组件，
把每个组件裁成单独 PNG，并生成 manifest.json。

比 Segment Anything 更适合这类素材表：
- 不需要模型和显存。
- 不会重新估计边缘，直接保留原 alpha。
- 多个分散 UI 组件都能保留。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def imread_any(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_any(path: Path, image: np.ndarray) -> bool:
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def ensure_rgba(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        a = np.full(img.shape, 255, dtype=np.uint8)
        return np.dstack([bgr, a])
    if img.shape[2] == 3:
        a = np.full(img.shape[:2], 255, dtype=np.uint8)
        return np.dstack([img, a])
    if img.shape[2] == 4:
        return img
    raise ValueError("只支持灰度、RGB/BGR、RGBA/BGRA 图")


def checkerboard(h: int, w: int, cell: int = 24) -> np.ndarray:
    yy, xx = np.indices((h, w))
    c = ((xx // cell + yy // cell) % 2).astype(np.uint8)
    bg = np.where(c[..., None] == 0, 218, 246).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def composite_on_checker(rgba: np.ndarray) -> np.ndarray:
    bgr = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = checkerboard(rgba.shape[0], rgba.shape[1]).astype(np.float32)
    return np.clip(bgr * a + bg * (1.0 - a), 0, 255).astype(np.uint8)


def find_boxes(
    alpha: np.ndarray,
    *,
    threshold: int,
    merge_gap: int,
    min_area: int,
    padding: int,
) -> list[dict[str, int]]:
    mask = (alpha >= threshold).astype(np.uint8)
    if merge_gap > 0:
        k = max(1, merge_gap * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask_for_label = cv2.dilate(mask, kernel, iterations=1)
    else:
        mask_for_label = mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_for_label, connectivity=8)
    h, w = alpha.shape[:2]
    boxes: list[dict[str, int]] = []
    for lab in range(1, n):
        x, y, bw, bh, _area = stats[lab]
        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(w, x + bw + padding)
        y1 = min(h, y + bh + padding)

        crop_alpha = alpha[y0:y1, x0:x1]
        real_area = int(np.count_nonzero(crop_alpha >= threshold))
        if real_area < min_area:
            continue
        boxes.append({"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0), "area": real_area})

    boxes.sort(key=lambda b: (b["y"], b["x"]))
    return boxes


def next_pow2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def place_on_canvas(rgba: np.ndarray, *, pot_canvas: bool, square_pot: bool) -> tuple[np.ndarray, int, int]:
    if not pot_canvas:
        return rgba, 0, 0

    h, w = rgba.shape[:2]
    cw = next_pow2(w)
    ch = next_pow2(h)
    if square_pot:
        s = max(cw, ch)
        cw = ch = s

    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    ox = (cw - w) // 2
    oy = (ch - h) // 2
    canvas[oy : oy + h, ox : ox + w] = rgba
    return canvas, ox, oy


def crop_components(
    in_path: Path,
    out_dir: Path,
    *,
    threshold: int,
    merge_gap: int,
    min_area: int,
    padding: int,
    prefix: str,
    pot_canvas: bool,
    square_pot: bool,
    write_preview: bool,
) -> dict[str, Any]:
    img = imread_any(in_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"读取失败: {in_path}")
    rgba = ensure_rgba(img)
    alpha = rgba[:, :, 3]

    boxes = find_boxes(alpha, threshold=threshold, merge_gap=merge_gap, min_area=min_area, padding=padding)
    out_dir.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    digits = max(3, len(str(len(boxes))))
    for i, box in enumerate(boxes):
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        crop = rgba[y : y + h, x : x + w]
        crop_out, offset_x, offset_y = place_on_canvas(crop, pot_canvas=pot_canvas, square_pot=square_pot)
        name = f"{prefix}_{i:0{digits}d}.png"
        out_path = out_dir / name
        if not imwrite_any(out_path, crop_out):
            raise RuntimeError(f"写入失败: {out_path}")
        items.append(
            {
                "file": name,
                **box,
                "canvas_w": int(crop_out.shape[1]),
                "canvas_h": int(crop_out.shape[0]),
                "offset_x": int(offset_x),
                "offset_y": int(offset_y),
            }
        )

    manifest = {
        "src": str(in_path),
        "count": len(items),
        "threshold": threshold,
        "merge_gap": merge_gap,
        "min_area": min_area,
        "padding": padding,
        "pot_canvas": pot_canvas,
        "square_pot": square_pot,
        "items": items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if write_preview:
        preview = composite_on_checker(rgba)
        for idx, box in enumerate(boxes):
            x, y, w, h = box["x"], box["y"], box["w"], box["h"]
            cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), (40, 80, 255), 2)
            cv2.putText(
                preview,
                str(idx),
                (x + 3, max(12, y + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (40, 80, 255),
                1,
                cv2.LINE_AA,
            )
        imwrite_any(out_dir / "_preview_boxes.png", preview)

    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="输入透明 PNG")
    ap.add_argument("--out-dir", required=True, help="输出目录")
    ap.add_argument("--threshold", type=int, default=16, help="alpha 判定阈值")
    ap.add_argument("--merge-gap", type=int, default=6, help="合并近距离碎片的像素距离")
    ap.add_argument("--min-area", type=int, default=80, help="忽略小碎片的最小 alpha 面积")
    ap.add_argument("--padding", type=int, default=4, help="裁切外扩像素")
    ap.add_argument("--prefix", default="ui", help="输出文件名前缀")
    ap.add_argument("--pot-canvas", action="store_true", help="输出图片扩展到 2 的整数次幂画布")
    ap.add_argument("--square-pot", action="store_true", help="配合 --pot-canvas，把画布扩展成正方形 2 的整数次幂")
    ap.add_argument("--no-preview", action="store_true", help="不生成预览图")
    args = ap.parse_args()

    manifest = crop_components(
        Path(args.inp),
        Path(args.out_dir),
        threshold=args.threshold,
        merge_gap=args.merge_gap,
        min_area=args.min_area,
        padding=args.padding,
        prefix=args.prefix,
        pot_canvas=args.pot_canvas,
        square_pot=args.square_pot,
        write_preview=not args.no_preview,
    )
    print(json.dumps({"out_dir": args.out_dir, "count": manifest["count"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
