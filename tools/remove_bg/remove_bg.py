#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
去背景（色键/自动背景估计）

适用：背景大体为单色或近似单色，但每张图的背景色可能不同。
实现：从图像四周边缘估计背景色 → Lab 距离生成 alpha → 形态学清理 → 羽化 → 去溢色(despill)。

用法：
  单张：
    python3 tools/remove_bg/remove_bg.py --in input.png --out output.png
  批量：
    python3 tools/remove_bg/remove_bg.py --src res/data/_img --dst res/data/_img_nobg_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple, List, Dict, Any

import cv2
import numpy as np


IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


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


def estimate_bg_bgr(bgr: np.ndarray, bw: int = 12) -> np.ndarray:
    """用边缘像素估计背景色（BGR float32）。"""
    h, w = bgr.shape[:2]
    bw = max(1, min(bw, h // 2, w // 2))
    edge = np.concatenate(
        [
            bgr[:bw, :, :].reshape(-1, 3),
            bgr[h - bw :, :, :].reshape(-1, 3),
            bgr[:, :bw, :].reshape(-1, 3),
            bgr[:, w - bw :, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)

    # k=2 简单 kmeans，取像素最多的中心作为 bg
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compact, labels, centers = cv2.kmeans(edge, 2, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)
    c0 = int(np.sum(labels == 0))
    c1 = int(np.sum(labels == 1))
    return (centers[0] if c0 >= c1 else centers[1]).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _clean_alpha_bin(a_bin: np.ndarray) -> np.ndarray:
    """去碎片、填小洞、并保留主体区域。"""
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(a_bin, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    # 保留最大连通域（避免残留小块）
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + int(np.argmax(areas))
        m = (lab == keep).astype(np.uint8)
    return m


def cutout(
    bgr: np.ndarray,
    bg_bgr: np.ndarray,
    *,
    t0: float = 10.0,
    t1: float = 45.0,
    feather: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 (out_bgr, alpha_uint8)
    - t0/t1: Lab 距离阈值（越大越保守）
    - feather: 羽化像素
    """
    # 用 Lab 空间做距离更稳（对亮度变化不敏感）
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_patch = np.zeros((1, 1, 3), dtype=np.uint8)
    bg_patch[0, 0] = np.clip(bg_bgr, 0, 255).astype(np.uint8)
    bg_lab = cv2.cvtColor(bg_patch, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

    d = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    a = smoothstep(t0, t1, d)  # 0 背景 -> 1 前景

    # 清理 + 羽化
    a_bin = _clean_alpha_bin((a > 0.5).astype(np.uint8))
    if feather > 0:
        dist = cv2.distanceTransform(a_bin, cv2.DIST_L2, 3)
        feather_map = np.clip(dist / max(feather, 0.5), 0.0, 1.0)
        a = np.clip(a * feather_map, 0.0, 1.0)
    else:
        a = np.clip(a, 0.0, 1.0)

    alpha = (a * 255.0).astype(np.uint8)

    # 去溢色/去绿边（despill）
    out = bgr.astype(np.float32)
    bgf = bg_bgr.astype(np.float32)

    # 半透明区域 + 明显的“背景色溢出”也做处理
    b = out[..., 0]
    g = out[..., 1]
    r = out[..., 2]
    maxrb = np.maximum(r, b)
    spill_mask = (a > 0.0) & (a < 0.999) | (g > (maxrb + 10.0))

    if spill_mask.any():
        # 减少背景色通道的影响：out = out - bg*(1-a)*k
        kspill = 1.15
        spill = (1.0 - a) * kspill
        for ch in range(3):
            out[..., ch] = np.where(spill_mask, out[..., ch] - bgf[ch] * spill, out[..., ch])

        # 进一步压制 G，避免绿边
        b = out[..., 0]
        g = out[..., 1]
        r = out[..., 2]
        maxrb = np.maximum(r, b)
        g2 = np.minimum(g, maxrb * 1.03 + 4.0)
        out[..., 1] = np.where(spill_mask, g2, g)
        out = np.clip(out, 0, 255)

    return out.astype(np.uint8), alpha


def process_one(in_path: Path, out_path: Path, *, t0: float, t1: float, bw: int, feather: float) -> None:
    img = imread_any(in_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"failed to read image: {in_path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        src_a = img[:, :, 3].astype(np.float32) / 255.0
    else:
        bgr = img
        src_a = None

    bg = estimate_bg_bgr(bgr, bw=bw)
    out_bgr, alpha = cutout(bgr, bg, t0=t0, t1=t1, feather=feather)
    if src_a is not None:
        alpha = (alpha.astype(np.float32) * src_a).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.dstack([out_bgr, alpha])
    if not imwrite_any(out_path, out):
        raise RuntimeError(f"failed to write image: {out_path}")


def collect_images(root: Path) -> List[Path]:
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help="输入图片路径（单张模式）")
    ap.add_argument("--out", dest="out", help="输出 PNG 路径（单张模式）")
    ap.add_argument("--src", help="源目录（批量模式）")
    ap.add_argument("--dst", help="目标目录（批量模式）")

    ap.add_argument("--t0", type=float, default=10.0, help="背景判定阈值下限（Lab 距离）")
    ap.add_argument("--t1", type=float, default=45.0, help="背景判定阈值上限（Lab 距离）")
    ap.add_argument("--bw", type=int, default=12, help="估计背景色时采样边缘宽度（像素）")
    ap.add_argument("--feather", type=float, default=2.0, help="羽化像素")

    args = ap.parse_args()

    # 校验模式
    single = bool(args.inp or args.out)
    batch = bool(args.src or args.dst)
    if single and batch:
        raise SystemExit("请二选一：单张模式（--in/--out）或批量模式（--src/--dst）")
    if not single and not batch:
        raise SystemExit("请指定 --in/--out 或 --src/--dst")

    if single:
        if not args.inp or not args.out:
            raise SystemExit("单张模式需要同时指定 --in 和 --out")
        in_path = Path(args.inp)
        out_path = Path(args.out)
        process_one(in_path, out_path, t0=args.t0, t1=args.t1, bw=args.bw, feather=args.feather)
        return

    # batch
    if not args.src or not args.dst:
        raise SystemExit("批量模式需要同时指定 --src 和 --dst")
    src = Path(args.src)
    dst = Path(args.dst)
    files = collect_images(src)
    dst.mkdir(parents=True, exist_ok=True)

    done = 0
    failed: List[Dict[str, Any]] = []
    for p in files:
        rel = p.relative_to(src)
        out_path = (dst / rel).with_suffix(".png")
        try:
            process_one(p, out_path, t0=args.t0, t1=args.t1, bw=args.bw, feather=args.feather)
            done += 1
        except Exception as e:
            failed.append({"file": str(rel), "error": str(e)})

    report = {"src": str(src), "dst": str(dst), "total": len(files), "done": done, "failed": failed}
    (dst / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
