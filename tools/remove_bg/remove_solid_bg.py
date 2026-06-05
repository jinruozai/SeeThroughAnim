#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
纯色色键去背景。

适用：UI 素材表、图标合集、多个分散物体，背景是纯色或近似纯色。

与 remove_bg.py 的区别：
- 不做“保留最大连通域”，避免把分散 UI 组件误删。
- 默认按 #00ff00 色键处理，适合专门生成的绿底素材图。
- 对半透明边缘做简单去绿边，保留所有独立组件。

用法：
  单张：
    python3 tools/remove_bg/remove_solid_bg.py --in input.png --out output.png

  批量：
    python3 tools/remove_bg/remove_solid_bg.py --src input_dir --dst output_dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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


def parse_hex_color(s: str) -> np.ndarray:
    s = s.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) != 6:
        raise ValueError("色键必须是 #RRGGBB，例如 #00ff00")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return np.array([b, g, r], dtype=np.float32)


def estimate_corner_key_bgr(bgr: np.ndarray, bw: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    bw = max(1, min(bw, h // 2, w // 2))
    samples = np.concatenate(
        [
            bgr[:bw, :bw].reshape(-1, 3),
            bgr[:bw, w - bw :].reshape(-1, 3),
            bgr[h - bw :, :bw].reshape(-1, 3),
            bgr[h - bw :, w - bw :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    return np.median(samples, axis=0).astype(np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def color_distance_rgb(bgr: np.ndarray, key_bgr: np.ndarray) -> np.ndarray:
    diff = bgr.astype(np.float32) - key_bgr[None, None, :]
    return np.linalg.norm(diff, axis=2)


def color_distance_lab(bgr: np.ndarray, key_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    patch = np.zeros((1, 1, 3), dtype=np.uint8)
    patch[0, 0] = np.clip(key_bgr, 0, 255).astype(np.uint8)
    key_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    return np.linalg.norm(lab - key_lab[None, None, :], axis=2)


def refine_alpha(alpha: np.ndarray, *, close: int, feather: float) -> np.ndarray:
    """
    只做局部边缘平滑，不删除小组件。
    close 可填 0 关闭；值为 1/2 时只填极小透明孔。
    """
    a = np.clip(alpha, 0.0, 1.0)
    if close > 0:
        k = np.ones((3, 3), np.uint8)
        solid = (a > 0.98).astype(np.uint8)
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k, iterations=close)
        a = np.maximum(a, solid.astype(np.float32))

    if feather > 0:
        a8 = (a * 255.0).astype(np.uint8)
        blur_ksize = max(3, int(round(feather * 2.0)) * 2 + 1)
        blurred = cv2.GaussianBlur(a8, (blur_ksize, blur_ksize), feather)
        edge = (a > 0.0) & (a < 1.0)
        a = np.where(edge, blurred.astype(np.float32) / 255.0, a)
    return np.clip(a, 0.0, 1.0)


def despill_green(bgr: np.ndarray, alpha: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return bgr
    out = bgr.astype(np.float32)
    b = out[..., 0]
    g = out[..., 1]
    r = out[..., 2]
    max_rb = np.maximum(r, b)

    edge = (alpha > 0.0) & (alpha < 0.995)
    green_dominant = g > (max_rb + 4.0)
    mask = edge | green_dominant
    if not np.any(mask):
        return bgr

    target_g = max_rb * 1.02 + 2.0
    out[..., 1] = np.where(mask, g * (1.0 - strength) + target_g * strength, g)
    return np.clip(out, 0, 255).astype(np.uint8)


def green_dominance_alpha(bgr: np.ndarray, *, low: float, high: float) -> np.ndarray:
    """
    绿幕专用透明度。

    许多生成图会把“纯绿背景”画成深浅绿色渐变，离固定 #00ff00 很远。
    这时不应只看颜色距离，还要看绿色是否明显压过红/蓝。
    dominance 越高越像绿幕，alpha 越低。
    """
    f = bgr.astype(np.float32)
    b = f[..., 0]
    g = f[..., 1]
    r = f[..., 2]
    dominance = g - np.maximum(r, b)
    return 1.0 - smoothstep(low, high, dominance)


def remove_solid_bg(
    bgr: np.ndarray,
    *,
    key_bgr: np.ndarray,
    t0: float,
    t1: float,
    space: str,
    feather: float,
    close: int,
    despill: float,
    green_dominance: bool,
    green_low: float,
    green_high: float,
) -> tuple[np.ndarray, np.ndarray]:
    if space == "lab":
        dist = color_distance_lab(bgr, key_bgr)
    elif space == "rgb":
        dist = color_distance_rgb(bgr, key_bgr)
    else:
        raise ValueError("space 只能是 rgb 或 lab")

    alpha = smoothstep(t0, t1, dist)
    if green_dominance:
        alpha = np.minimum(alpha, green_dominance_alpha(bgr, low=green_low, high=green_high))
    alpha = refine_alpha(alpha, close=close, feather=feather)
    out_bgr = despill_green(bgr, alpha, strength=despill)
    return out_bgr, (alpha * 255.0).astype(np.uint8)


def process_one(
    in_path: Path,
    out_path: Path,
    *,
    key: str,
    auto_key: bool,
    corner_bw: int,
    t0: float,
    t1: float,
    space: str,
    feather: float,
    close: int,
    despill: float,
    green_dominance: bool,
    green_low: float,
    green_high: float,
) -> None:
    img = imread_any(in_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"failed to read image: {in_path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    src_alpha = None
    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        src_alpha = img[:, :, 3].astype(np.float32) / 255.0
    else:
        bgr = img

    key_bgr = estimate_corner_key_bgr(bgr, corner_bw) if auto_key else parse_hex_color(key)
    out_bgr, alpha = remove_solid_bg(
        bgr,
        key_bgr=key_bgr,
        t0=t0,
        t1=t1,
        space=space,
        feather=feather,
        close=close,
        despill=despill,
        green_dominance=green_dominance,
        green_low=green_low,
        green_high=green_high,
    )
    if src_alpha is not None:
        alpha = (alpha.astype(np.float32) * src_alpha).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not imwrite_any(out_path, np.dstack([out_bgr, alpha])):
        raise RuntimeError(f"failed to write image: {out_path}")


def collect_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", help="输入图片路径（单张模式）")
    ap.add_argument("--out", dest="out", help="输出 PNG 路径（单张模式）")
    ap.add_argument("--src", help="源目录（批量模式）")
    ap.add_argument("--dst", help="目标目录（批量模式）")
    ap.add_argument("--key", default="#00ff00", help="色键，默认 #00ff00")
    ap.add_argument("--auto-key", action="store_true", help="从四角自动估计背景色")
    ap.add_argument("--corner-bw", type=int, default=24, help="auto-key 四角采样宽度")
    ap.add_argument("--t0", type=float, default=18.0, help="全透明阈值，RGB/Lab 距离")
    ap.add_argument("--t1", type=float, default=85.0, help="全不透明阈值，RGB/Lab 距离")
    ap.add_argument("--space", choices=["rgb", "lab"], default="rgb", help="距离空间，纯绿推荐 rgb")
    ap.add_argument("--feather", type=float, default=0.6, help="边缘羽化，0 可关闭")
    ap.add_argument("--close", type=int, default=0, help="填极小孔洞次数；UI 表默认 0")
    ap.add_argument("--despill", type=float, default=0.75, help="去绿边强度 0..1")
    ap.add_argument("--no-green-dominance", action="store_true", help="关闭绿幕主导色判定")
    ap.add_argument("--green-low", type=float, default=12.0, help="绿色主导判定下限")
    ap.add_argument("--green-high", type=float, default=45.0, help="绿色主导判定上限")
    args = ap.parse_args()

    single = bool(args.inp or args.out)
    batch = bool(args.src or args.dst)
    if single and batch:
        raise SystemExit("请二选一：单张模式（--in/--out）或批量模式（--src/--dst）")
    if not single and not batch:
        raise SystemExit("请指定 --in/--out 或 --src/--dst")

    kwargs = dict(
        key=args.key,
        auto_key=args.auto_key,
        corner_bw=args.corner_bw,
        t0=args.t0,
        t1=args.t1,
        space=args.space,
        feather=args.feather,
        close=args.close,
        despill=args.despill,
        green_dominance=not args.no_green_dominance,
        green_low=args.green_low,
        green_high=args.green_high,
    )

    if single:
        if not args.inp or not args.out:
            raise SystemExit("单张模式需要同时指定 --in 和 --out")
        process_one(Path(args.inp), Path(args.out), **kwargs)
        return

    if not args.src or not args.dst:
        raise SystemExit("批量模式需要同时指定 --src 和 --dst")

    src = Path(args.src)
    dst = Path(args.dst)
    files = collect_images(src)
    done = 0
    failed: list[dict[str, Any]] = []
    for p in files:
        rel = p.relative_to(src)
        out_path = (dst / rel).with_suffix(".png")
        try:
            process_one(p, out_path, **kwargs)
            done += 1
        except Exception as e:
            failed.append({"file": str(rel), "error": str(e)})

    dst.mkdir(parents=True, exist_ok=True)
    report = {"src": str(src), "dst": str(dst), "total": len(files), "done": done, "failed": failed}
    (dst / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
