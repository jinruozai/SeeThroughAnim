from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from app.core.paths import PROJECT_HOME


BackgroundMode = Literal["none", "auto", "green"]


@dataclass
class GreenScreenAnalysis:
    path: str
    likely_green_screen: bool
    green_corner_ratio: float
    median_rgb: tuple[int, int, int]
    transparent_ratio: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BackgroundPreprocessResult:
    input_path: str
    output_path: str | None
    mode: BackgroundMode
    applied: bool
    reason: str
    analysis: GreenScreenAnalysis

    def to_dict(self) -> dict:
        data = asdict(self)
        data["analysis"] = self.analysis.to_dict()
        return data


def _corner_samples(rgba: np.ndarray, width: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    width = max(1, min(width, h // 2, w // 2))
    return np.concatenate(
        [
            rgba[:width, :width],
            rgba[:width, w - width :],
            rgba[h - width :, :width],
            rgba[h - width :, w - width :],
        ],
        axis=0,
    ).reshape(-1, 4)


def analyze_green_screen(path: Path, *, corner_width: int = 32) -> GreenScreenAnalysis:
    rgba = np.array(Image.open(path).convert("RGBA"))
    alpha = rgba[..., 3]
    transparent_ratio = float(np.mean(alpha < 250))

    corners = _corner_samples(rgba, corner_width)
    visible = corners[:, 3] >= 250
    if np.any(visible):
        rgb = corners[visible, :3].astype(np.float32)
    else:
        rgb = corners[:, :3].astype(np.float32)

    median = np.median(rgb, axis=0)
    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]
    dominance = g - np.maximum(r, b)
    green_pixels = (g >= 120.0) & (dominance >= 35.0)
    green_ratio = float(np.mean(green_pixels)) if green_pixels.size else 0.0
    median_dominance = float(median[1] - max(median[0], median[2]))

    if transparent_ratio > 0.02:
        likely = False
        reason = "source already has useful transparency"
    elif green_ratio >= 0.55 and median_dominance >= 30.0 and median[1] >= 120.0:
        likely = True
        reason = "opaque image with green-dominant corners"
    else:
        likely = False
        reason = "corners are not confidently green screen"

    return GreenScreenAnalysis(
        path=str(path),
        likely_green_screen=likely,
        green_corner_ratio=green_ratio,
        median_rgb=(int(round(median[0])), int(round(median[1])), int(round(median[2]))),
        transparent_ratio=transparent_ratio,
        reason=reason,
    )


@lru_cache(maxsize=1)
def _remove_solid_bg_module():
    module_path = PROJECT_HOME / "tools" / "remove_bg" / "remove_solid_bg.py"
    spec = importlib.util.spec_from_file_location("local_remove_solid_bg", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load remove_solid_bg module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preprocess_green_background(
    source_path: Path,
    output_dir: Path,
    *,
    mode: BackgroundMode = "auto",
    output_path: Path | None = None,
    corner_width: int = 32,
    t0: float = 24.0,
    t1: float = 95.0,
    feather: float = 0.8,
    despill: float = 0.75,
) -> BackgroundPreprocessResult:
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    analysis = analyze_green_screen(source_path, corner_width=corner_width)

    if mode == "none":
        return BackgroundPreprocessResult(
            input_path=str(source_path),
            output_path=None,
            mode=mode,
            applied=False,
            reason="background preprocessing disabled",
            analysis=analysis,
        )

    should_apply = mode == "green" or analysis.likely_green_screen
    if not should_apply:
        return BackgroundPreprocessResult(
            input_path=str(source_path),
            output_path=None,
            mode=mode,
            applied=False,
            reason=analysis.reason,
            analysis=analysis,
        )

    output_path = output_path or (output_dir / source_path.with_suffix(".png").name)
    output_path = Path(output_path)
    if source_path.resolve() == output_path.resolve():
        raise ValueError("background preprocessing output must differ from source_path")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    module = _remove_solid_bg_module()
    module.process_one(
        source_path,
        output_path,
        key="#00ff00",
        auto_key=True,
        corner_bw=corner_width,
        t0=t0,
        t1=t1,
        space="rgb",
        feather=feather,
        close=0,
        despill=despill,
        green_dominance=True,
        green_low=12.0,
        green_high=45.0,
    )

    return BackgroundPreprocessResult(
        input_path=str(source_path),
        output_path=str(output_path),
        mode=mode,
        applied=True,
        reason="green background removed",
        analysis=analysis,
    )
