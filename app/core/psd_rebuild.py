from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage


@dataclass(frozen=True)
class PsdLayerSource:
    name: str
    path: Path


def rebuild_psd_from_cutouts(
    layers: list[PsdLayerSource],
    *,
    canvas_size: tuple[int, int],
    output_path: Path,
) -> Path:
    if not layers:
        raise ValueError("At least one layer is required to rebuild a PSD.")

    width, height = canvas_size
    psd = PSDImage.new(mode="RGBA", size=(width, height), depth=8)
    for layer in layers:
        image = Image.open(layer.path).convert("RGBA")
        if image.size != canvas_size:
            canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
            canvas.alpha_composite(image, (0, 0))
            image = canvas
        psd.create_pixel_layer(image, name=layer.name, top=0, left=0, opacity=255)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    psd.save(output_path)
    return output_path
