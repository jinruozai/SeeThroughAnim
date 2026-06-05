from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from psd_tools import PSDImage
from psd_tools.constants import ChannelID


MASK_CHANNEL_IDS = {
    int(ChannelID.USER_LAYER_MASK),
    int(ChannelID.REAL_USER_LAYER_MASK),
}


@dataclass
class StripResult:
    path: Path
    output: Path
    layer_masks: int = 0
    mask_channels: int = 0


def _replace_channel_lists(record, channel_data) -> tuple[int, bool]:
    kept_info = []
    kept_data = []
    removed = 0

    for info, data in zip(record.channel_info, channel_data):
        if int(info.id) in MASK_CHANNEL_IDS:
            removed += 1
            continue
        kept_info.append(info)
        kept_data.append(data)

    record.channel_info = kept_info
    channel_data[:] = kept_data
    had_mask = record.mask_data is not None
    record.mask_data = None
    return removed, had_mask


def strip_psd_layer_masks(psd_path: Path, output_path: Path | None = None) -> StripResult:
    psd_path = Path(psd_path)
    output_path = Path(output_path) if output_path else psd_path

    psd = PSDImage.open(psd_path)
    layer_info = psd._record.layer_and_mask_information.layer_info
    result = StripResult(path=psd_path, output=output_path)

    if layer_info is None:
        return result

    for record, channel_data in zip(
        layer_info.layer_records,
        layer_info.channel_image_data,
    ):
        removed, had_mask = _replace_channel_lists(record, channel_data)
        result.mask_channels += removed
        result.layer_masks += int(had_mask)

    if output_path == psd_path:
        tmp_path = psd_path.with_name(f"{psd_path.stem}.tmp_nomask{psd_path.suffix}")
        try:
            psd.save(tmp_path)
            os.replace(tmp_path, psd_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    else:
        psd.save(output_path)

    return result


def _iter_psd_paths(paths: list[Path], recursive: bool) -> list[Path]:
    resolved = []
    for path in paths:
        if path.is_dir():
            pattern = "**/*.psd" if recursive else "*.psd"
            resolved.extend(path.glob(pattern))
        else:
            resolved.append(path)
    return [path for path in resolved if path.suffix.lower() == ".psd"]


def _default_output_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_nomask{path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove user layer masks from PSD files while keeping alpha channels.")
    parser.add_argument("paths", nargs="+", type=Path, help="PSD files or directories containing PSD files.")
    parser.add_argument("--recursive", action="store_true", help="Search directories recursively.")
    parser.add_argument("--in-place", action="store_true", help="Overwrite each PSD after stripping masks.")
    parser.add_argument("--output", type=Path, help="Output PSD path. Only valid for one input file.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing --output file.")
    args = parser.parse_args()

    psd_paths = _iter_psd_paths(args.paths, args.recursive)
    if not psd_paths:
        print("No PSD files found.")
        return 1

    if args.output and (args.in_place or len(psd_paths) != 1):
        parser.error("--output can only be used with exactly one input file and without --in-place.")

    for psd_path in psd_paths:
        output_path = psd_path if args.in_place else args.output or _default_output_path(psd_path)
        if output_path.exists() and output_path != psd_path and not args.overwrite:
            raise FileExistsError(f"Output already exists: {output_path}")
        result = strip_psd_layer_masks(psd_path, output_path)
        print(
            f"{result.output}: removed {result.layer_masks} layer masks "
            f"and {result.mask_channels} mask channels"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
