from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from app.core.background import preprocess_green_background
from app.core.fidelity import backfill_visible_pixels, enhance_psd_fidelity
from strip_psd_layer_masks import strip_psd_layer_masks


PROJECT_HOME = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = PROJECT_HOME / "upstream" / "see-through"
DEFAULT_SAVE_DIR = PROJECT_HOME / "workspace" / "outputs"


def _project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_HOME / path


def _upstream_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return UPSTREAM_DIR / path


def _get_option(argv: list[str], name: str) -> str | None:
    prefix = f"{name}="
    value = None
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            value = argv[index + 1]
        if arg.startswith(prefix):
            value = arg.split("=", 1)[1]
    return value


def _set_option(argv: list[str], name: str, value: str | Path) -> list[str]:
    value = str(value)
    prefix = f"{name}="
    rewritten: list[str] = []
    replaced = False
    skip_next = False

    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == name:
            rewritten.extend([name, value])
            replaced = True
            skip_next = True
        elif arg.startswith(prefix):
            rewritten.append(f"{name}={value}")
            replaced = True
        else:
            rewritten.append(arg)

    if not replaced:
        rewritten.extend([name, value])
    return rewritten


def _resolve_existing_project_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)

    candidate = PROJECT_HOME / path
    if candidate.exists():
        return str(candidate)
    return value


def _parse_passthrough_args(argv: list[str]):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--srcp", default="assets/test_image.png")
    parser.add_argument("--save_dir", default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--save_to_psd", action="store_true")
    return parser.parse_known_args(argv)[0]


def _source_for_psd(save_dir: Path, psd_path: Path, srcp: str) -> Path | None:
    see_through_source = save_dir / psd_path.stem / "src_img.png"
    if see_through_source.exists():
        return see_through_source

    src_path = Path(srcp)
    if src_path.is_file():
        return src_path
    if src_path.is_dir():
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            candidate = src_path / f"{psd_path.stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def _normalize_passthrough(argv: list[str]) -> list[str]:
    normalized = list(argv)

    srcp = _get_option(normalized, "--srcp")
    if srcp:
        normalized = _set_option(normalized, "--srcp", _project_path(srcp))

    save_dir = _get_option(normalized, "--save_dir")
    normalized = _set_option(normalized, "--save_dir", _project_path(save_dir) if save_dir else DEFAULT_SAVE_DIR)

    for name in ("--repo_id_layerdiff", "--repo_id_depth", "--vae_ckpt", "--unet_ckpt"):
        value = _get_option(normalized, name)
        if value:
            normalized = _set_option(normalized, name, _resolve_existing_project_path(value))

    return normalized


def _new_psd_files(save_dir: Path, started_at: float) -> list[Path]:
    if not save_dir.exists():
        return []

    # PSDs are written directly under --save_dir by the upstream inference scripts.
    slack_seconds = 2.0
    return sorted(
        path
        for path in save_dir.glob("*.psd")
        if path.stat().st_mtime >= started_at - slack_seconds
    )


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--script", required=True, help="Inference script path, relative to the upstream source directory.")
    parser.add_argument("--preprocess_background", choices=["none", "auto", "green"], default="auto")
    parser.add_argument("--remove_bg_t0", type=float, default=24.0)
    parser.add_argument("--remove_bg_t1", type=float, default=95.0)
    parser.add_argument("--remove_bg_feather", type=float, default=0.8)
    parser.add_argument("--remove_bg_despill", type=float, default=0.75)
    parser.add_argument("--fidelity_correction", action="store_true", default=False)
    parser.add_argument("--no_visible_backfill", action="store_false", dest="visible_backfill", default=True)
    parser.add_argument("--backfill_alpha_threshold", type=int, default=24)
    parser.add_argument("--backfill_source_alpha_threshold", type=int, default=8)
    parser.add_argument("--correction_scope", choices=["psd-alpha", "source-alpha", "union-alpha", "all"], default="psd-alpha")
    parser.add_argument("--correction_threshold", type=int, default=6)
    parser.add_argument("--correction_opacity", type=int, default=255)
    args, passthrough = parser.parse_known_args()
    passthrough = _normalize_passthrough(passthrough)
    upstream_args = _parse_passthrough_args(passthrough)

    script_path = _upstream_path(args.script)
    save_dir = _project_path(upstream_args.save_dir)

    source_path = _project_path(upstream_args.srcp)
    if source_path.is_file():
        preprocess_dir = save_dir / "_preprocessed"
        try:
            preprocess = preprocess_green_background(
                source_path,
                preprocess_dir,
                mode=args.preprocess_background,
                t0=args.remove_bg_t0,
                t1=args.remove_bg_t1,
                feather=args.remove_bg_feather,
                despill=args.remove_bg_despill,
            )
        except Exception as exc:
            print(f"Background preprocessing failed: {exc}")
            return 1

        if args.preprocess_background != "none":
            preprocess_dir.mkdir(parents=True, exist_ok=True)
            report_path = preprocess_dir / f"{source_path.stem}_background.json"
            report_path.write_text(json.dumps(preprocess.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        if preprocess.applied and preprocess.output_path:
            print(f"Background preprocessing: {preprocess.reason}")
            print(f"  Input: {preprocess.input_path}")
            print(f"  Output: {preprocess.output_path}")
            passthrough = _set_option(passthrough, "--srcp", preprocess.output_path)
            upstream_args = _parse_passthrough_args(passthrough)
        elif args.preprocess_background != "none":
            print(f"Background preprocessing: skipped ({preprocess.reason})")
    elif args.preprocess_background != "none":
        print(f"Background preprocessing: skipped, source image not found: {source_path}")

    started_at = time.time()
    completed = subprocess.run([sys.executable, str(script_path), *passthrough], cwd=UPSTREAM_DIR)
    if completed.returncode != 0:
        return completed.returncode

    if not upstream_args.save_to_psd:
        return 0

    psd_files = _new_psd_files(save_dir, started_at)
    if not psd_files:
        print(f"No new PSD files found under {save_dir}; nothing to strip.")
        return 0

    print("\nStripping redundant PSD layer masks...")
    for psd_path in psd_files:
        result = strip_psd_layer_masks(psd_path, psd_path)
        print(
            f"  {psd_path.name}: removed {result.layer_masks} layer masks "
            f"and {result.mask_channels} mask channels"
        )

    if args.visible_backfill:
        print("\nBackfilling high-confidence visible pixels into PSD layers...")
        for psd_path in psd_files:
            if psd_path.name.endswith("_depth.psd"):
                continue
            source_path = _source_for_psd(save_dir, psd_path, upstream_args.srcp)
            if source_path is None:
                print(f"  {psd_path.name}: skipped, source image not found")
                continue
            work_dir = save_dir / psd_path.stem / "backfill"
            try:
                backfill = backfill_visible_pixels(
                    psd_path=psd_path,
                    source_path=source_path,
                    output_path=psd_path,
                    work_dir=work_dir,
                    alpha_threshold=args.backfill_alpha_threshold,
                    source_alpha_threshold=args.backfill_source_alpha_threshold,
                )
                print(
                    f"  {psd_path.name}: mae {backfill.before.mae_rgb:.3f} -> "
                    f"{backfill.after.mae_rgb:.3f}, "
                    f"backfilled pixels={backfill.backfilled_pixels}"
                )
            except Exception as exc:
                print(f"  {psd_path.name}: visible backfill failed: {exc}")

    if args.fidelity_correction:
        print("\nApplying foreground fidelity correction...")
        for psd_path in psd_files:
            if psd_path.name.endswith("_depth.psd"):
                continue
            source_path = _source_for_psd(save_dir, psd_path, upstream_args.srcp)
            if source_path is None:
                print(f"  {psd_path.name}: skipped, source image not found")
                continue
            work_dir = save_dir / psd_path.stem / "fidelity"
            try:
                correction = enhance_psd_fidelity(
                    psd_path=psd_path,
                    source_path=source_path,
                    output_path=psd_path,
                    work_dir=work_dir,
                    scope=args.correction_scope,
                    threshold=args.correction_threshold,
                    opacity=args.correction_opacity,
                )
                print(
                    f"  {psd_path.name}: mae {correction.before.mae_rgb:.3f} -> "
                    f"{correction.after.mae_rgb if correction.after else 0.0:.3f}, "
                    f"correction pixels={correction.correction_pixels}"
                )
            except Exception as exc:
                print(f"  {psd_path.name}: fidelity correction failed: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
