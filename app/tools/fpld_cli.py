from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from app.core.fidelity import backfill_visible_pixels, enhance_psd_fidelity, infer_see_through_source
from app.core.jobs import create_job_dir, write_json
from app.core.paths import project_path


def _resolve_source(psd_path: Path, source_arg: str | None) -> Path:
    if source_arg:
        return project_path(source_arg)
    inferred = infer_see_through_source(psd_path)
    if inferred:
        return inferred
    raise FileNotFoundError(
        "No source image was provided and src_img.png could not be inferred "
        f"from {psd_path.parent}."
    )


def _enhance_psd(args: argparse.Namespace) -> int:
    psd_path = project_path(args.psd)
    source_path = _resolve_source(psd_path, args.source)

    job_dir = project_path(args.job_dir) if args.job_dir else create_job_dir("fpld", psd_path.stem)
    output_path = project_path(args.output) if args.output else job_dir / psd_path.name
    work_dir = job_dir / "diagnostics"

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}")

    if psd_path.resolve() != output_path.resolve():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(psd_path, output_path)
        input_for_enhance = output_path
    else:
        input_for_enhance = psd_path

    result = enhance_psd_fidelity(
        psd_path=input_for_enhance,
        source_path=source_path,
        output_path=output_path,
        work_dir=work_dir,
        scope=args.scope,
        threshold=args.threshold,
        opacity=args.opacity,
    )

    metadata = {
        "job_type": "fpld_enhance_psd",
        "source": str(source_path),
        "input_psd": str(psd_path),
        "output_psd": str(output_path),
        "diagnostics": str(work_dir),
        "report": result.to_dict(),
    }
    write_json(job_dir / "job.json", metadata)

    before = result.before
    after = result.after
    print(f"job_dir={job_dir}")
    print(f"output_psd={output_path}")
    print(f"correction_pixels={result.correction_pixels}")
    print(
        "before: "
        f"mae={before.mae_rgb:.3f}, changed={before.changed_ratio:.3%}, "
        f"max={before.max_rgb_diff}"
    )
    if after:
        print(
            "after:  "
            f"mae={after.mae_rgb:.3f}, changed={after.changed_ratio:.3%}, "
            f"max={after.max_rgb_diff}"
        )
    return 0


def _backfill_visible(args: argparse.Namespace) -> int:
    psd_path = project_path(args.psd)
    source_path = _resolve_source(psd_path, args.source)

    job_dir = project_path(args.job_dir) if args.job_dir else create_job_dir("backfill", psd_path.stem)
    output_path = project_path(args.output) if args.output else job_dir / psd_path.name
    work_dir = job_dir / "diagnostics"

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}")

    if psd_path.resolve() != output_path.resolve():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(psd_path, output_path)
        input_for_backfill = output_path
    else:
        input_for_backfill = psd_path

    result = backfill_visible_pixels(
        psd_path=input_for_backfill,
        source_path=source_path,
        output_path=output_path,
        work_dir=work_dir,
        alpha_threshold=args.alpha_threshold,
        source_alpha_threshold=args.source_alpha_threshold,
    )

    metadata = {
        "job_type": "fpld_backfill_visible",
        "source": str(source_path),
        "input_psd": str(psd_path),
        "output_psd": str(output_path),
        "diagnostics": str(work_dir),
        "report": result.to_dict(),
    }
    write_json(job_dir / "job.json", metadata)

    print(f"job_dir={job_dir}")
    print(f"output_psd={output_path}")
    print(f"backfilled_pixels={result.backfilled_pixels}")
    print(
        "before: "
        f"mae={result.before.mae_rgb:.3f}, changed={result.before.changed_ratio:.3%}, "
        f"max={result.before.max_rgb_diff}"
    )
    print(
        "after:  "
        f"mae={result.after.mae_rgb:.3f}, changed={result.after.changed_ratio:.3%}, "
        f"max={result.after.max_rgb_diff}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fidelity-preserving layer decomposition helpers.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    enhance = subparsers.add_parser("enhance-psd", help="Add a static correction layer to an existing PSD.")
    enhance.add_argument("--psd", required=True, help="Input PSD path.")
    enhance.add_argument("--source", help="Source image path. Defaults to sibling <stem>/src_img.png.")
    enhance.add_argument("--output", help="Output PSD path. Defaults to a new workspace/jobs directory.")
    enhance.add_argument("--job-dir", help="Directory for diagnostics and metadata.")
    enhance.add_argument("--scope", choices=["psd-alpha", "source-alpha", "union-alpha", "all"], default="psd-alpha")
    enhance.add_argument("--threshold", type=int, default=6, help="RGB/alpha diff threshold for correction pixels.")
    enhance.add_argument("--opacity", type=int, default=255, choices=range(0, 256), metavar="[0-255]")
    enhance.add_argument("--overwrite", action="store_true")
    enhance.set_defaults(func=_enhance_psd)

    backfill = subparsers.add_parser(
        "backfill-visible",
        help="Write high-confidence visible source pixels back into their owning PSD layers.",
    )
    backfill.add_argument("--psd", required=True, help="Input PSD path.")
    backfill.add_argument("--source", help="Source image path. Defaults to sibling <stem>/src_img.png.")
    backfill.add_argument("--output", help="Output PSD path. Defaults to a new workspace/jobs directory.")
    backfill.add_argument("--job-dir", help="Directory for diagnostics and metadata.")
    backfill.add_argument("--alpha-threshold", type=int, default=24)
    backfill.add_argument("--source-alpha-threshold", type=int, default=8)
    backfill.add_argument("--overwrite", action="store_true")
    backfill.set_defaults(func=_backfill_visible)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
