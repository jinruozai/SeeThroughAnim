from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from app.client import SeeThroughClient


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _client(args: argparse.Namespace) -> SeeThroughClient:
    return SeeThroughClient(args.base_url, api_key=args.api_key, timeout=args.timeout)


def _common_quick_fields(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "profile": args.profile,
        "remove_background": args.remove_background,
        "resolution": args.resolution,
        "resolution_depth": args.resolution_depth,
        "steps": args.steps,
        "seed": args.seed,
        "experimental_part_salvage": args.experimental_part_salvage,
    }


def cmd_health(args: argparse.Namespace) -> int:
    _print_json(_client(args).health())
    return 0


def cmd_job(args: argparse.Namespace) -> int:
    _print_json(_client(args).get_job(args.job_id))
    return 0


def cmd_parts(args: argparse.Namespace) -> int:
    payload = _client(args).list_parts(
        job_id=args.job_id,
        status=args.status,
        type=args.job_type,
        part_id=args.part_id,
        tag=args.tag,
        name=args.name,
        q=args.q,
        visible=args.visible,
        limit=args.limit,
        offset=args.offset,
    )
    _print_json(payload)
    return 0


def cmd_masks(args: argparse.Namespace) -> int:
    payload = _client(args).list_masks(
        job_id=args.job_id,
        status=args.status,
        type=args.job_type,
        part_id=args.part_id,
        tag=args.tag,
        name=args.name,
        q=args.q,
        visible=args.visible,
        has_depth=args.has_depth,
        limit=args.limit,
        offset=args.offset,
    )
    _print_json(payload)
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    output = _client(args).download(args.url, args.output)
    _print_json({"output": str(output)})
    return 0


def cmd_quick_psd(args: argparse.Namespace) -> int:
    client = _client(args)
    response = client.quick_psd(args.image, **_common_quick_fields(args))
    job_id = response["data"]["job_id"]
    job = client.wait_job(job_id, timeout_s=args.wait_timeout, interval_s=args.poll_interval)
    result = {"job": job, "output": None}
    if job.get("status") == "succeeded" and args.output:
        output = client.download(f"/v1/jobs/{job_id}/psd", args.output)
        result["output"] = str(output)
    _print_json(result)
    return 0 if job.get("status") == "succeeded" else 1


def cmd_quick_package(args: argparse.Namespace) -> int:
    client = _client(args)
    fields = {
        **_common_quick_fields(args),
        "wait_timeout_s": args.wait_timeout,
        "format": args.format,
        "filename": Path(args.output).name if args.output else args.filename,
    }
    response = client.quick_package(args.image, **fields)
    data = response["data"]
    if data.get("download_url") and args.output:
        output = client.download(str(data["download_url"]), args.output)
        data["output"] = str(output)
    _print_json(response)
    return 0 if data.get("status") == "succeeded" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SeeThrough API client.")
    parser.add_argument("--base-url", default=os.environ.get("SEETHROUGH_API_URL", "http://127.0.0.1:7860"))
    parser.add_argument("--api-key", default=os.environ.get("SEETHROUGH_API_KEY"))
    parser.add_argument("--timeout", type=float, default=930.0)
    subparsers = parser.add_subparsers(dest="command", required=True)

    health = subparsers.add_parser("health", help="Check API health.")
    health.set_defaults(func=cmd_health)

    job = subparsers.add_parser("job", help="Get one job.")
    job.add_argument("job_id")
    job.set_defaults(func=cmd_job)

    parts = subparsers.add_parser("parts", help="List semantic parts across jobs.")
    parts.add_argument("--job-id")
    parts.add_argument("--status")
    parts.add_argument("--type", dest="job_type")
    parts.add_argument("--part-id")
    parts.add_argument("--tag")
    parts.add_argument("--name")
    parts.add_argument("--q")
    parts.add_argument("--visible", action=argparse.BooleanOptionalAction, default=None)
    parts.add_argument("--limit", type=int, default=50)
    parts.add_argument("--offset", type=int, default=0)
    parts.set_defaults(func=cmd_parts)

    masks = subparsers.add_parser("masks", help="List semantic masks across jobs.")
    masks.add_argument("--job-id")
    masks.add_argument("--status")
    masks.add_argument("--type", dest="job_type")
    masks.add_argument("--part-id")
    masks.add_argument("--tag")
    masks.add_argument("--name")
    masks.add_argument("--q")
    masks.add_argument("--visible", action=argparse.BooleanOptionalAction, default=None)
    masks.add_argument("--has-depth", action=argparse.BooleanOptionalAction, default=None)
    masks.add_argument("--limit", type=int, default=50)
    masks.add_argument("--offset", type=int, default=0)
    masks.set_defaults(func=cmd_masks)

    download = subparsers.add_parser("download", help="Download a relative or absolute API URL.")
    download.add_argument("url")
    download.add_argument("output")
    download.set_defaults(func=cmd_download)

    quick_psd = subparsers.add_parser("quick-psd", help="Upload an image, wait, and download PSD.")
    _add_quick_args(quick_psd)
    quick_psd.add_argument("--output", default="result.psd")
    quick_psd.set_defaults(func=cmd_quick_psd)

    quick_package = subparsers.add_parser("quick-package", help="Upload an image and download a package zip.")
    _add_quick_args(quick_package)
    quick_package.add_argument("--format", default="package_zip", choices=["package_zip", "masks_zip", "layer_pngs_zip", "diagnostics_zip"])
    quick_package.add_argument("--filename", default="quick_package.zip")
    quick_package.add_argument("--output", default="result.zip")
    quick_package.set_defaults(func=cmd_quick_package)

    return parser


def _add_quick_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("image")
    parser.add_argument("--profile", default="balanced")
    parser.add_argument("--remove-background", default="auto")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--resolution-depth", type=int, default=720)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experimental-part-salvage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wait-timeout", type=float, default=900.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
