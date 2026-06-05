from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_HOME = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_HOME / "workspace" / "inputs"
DEFAULT_OUTPUTS_DIR = PROJECT_HOME / "workspace" / "outputs"
LOGS_DIR = PROJECT_HOME / "logs"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_HOME / path


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_images(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def load_inference_stats(output_dir: Path, stem: str) -> dict | None:
    stats_path = output_dir / stem / "stats.json"
    if not stats_path.exists():
        return None
    return json.loads(stats_path.read_text(encoding="utf-8"))


def find_psd(output_dir: Path, stem: str) -> Path | None:
    psd_path = output_dir / f"{stem}.psd"
    return psd_path if psd_path.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local SeeThrough inference for all images in a directory.")
    parser.add_argument("--input_dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output_dir")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--resolution_depth", type=int, default=720)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--no_group_offload", action="store_true", default=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    input_dir = project_path(args.input_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_path(args.output_dir) if args.output_dir else DEFAULT_OUTPUTS_DIR / f"batch_{timestamp}"
    batch_log_dir = LOGS_DIR / output_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_log_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(input_dir)
    if args.limit:
        images = images[: args.limit]

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
        "total": len(images),
        "completed": 0,
        "failed": 0,
        "items": [],
    }
    summary_path = output_dir / "batch_summary.json"
    write_json(summary_path, summary)

    runner = PROJECT_HOME / "app" / "bin" / "run_inference_quantized.bat"
    for index, image_path in enumerate(images, start=1):
        stem = image_path.stem
        stdout_path = batch_log_dir / f"{index:02d}_{stem}.out.log"
        stderr_path = batch_log_dir / f"{index:02d}_{stem}.err.log"
        item = {
            "index": index,
            "input": str(image_path),
            "stem": stem,
            "status": "running",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        }
        summary["items"].append(item)
        write_json(summary_path, summary)

        command = [
            str(runner),
            "--srcp",
            str(image_path),
            "--save_dir",
            str(output_dir),
            "--resolution",
            str(args.resolution),
            "--resolution_depth",
            str(args.resolution_depth),
            "--num_inference_steps",
            str(args.num_inference_steps),
            "--save_to_psd",
        ]
        if args.no_group_offload:
            command.append("--no_group_offload")

        started = time.perf_counter()
        with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
            "w",
            encoding="utf-8",
            errors="replace",
        ) as stderr:
            completed = subprocess.run(
                command,
                cwd=PROJECT_HOME,
                stdout=stdout,
                stderr=stderr,
                text=True,
            )

        elapsed = time.perf_counter() - started
        stats = load_inference_stats(output_dir, stem)
        psd_path = find_psd(output_dir, stem)
        item.update(
            {
                "status": "completed" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "elapsed_seconds": elapsed,
                "elapsed_minutes": elapsed / 60.0,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "psd": str(psd_path) if psd_path else None,
                "stats": stats,
            }
        )
        if completed.returncode == 0:
            summary["completed"] += 1
        else:
            summary["failed"] += 1
        write_json(summary_path, summary)

    summary["status"] = "completed" if summary["failed"] == 0 else "completed_with_failures"
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
