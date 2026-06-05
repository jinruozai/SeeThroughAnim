from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import JOBS_DIR


def safe_slug(value: str, fallback: str = "job") -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return value or fallback


def create_job_dir(kind: str, name: str | None = None, root: Path = JOBS_DIR) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = safe_slug(name or kind)
    base = root / f"{stamp}_{safe_slug(kind)}_{slug}"
    path = base
    index = 1
    while path.exists():
        path = root / f"{base.name}_{index:02d}"
        index += 1
    path.mkdir(parents=True)
    return path


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

