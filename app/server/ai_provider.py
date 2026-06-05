from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.paths import PROJECT_HOME

from .config import get_config


class AiProviderUnavailable(RuntimeError):
    pass


class AiProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class AiInpaintResult:
    output_path: Path
    provider: str
    report: dict[str, Any]


def provider_status() -> dict[str, Any]:
    config = get_config()
    provider = config.ai_provider
    configured = bool(provider != "none" and config.ai_inpaint_command)
    available = provider == "command" and configured
    return {
        "provider": provider,
        "available": available,
        "configured": configured,
        "capabilities": {
            "inpaint": available,
            "part_regenerate": available,
        },
        "timeout_s": config.ai_timeout_s,
        "env": {
            "provider": "SEETHROUGH_AI_PROVIDER",
            "command": "SEETHROUGH_AI_INPAINT_COMMAND",
            "timeout": "SEETHROUGH_AI_TIMEOUT_S",
        },
    }


def require_provider() -> dict[str, Any]:
    status = provider_status()
    if not status["available"]:
        raise AiProviderUnavailable(
            "AI provider is not configured. Set SEETHROUGH_AI_PROVIDER=command and SEETHROUGH_AI_INPAINT_COMMAND."
        )
    return status


def run_ai_inpaint(
    *,
    image_path: Path,
    mask_path: Path,
    output_path: Path,
    prompt: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    strength: float | None = None,
    provider_options: dict[str, Any] | None = None,
    log_dir: Path | None = None,
) -> AiInpaintResult:
    status = require_provider()
    config = get_config()
    if status["provider"] != "command":
        raise AiProviderUnavailable(f"Unsupported AI provider: {status['provider']}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = log_dir or output_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / "ai_provider.out.log"
    stderr_path = log_dir / "ai_provider.err.log"
    mapping = {
        "image": str(image_path),
        "mask": str(mask_path),
        "output": str(output_path),
        "prompt": prompt or "",
        "negative_prompt": negative_prompt or "",
        "seed": "" if seed is None else str(seed),
        "strength": "" if strength is None else str(strength),
        "provider_options_json": json.dumps(provider_options or {}, ensure_ascii=False),
    }
    command = _format_command(config.ai_inpaint_command or "", mapping)
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_HOME,
            text=True,
            capture_output=True,
            timeout=float(config.ai_timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AiProviderError(f"AI provider timed out after {config.ai_timeout_s}s") from exc

    stdout_path.write_text(completed.stdout or "", encoding="utf-8", errors="replace")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise AiProviderError(f"AI provider failed with exit code {completed.returncode}")
    if not output_path.exists():
        raise AiProviderError(f"AI provider did not create output: {output_path}")

    return AiInpaintResult(
        output_path=output_path,
        provider="command",
        report={
            "provider": "command",
            "returncode": completed.returncode,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "output": str(output_path),
        },
    )


def _format_command(command_value: str, mapping: dict[str, str]) -> list[str]:
    if not command_value.strip():
        raise AiProviderUnavailable("SEETHROUGH_AI_INPAINT_COMMAND is empty.")
    try:
        parsed = json.loads(command_value)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        raw_items = [str(item) for item in parsed]
    else:
        raw_items = shlex.split(command_value, posix=os.name != "nt")
    if not raw_items:
        raise AiProviderUnavailable("SEETHROUGH_AI_INPAINT_COMMAND did not parse into a command.")
    return [item.format_map(_DefaultFormatMap(mapping)) for item in raw_items]


class _DefaultFormatMap(dict):
    def __missing__(self, key: str) -> str:
        return ""
