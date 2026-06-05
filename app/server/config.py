from __future__ import annotations

import os
from dataclasses import asdict, dataclass


API_KEY_ENV = "SEETHROUGH_API_KEY"


@dataclass(frozen=True)
class ServerConfig:
    api_key_env: str = API_KEY_ENV
    auth_enabled: bool = False
    max_pending_jobs: int = 20
    retention_days: int = 14
    cleanup_on_startup: bool = False
    max_remote_asset_bytes: int = 50 * 1024 * 1024
    default_list_limit: int = 50
    max_list_limit: int = 200
    quota_enabled: bool = False
    quota_daily_jobs: int = 100
    ai_provider: str = "none"
    ai_inpaint_command: str | None = None
    ai_timeout_s: int = 900

    def public_dict(self) -> dict:
        data = asdict(self)
        data.pop("api_key_env", None)
        data.pop("ai_inpaint_command", None)
        data["auth_env"] = self.api_key_env
        data["ai_provider_configured"] = bool(self.ai_provider != "none" and self.ai_inpaint_command)
        return data


def _int_env(name: str, default: int, *, minimum: int = 0, maximum: int | None = None) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    if parsed < minimum:
        return minimum
    if maximum is not None and parsed > maximum:
        return maximum
    return parsed


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_config() -> ServerConfig:
    return ServerConfig(
        auth_enabled=bool(os.environ.get(API_KEY_ENV)),
        max_pending_jobs=_int_env("SEETHROUGH_MAX_PENDING_JOBS", 20, minimum=1, maximum=10_000),
        retention_days=_int_env("SEETHROUGH_RETENTION_DAYS", 14, minimum=0, maximum=3650),
        cleanup_on_startup=_bool_env("SEETHROUGH_CLEANUP_ON_STARTUP", False),
        max_remote_asset_bytes=_int_env(
            "SEETHROUGH_MAX_REMOTE_ASSET_MB",
            50,
            minimum=1,
            maximum=1024,
        )
        * 1024
        * 1024,
        default_list_limit=_int_env("SEETHROUGH_DEFAULT_LIST_LIMIT", 50, minimum=1, maximum=500),
        max_list_limit=_int_env("SEETHROUGH_MAX_LIST_LIMIT", 200, minimum=1, maximum=1000),
        quota_enabled=_bool_env("SEETHROUGH_QUOTA_ENABLED", False),
        quota_daily_jobs=_int_env("SEETHROUGH_QUOTA_DAILY_JOBS", 100, minimum=1, maximum=1_000_000),
        ai_provider=(os.environ.get("SEETHROUGH_AI_PROVIDER") or "none").strip().lower(),
        ai_inpaint_command=os.environ.get("SEETHROUGH_AI_INPAINT_COMMAND") or None,
        ai_timeout_s=_int_env("SEETHROUGH_AI_TIMEOUT_S", 900, minimum=1, maximum=86_400),
    )
