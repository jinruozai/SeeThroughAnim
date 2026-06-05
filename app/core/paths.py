from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_HOME = APP_DIR.parent
UPSTREAM_DIR = PROJECT_HOME / "upstream" / "see-through"
WORKSPACE_DIR = PROJECT_HOME / "workspace"
JOBS_DIR = WORKSPACE_DIR / "jobs"
API_DIR = WORKSPACE_DIR / "api"
API_ASSETS_DIR = API_DIR / "assets"
API_JOBS_DIR = API_DIR / "jobs"
API_EXPORTS_DIR = API_DIR / "exports"
API_PRESETS_DIR = API_DIR / "presets"
API_QUOTA_DIR = API_DIR / "quota"
API_BATCHES_DIR = API_DIR / "batches"
MODELS_DIR = PROJECT_HOME / "models"
LOGS_DIR = PROJECT_HOME / "logs"


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_HOME / path
