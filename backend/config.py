"""Application settings and path conventions for LaplacePilot."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ServerRegion = Literal["JP", "CN"]


def _resolve_roots() -> tuple[Path, Path]:
    """Return `(resource_root, writable_root)` for both source and PyInstaller frozen modes."""
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        exe_dir = Path(sys.executable).resolve().parent
        return meipass, exe_dir
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root, repo_root


PROJECT_ROOT, WRITABLE_ROOT = _resolve_roots()


class AppSettings(BaseSettings):
    """Runtime settings persisted or overridden via environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="LAPLACE_PILOT_",
        env_file=".env",
        extra="ignore",
    )

    server: ServerRegion = Field(default="JP", description="Target FGO server region (JP or CN)")
    data_dir: Path = Field(default=WRITABLE_ROOT / "data", description="Root local data directory")
    atlas_api_base: str = Field(
        default="https://api.atlasacademy.io",
        description="Atlas Academy API base URL",
    )
    github_repo: str = Field(
        default="LaySong276/LaplacePilot",
        description="Public GitHub repository slug (owner/repo) for automatic release updates",
    )
    proxy: str | None = Field(
        default=None,
        description="Optional HTTP/SOCKS5 proxy URL for Atlas Academy requests",
    )
    http_timeout: float = Field(default=20.0, description="HTTP request timeout in seconds")
    asset_concurrency: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Max concurrent downloads when fetching Atlas image assets",
    )
    meta_ttl_seconds: int = Field(
        default=7 * 24 * 3600,
        ge=60,
        description="Metadata cache TTL in seconds before background refresh",
    )

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def assets_cache_dir(self) -> Path:
        return self.cache_dir / "assets"

    @property
    def cache_db_path(self) -> Path:
        return self.cache_dir / "index.sqlite"

    @property
    def plans_dir(self) -> Path:
        return self.data_dir / "plans"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.cache_dir,
            self.assets_cache_dir,
            self.plans_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
