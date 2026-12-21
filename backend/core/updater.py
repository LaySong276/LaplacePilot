"""GitHub Releases version checker and in-app self-replacing Windows updater."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from backend import __version__
from backend.config import WRITABLE_ROOT

logger = logging.getLogger(__name__)

UpdaterState = Literal[
    "idle",
    "downloading",
    "verifying",
    "extracting",
    "restarting",
    "ready_manual",
    "error",
]

_SEMVER_RE = re.compile(r"(\d+)")


def parse_semver(version_str: str) -> tuple[int, ...]:
    """Extract numeric version tuple from strings like 'v0.2.1' or '0.2.1-beta'."""
    nums = [int(m) for m in _SEMVER_RE.findall(version_str or "")]
    return tuple(nums) if nums else (0, 0, 0)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True iff `latest` is strictly newer than `current`."""
    a = list(parse_semver(latest))
    b = list(parse_semver(current))
    max_len = max(len(a), len(b))
    a.extend([0] * (max_len - len(a)))
    b.extend([0] * (max_len - len(b)))
    return tuple(a) > tuple(b)


def select_windows_zip_asset(assets: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the Windows portable .zip asset from a GitHub release's assets list."""
    zips = [
        a
        for a in assets
        if isinstance(a, dict)
        and str(a.get("name", "")).lower().endswith(".zip")
        and a.get("browser_download_url")
    ]
    if not zips:
        return None
    for a in zips:
        name = str(a.get("name", "")).lower()
        if "win" in name or "laplacepilot" in name:
            return a
    return zips[0]


@dataclass(slots=True)
class UpdateCheckResult:
    repo: str
    current_version: str
    latest_version: str
    has_update: bool
    is_frozen: bool
    release_name: str = ""
    release_notes: str = ""
    published_at: str | None = None
    html_url: str | None = None
    asset_name: str | None = None
    asset_size: int = 0
    download_url: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class UpdateProgress:
    state: UpdaterState = "idle"
    latest_version: str | None = None
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    message: str = "就绪"
    error: str | None = None
    download_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def check_github_update(
    repo: str,
    *,
    current_version: str = __version__,
    proxy: str | None = None,
    timeout: float = 12.0,
) -> UpdateCheckResult:
    """Query GitHub Releases API for the latest release and compare semver."""
    frozen = bool(getattr(sys, "frozen", False))
    clean_repo = (repo or "").strip().strip("/")
    if not clean_repo or "/" not in clean_repo:
        return UpdateCheckResult(
            repo=clean_repo,
            current_version=current_version,
            latest_version=current_version,
            has_update=False,
            is_frozen=frozen,
            message="尚未配置 GitHub 仓库地址",
        )

    url = f"https://api.github.com/repos/{clean_repo}/releases/latest"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"LaplacePilot/{current_version}",
    }
    async with httpx.AsyncClient(
        proxy=proxy or None,
        timeout=timeout,
        follow_redirects=True,
        headers=headers,
    ) as client:
        resp = await client.get(url)
        if resp.status_code == 404:
            return UpdateCheckResult(
                repo=clean_repo,
                current_version=current_version,
                latest_version=current_version,
                has_update=False,
                is_frozen=frozen,
                html_url=f"https://github.com/{clean_repo}/releases",
                message="当前已是最新版本（仓库暂无已发布的 Release）",
            )
        resp.raise_for_status()
        data = resp.json()

    tag = str(data.get("tag_name") or "").strip()
    latest_ver = tag.lstrip("vV") or current_version
    asset = select_windows_zip_asset(data.get("assets") or [])
    has_upd = is_newer_version(latest_ver, current_version)
    return UpdateCheckResult(
        repo=clean_repo,
        current_version=current_version,
        latest_version=latest_ver,
        has_update=has_upd,
        is_frozen=frozen,
        release_name=str(data.get("name") or tag or f"v{latest_ver}"),
        release_notes=str(data.get("body") or "").strip(),
        published_at=data.get("published_at"),
        html_url=data.get("html_url") or f"https://github.com/{clean_repo}/releases",
        asset_name=str(asset["name"]) if asset else None,
        asset_size=int(asset.get("size") or 0) if asset else 0,
        download_url=str(asset["browser_download_url"]) if asset else None,
        message=f"发现新版本 v{latest_ver}" if has_upd else f"当前已是最新版本 v{current_version}",
    )


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a release zip (preventing zip-slip) and locate the folder holding LaplacePilot.exe."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"更新包校验失败，损坏文件：{bad}")
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise RuntimeError(f"更新包包含非法路径：{member.filename}")
        zf.extractall(dest_dir)

    if (dest_dir / "LaplacePilot.exe").is_file():
        return dest_dir
    for candidate in dest_dir.glob("*/LaplacePilot.exe"):
        if candidate.is_file():
            return candidate.parent
    raise RuntimeError("更新包中未找到 LaplacePilot.exe，已取消覆盖以保护当前安装")


def _build_windows_replace_script(
    *,
    pid: int,
    payload_dir: Path,
    app_dir: Path,
    staging_dir: Path,
    exe_name: str = "LaplacePilot.exe",
) -> str:
    """Generate a Windows batch script that waits for exit, replaces files preserving `data/`, and relaunches."""
    p_dir = str(payload_dir.resolve())
    a_dir = str(app_dir.resolve())
    s_dir = str(staging_dir.resolve())
    exe_full = str((app_dir / exe_name).resolve())
    return (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        "setlocal\r\n"
        f"set PID={pid}\r\n"
        "set /a TRIES=0\r\n"
        ":waitloop\r\n"
        'tasklist /FI "PID eq %PID%" 2>nul | find "%PID%" >nul\r\n'
        "if not errorlevel 1 (\r\n"
        "  set /a TRIES+=1\r\n"
        "  if %TRIES% GEQ 30 goto proceed\r\n"
        "  timeout /t 1 /nobreak >nul\r\n"
        "  goto waitloop\r\n"
        ")\r\n"
        ":proceed\r\n"
        "timeout /t 1 /nobreak >nul\r\n"
        f'if exist "{a_dir}\\_internal" rmdir /S /Q "{a_dir}\\_internal"\r\n'
        f'if exist "{exe_full}" del /F /Q "{exe_full}"\r\n'
        f'robocopy "{p_dir}" "{a_dir}" /E /MOVE /XD data /R:5 /W:1 >nul\r\n'
        f'start "" "{exe_full}"\r\n'
        f'start "" /B cmd /c "timeout /t 3 /nobreak >nul & rmdir /S /Q ""{s_dir}"""\r\n'
        "exit /b 0\r\n"
    )


class AppUpdater:
    """Manages background downloading, verification, and self-replacing restart."""

    def __init__(self, app_dir: Path | None = None) -> None:
        self.app_dir = (app_dir or WRITABLE_ROOT).resolve()
        self._lock = threading.Lock()
        self._progress = UpdateProgress()
        self._thread: threading.Thread | None = None

    def progress(self) -> UpdateProgress:
        with self._lock:
            return UpdateProgress(**asdict(self._progress))

    def is_busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _set_progress(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._progress, k, v)

    def start_apply(
        self,
        download_url: str,
        latest_version: str,
        *,
        proxy: str | None = None,
    ) -> UpdateProgress:
        if self.is_busy():
            return self.progress()
        if not download_url:
            raise RuntimeError("该版本未提供 Windows 绿色压缩包 (.zip) 下载链接")

        self._set_progress(
            state="downloading",
            latest_version=latest_version,
            downloaded_bytes=0,
            total_bytes=0,
            percent=0.0,
            message=f"正在下载 v{latest_version} 更新包...",
            error=None,
            download_path=None,
        )
        self._thread = threading.Thread(
            target=self._worker,
            args=(download_url, latest_version, proxy),
            name="LaplaceUpdater",
            daemon=True,
        )
        self._thread.start()
        return self.progress()

    def _worker(self, download_url: str, latest_version: str, proxy: str | None) -> None:
        staging_dir = self.app_dir / ".update_staging"
        try:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)
            zip_path = staging_dir / f"LaplacePilot-v{latest_version}.zip"

            # Step 1: Stream download with real-time progress
            headers = {"User-Agent": f"LaplacePilot/{__version__}"}
            with (
                httpx.Client(
                    proxy=proxy or None,
                    timeout=httpx.Timeout(connect=20.0, read=60.0, write=20.0, pool=20.0),
                    follow_redirects=True,
                    headers=headers,
                ) as client,
                client.stream("GET", download_url) as resp,
            ):
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with zip_path.open("wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=128 * 1024):
                        if not chunk:
                            continue
                        fp.write(chunk)
                        downloaded += len(chunk)
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        self._set_progress(
                            state="downloading",
                            downloaded_bytes=downloaded,
                            total_bytes=total,
                            percent=round(min(99.0, pct), 1),
                            message=f"正在下载 v{latest_version}（{downloaded / 1048576:.1f} MB）...",
                        )

            # Step 2: Verify archive integrity and extract to staging
            self._set_progress(
                state="verifying",
                percent=99.0,
                message="下载完成，正在校验更新包完整性...",
            )
            extract_dir = staging_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            self._set_progress(state="extracting", message="正在解压更新包（保留 data/ 剧本与配置）...")
            payload_dir = _safe_extract_zip(zip_path, extract_dir)

            # Remove downloaded zip now that payload is extracted cleanly
            zip_path.unlink(missing_ok=True)

            # Step 3: Self-replace & restart when running packaged EXE
            if getattr(sys, "frozen", False) and os.name == "nt":
                bat_path = staging_dir / "apply_update.bat"
                script = _build_windows_replace_script(
                    pid=os.getpid(),
                    payload_dir=payload_dir,
                    app_dir=self.app_dir,
                    staging_dir=staging_dir,
                )
                bat_path.write_text(script, encoding="utf-8")

                creation_flags = (
                    getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    | getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )
                subprocess.Popen(
                    ["cmd.exe", "/c", str(bat_path)],
                    cwd=str(staging_dir),
                    creationflags=creation_flags,
                    close_fds=True,
                )
                self._set_progress(
                    state="restarting",
                    percent=100.0,
                    message=f"更新就绪，正在覆盖安装 v{latest_version} 并自动重启...",
                )
                # Delay exit briefly so frontend polling receives 'restarting' state cleanly
                threading.Timer(0.9, self._exit_for_update).start()
            else:
                self._set_progress(
                    state="ready_manual",
                    percent=100.0,
                    download_path=str(payload_dir),
                    message=f"源码运行模式：v{latest_version} 已下载并校验至 .update_staging/extracted（独立 EXE 版会自动覆盖并重启）",
                )
        except Exception as exc:
            logger.exception("Auto-update failed")
            self._set_progress(
                state="error",
                error=str(exc),
                message=f"更新失败：{exc}",
            )

    @staticmethod
    def _exit_for_update() -> None:
        time.sleep(0.1)
        os._exit(0)
