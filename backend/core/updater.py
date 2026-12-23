"""GitHub Releases version checker and in-app self-replacing Windows updater."""

from __future__ import annotations

import json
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
    "downloaded",
    "restarting",
    "ready_manual",
    "error",
]

_SEMVER_RE = re.compile(r"(\d+)")
AFTER_UPDATE_ENV_VAR = "LAPLACEPILOT_AFTER_UPDATE"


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
    auto_install: bool = False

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


def _ps_single_quote(value: str) -> str:
    """Wrap a string as a PowerShell single-quoted literal (safe for spaces, $, %, & and quotes)."""
    return "'" + value.replace("'", "''") + "'"


def _resolve_windows_powershell() -> str:
    """Locate the built-in Windows PowerShell 5.1 executable reliably regardless of PATH."""
    default_ps = (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32"
        / "WindowsPowerShell"
        / "v1.0"
        / "powershell.exe"
    )
    if default_ps.is_file():
        return str(default_ps)
    return shutil.which("powershell.exe") or "powershell.exe"


def _build_windows_replace_script(
    *,
    pid: int,
    payload_dir: Path,
    app_dir: Path,
    staging_dir: Path,
    exe_name: str = "LaplacePilot.exe",
) -> str:
    """Generate a silent PowerShell script that waits for exit, replaces files preserving `data/`, and relaunches."""
    p_dir = str(payload_dir.resolve()).rstrip("\\")
    a_dir = str(app_dir.resolve()).rstrip("\\")
    s_dir = str(staging_dir.resolve()).rstrip("\\")
    exe_full = str((app_dir / exe_name).resolve())
    log_dir = str((app_dir / "data" / "logs").resolve())
    log_file = str((app_dir / "data" / "logs" / "updater.log").resolve())
    return (
        "\r\n".join(
            [
                "$ErrorActionPreference = 'Continue'",
                f"$TargetPid = {int(pid)}",
                f"$PayloadDir = {_ps_single_quote(p_dir)}",
                f"$AppDir = {_ps_single_quote(a_dir)}",
                f"$StagingDir = {_ps_single_quote(s_dir)}",
                f"$ExePath = {_ps_single_quote(exe_full)}",
                f"$LogDir = {_ps_single_quote(log_dir)}",
                f"$LogFile = {_ps_single_quote(log_file)}",
                "",
                "if (-not (Test-Path -LiteralPath $LogDir)) {",
                "    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null",
                "}",
                "function Write-Log([string]$Message, [switch]$Reset) {",
                "    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff'",
                '    $line = "[$ts] $Message"',
                "    if ($Reset) {",
                "        Set-Content -LiteralPath $LogFile -Value $line -Encoding UTF8",
                "    } else {",
                "        Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8",
                "    }",
                "}",
                "",
                'Write-Log "updater started (waiting for pid=$TargetPid)" -Reset',
                "Wait-Process -Id $TargetPid -Timeout 30 -ErrorAction SilentlyContinue",
                'Write-Log "target process exited"',
                "Start-Sleep -Milliseconds 600",
                "",
                "$InternalDir = Join-Path $AppDir '_internal'",
                "for ($i = 0; $i -lt 10; $i++) {",
                "    if (-not (Test-Path -LiteralPath $InternalDir)) { break }",
                "    Remove-Item -LiteralPath $InternalDir -Recurse -Force -ErrorAction SilentlyContinue",
                "    if (Test-Path -LiteralPath $InternalDir) { Start-Sleep -Milliseconds 400 }",
                "}",
                "for ($i = 0; $i -lt 10; $i++) {",
                "    if (-not (Test-Path -LiteralPath $ExePath)) { break }",
                "    Remove-Item -LiteralPath $ExePath -Force -ErrorAction SilentlyContinue",
                "    if (Test-Path -LiteralPath $ExePath) { Start-Sleep -Milliseconds 400 }",
                "}",
                "",
                "$roboOut = & robocopy.exe $PayloadDir $AppDir /E /MOVE /XD data /R:5 /W:1 /NFL /NDL /NP 2>&1",
                "$rc = $LASTEXITCODE",
                'Write-Log "robocopy completed with exit code $rc"',
                "if ($rc -ge 8) {",
                '    Write-Log ("robocopy error output: " + (($roboOut | Out-String).Trim()))',
                "}",
                "",
                "if (Test-Path -LiteralPath $ExePath) {",
                "    try {",
                f"        $env:{AFTER_UPDATE_ENV_VAR} = '1'",
                "        Start-Process -FilePath $ExePath -WorkingDirectory $AppDir -WindowStyle Normal",
                '        Write-Log "relaunched $ExePath"',
                "    } catch {",
                '        Write-Log ("ERROR relaunching: " + $_)',
                "    }",
                "} else {",
                '    Write-Log "ERROR: executable missing after update: $ExePath"',
                "}",
                "",
                "for ($i = 0; $i -lt 3; $i++) {",
                "    Start-Sleep -Milliseconds 500",
                "    if (-not (Test-Path -LiteralPath $StagingDir)) { break }",
                "    Remove-Item -LiteralPath $StagingDir -Recurse -Force -ErrorAction SilentlyContinue",
                "}",
            ]
        )
        + "\r\n"
    )


class AppUpdater:
    """Manages background downloading, verification, and self-replacing restart."""

    def __init__(self, app_dir: Path | None = None) -> None:
        self.app_dir = (app_dir or WRITABLE_ROOT).resolve()
        self._lock = threading.Lock()
        self._progress = UpdateProgress()
        self._last_check: UpdateCheckResult | None = None
        self._thread: threading.Thread | None = None
        self._worker_active = False
        self._install_when_ready = False

    @property
    def _staging_dir(self) -> Path:
        return self.app_dir / ".update_staging"

    @property
    def _ready_meta_path(self) -> Path:
        return self._staging_dir / "ready.json"

    def last_check(self) -> UpdateCheckResult | None:
        with self._lock:
            if self._last_check is None:
                return None
            return UpdateCheckResult(**asdict(self._last_check))

    def set_last_check(self, result: UpdateCheckResult) -> None:
        with self._lock:
            self._last_check = UpdateCheckResult(**asdict(result))

    def progress(self) -> UpdateProgress:
        with self._lock:
            return UpdateProgress(**asdict(self._progress))

    def is_busy(self) -> bool:
        with self._lock:
            return self._worker_active or (self._thread is not None and self._thread.is_alive())

    def _set_progress(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._progress, k, v)

    @staticmethod
    def _normalize_version(version: str) -> str:
        return (version or "").strip().lstrip("vV")

    def _resolve_any_ready_update(self) -> tuple[str, Path, dict[str, Any]] | None:
        """Inspect `.update_staging/ready.json` and return `(version, payload_dir, meta)` if valid."""
        meta_path = self._ready_meta_path
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        staged_ver = self._normalize_version(str(meta.get("version") or ""))
        if not staged_ver:
            return None

        staging_resolved = self._staging_dir.resolve()
        candidates: list[Path] = []
        raw_rel = str(meta.get("payload_rel_dir") or "").strip()
        if raw_rel:
            candidates.append((staging_resolved / raw_rel).resolve())
        raw_payload = str(meta.get("payload_dir") or "").strip()
        if raw_payload:
            candidates.append(Path(raw_payload).resolve())

        for payload_dir in candidates:
            if staging_resolved not in payload_dir.parents and payload_dir != staging_resolved:
                continue
            if (payload_dir / "LaplacePilot.exe").is_file():
                return staged_ver, payload_dir, meta
        return None

    def _resolve_ready_payload(self, latest_version: str) -> Path | None:
        """Return the extracted payload folder if `latest_version` is already staged on disk."""
        resolved = self._resolve_any_ready_update()
        if resolved is None:
            return None
        staged_ver, payload_dir, _ = resolved
        if staged_ver != self._normalize_version(latest_version):
            return None
        return payload_dir

    def _launch_windows_replace_script(
        self,
        payload_dir: Path,
        staging_dir: Path,
        *,
        pid: int | None = None,
    ) -> Path:
        """Write and spawn the silent PowerShell self-replace script for Windows frozen builds."""
        script_path = staging_dir / "apply_update.ps1"
        script = _build_windows_replace_script(
            pid=os.getpid() if pid is None else pid,
            payload_dir=payload_dir,
            app_dir=self.app_dir,
            staging_dir=staging_dir,
        )
        # UTF-8 with BOM ensures Windows PowerShell 5.1 parses Unicode paths accurately
        script_path.write_text(script, encoding="utf-8-sig")

        # Do NOT combine DETACHED_PROCESS with CREATE_NO_WINDOW: they are mutually exclusive
        # and DETACHED_PROCESS forces Windows Terminal to pop open for console children.
        creation_flags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        subprocess.Popen(
            [
                _resolve_windows_powershell(),
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                str(script_path),
            ],
            cwd=str(self.app_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            close_fds=True,
        )
        return script_path

    def apply_pending_startup_update(self, *, current_version: str = __version__) -> bool:
        """If a newer version was pre-downloaded before last exit, install it now before UI starts.

        Returns True iff the replacement script was launched and the caller should exit immediately
        so the updated binary can replace files and relaunch cleanly.
        """
        if not (getattr(sys, "frozen", False) and os.name == "nt"):
            return False

        resolved = self._resolve_any_ready_update()
        if resolved is None:
            return False

        staged_ver, payload_dir, meta = resolved

        # Clean up stale or already-applied staging folders automatically
        if not is_newer_version(staged_ver, current_version):
            shutil.rmtree(self._staging_dir, ignore_errors=True)
            return False

        # Loop guard #1: never re-trigger immediately inside a process just relaunched by the updater
        if os.environ.get(AFTER_UPDATE_ENV_VAR) == "1":
            logger.warning(
                "Skipping startup auto-update for v%s because %s=1 is set",
                staged_ver,
                AFTER_UPDATE_ENV_VAR,
            )
            return False

        # Loop guard #2: allow at most one automatic startup attempt per staged build
        try:
            attempts = int(meta.get("startup_attempts") or 0)
        except (TypeError, ValueError):
            attempts = 0
        if attempts >= 1:
            logger.warning(
                "Skipping startup auto-update for v%s after %d prior startup attempt(s)",
                staged_ver,
                attempts,
            )
            return False

        try:
            updated_meta = dict(meta)
            updated_meta["startup_attempts"] = attempts + 1
            self._ready_meta_path.write_text(
                json.dumps(updated_meta, ensure_ascii=False),
                encoding="utf-8",
            )
            self._launch_windows_replace_script(payload_dir, self._staging_dir)
            return True
        except Exception:
            logger.exception("Failed to launch pending startup update for v%s", staged_ver)
            return False

    def start_download(
        self,
        download_url: str,
        latest_version: str,
        *,
        proxy: str | None = None,
    ) -> UpdateProgress:
        """Download, verify, and stage an update package in the background without restarting."""
        clean_ver = self._normalize_version(latest_version)
        with self._lock:
            if self._worker_active or self._progress.state == "restarting":
                return UpdateProgress(**asdict(self._progress))

            ready_payload = self._resolve_ready_payload(clean_ver)
            if ready_payload is not None:
                self._progress = UpdateProgress(
                    state="downloaded",
                    latest_version=clean_ver,
                    percent=100.0,
                    message=f"v{clean_ver} 已在后台下载完成，可立即安装或下次启动时自动更新",
                    error=None,
                    download_path=str(ready_payload),
                    auto_install=False,
                )
                return UpdateProgress(**asdict(self._progress))

            if not download_url:
                raise RuntimeError("该版本未提供 Windows 绿色压缩包 (.zip) 下载链接")

            self._install_when_ready = False
            self._worker_active = True
            self._progress = UpdateProgress(
                state="downloading",
                latest_version=clean_ver,
                downloaded_bytes=0,
                total_bytes=0,
                percent=0.0,
                message=f"正在后台下载 v{clean_ver} 更新包...",
                error=None,
                download_path=None,
                auto_install=False,
            )
            self._thread = threading.Thread(
                target=self._worker,
                args=(download_url, clean_ver, proxy),
                name="LaplaceUpdater",
                daemon=True,
            )
            self._thread.start()
            return UpdateProgress(**asdict(self._progress))

    def start_apply(
        self,
        download_url: str,
        latest_version: str,
        *,
        proxy: str | None = None,
    ) -> UpdateProgress:
        """Install a pre-downloaded update immediately, or download then install & restart."""
        clean_ver = self._normalize_version(latest_version)
        ready_to_finalize: Path | None = None
        with self._lock:
            if self._progress.state == "restarting":
                return UpdateProgress(**asdict(self._progress))

            if self._worker_active:
                if self._normalize_version(self._progress.latest_version or "") == clean_ver:
                    self._install_when_ready = True
                    self._progress.auto_install = True
                return UpdateProgress(**asdict(self._progress))

            ready_payload = self._resolve_ready_payload(clean_ver)
            if ready_payload is not None:
                ready_to_finalize = ready_payload
                self._install_when_ready = True
                self._progress.latest_version = clean_ver
                self._progress.auto_install = True
            else:
                if not download_url:
                    raise RuntimeError("该版本未提供 Windows 绿色压缩包 (.zip) 下载链接")
                self._install_when_ready = True
                self._worker_active = True
                self._progress = UpdateProgress(
                    state="downloading",
                    latest_version=clean_ver,
                    downloaded_bytes=0,
                    total_bytes=0,
                    percent=0.0,
                    message=f"正在下载 v{clean_ver} 更新包...",
                    error=None,
                    download_path=None,
                    auto_install=True,
                )
                self._thread = threading.Thread(
                    target=self._worker,
                    args=(download_url, clean_ver, proxy),
                    name="LaplaceUpdater",
                    daemon=True,
                )
                self._thread.start()
                return UpdateProgress(**asdict(self._progress))

        if ready_to_finalize is not None:
            self._finalize_install(ready_to_finalize, self._staging_dir, clean_ver)
        return self.progress()

    def _finalize_install(
        self,
        payload_dir: Path,
        staging_dir: Path,
        latest_version: str,
    ) -> None:
        """Launch self-replacing PowerShell updater in frozen Windows mode, or mark ready_manual."""
        if getattr(sys, "frozen", False) and os.name == "nt":
            self._launch_windows_replace_script(payload_dir, staging_dir)
            self._set_progress(
                state="restarting",
                latest_version=latest_version,
                percent=100.0,
                auto_install=True,
                message=f"更新就绪，正在覆盖安装 v{latest_version} 并自动重启...",
            )
            # Delay exit briefly so frontend polling receives 'restarting' state cleanly
            threading.Timer(0.9, self._exit_for_update).start()
        else:
            self._set_progress(
                state="ready_manual",
                latest_version=latest_version,
                percent=100.0,
                auto_install=True,
                download_path=str(payload_dir),
                message=(
                    f"源码运行模式：v{latest_version} 已下载并校验至 .update_staging/extracted"
                    "（独立 EXE 版会自动覆盖并重启）"
                ),
            )

    def _worker(self, download_url: str, latest_version: str, proxy: str | None) -> None:
        staging_dir = self._staging_dir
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
                        with self._lock:
                            prefix = "正在下载" if self._install_when_ready else "正在后台下载"
                            self._progress.state = "downloading"
                            self._progress.downloaded_bytes = downloaded
                            self._progress.total_bytes = total
                            self._progress.percent = round(min(99.0, pct), 1)
                            self._progress.message = (
                                f"{prefix} v{latest_version}（{downloaded / 1048576:.1f} MB）..."
                            )

            # Step 2: Verify archive integrity and extract to staging
            self._set_progress(
                state="verifying",
                percent=99.0,
                message="下载完成，正在校验更新包完整性...",
            )
            extract_dir = staging_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            self._set_progress(
                state="extracting",
                message="正在解压更新包（保留 data/ 剧本与配置）...",
            )
            payload_dir = _safe_extract_zip(zip_path, extract_dir)

            # Record staged version metadata (with relative path for portable folder moves) and remove zip
            payload_resolved = payload_dir.resolve()
            staging_resolved = staging_dir.resolve()
            try:
                payload_rel = payload_resolved.relative_to(staging_resolved).as_posix()
            except ValueError:
                payload_rel = ""
            self._ready_meta_path.write_text(
                json.dumps(
                    {
                        "version": latest_version,
                        "payload_dir": str(payload_resolved),
                        "payload_rel_dir": payload_rel,
                        "startup_attempts": 0,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            zip_path.unlink(missing_ok=True)

            # Step 3: Either install now or stop cleanly in `downloaded` state
            with self._lock:
                should_install = self._install_when_ready
                if not should_install:
                    self._progress.state = "downloaded"
                    self._progress.latest_version = latest_version
                    self._progress.percent = 100.0
                    self._progress.download_path = str(payload_dir)
                    self._progress.auto_install = False
                    self._progress.message = (
                        f"v{latest_version} 已在后台下载完成，可立即安装或下次启动时自动更新"
                    )
                    self._worker_active = False
                    return

            self._finalize_install(payload_dir, staging_dir, latest_version)
            with self._lock:
                self._worker_active = False
        except Exception as exc:
            logger.exception("Auto-update failed")
            with self._lock:
                self._progress.state = "error"
                self._progress.error = str(exc)
                self._progress.message = f"更新失败：{exc}"
                self._worker_active = False

    @staticmethod
    def _exit_for_update() -> None:
        time.sleep(0.1)
        os._exit(0)


def apply_pending_startup_update(
    app_dir: Path | None = None,
    *,
    current_version: str = __version__,
) -> bool:
    """Convenience entry point called early in `main()` before loading FastAPI/WebView."""
    return AppUpdater(app_dir=app_dir).apply_pending_startup_update(
        current_version=current_version
    )
