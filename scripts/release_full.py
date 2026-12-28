"""Unified GitHub release automation script for LaplacePilot ("推全量").

Designed as a single fixed-command entry point:
    .\\.venv\\Scripts\\python.exe scripts/release_full.py

By encapsulating git discovery, Windows proxy detection, GitHub auth validation,
Stage 1 (push main + vX.Y.Z & wait for Draft build), Stage 2 (push publish-vX.Y.Z
& wait for promotion), and live auto-update verification in one static command,
approving this command once with "Always Allow" avoids repeated permission prompts
across future versions and sessions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.updater import check_github_update, is_newer_version, parse_semver

DEFAULT_REPO = "LaySong276/LaplacePilot"
NOTES_FILE = ROOT / "data" / "release_notes.md"
WORKFLOW_DRAFT_NAME = "Build Windows Draft Release"
WORKFLOW_PUBLISH_NAME = "Publish Draft Release"
BENIGN_DIRTY_FILES = {"frontend/tsconfig.tsbuildinfo"}
FORBIDDEN_TRACKED_PREFIXES = ("data/", "dist/", "build/")
FORBIDDEN_TRACKED_EXACT = {".env"}

_SEMVER_EXACT_RE = re.compile(r"^\d+\.\d+\.\d+$")
_INIT_VERSION_RE = re.compile(r'__version__\s*=\s*["\']([^"\']+)["\']')
_PYPROJECT_VERSION_RE = re.compile(r'(?m)^version\s*=\s*["\']([^"\']+)["\']')
_GH_DESKTOP_APP_RE = re.compile(r"app-(\d+(?:\.\d+)*)$", re.IGNORECASE)


def _version_sort_key(text: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", text)]
    return tuple(nums) if nums else (0,)


def find_git_executables() -> list[str]:
    """Return deduplicated candidate git.exe paths without hardcoding personal paths."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str | Path | None) -> None:
        if not candidate:
            return
        path = Path(candidate)
        if not path.is_file():
            return
        norm = str(path.resolve()).lower()
        if norm not in seen:
            seen.add(norm)
            found.append(str(path))

    _add(shutil.which("git"))
    _add(Path(r"C:\Program Files\Git\cmd\git.exe"))
    _add(Path(r"C:\Program Files (x86)\Git\cmd\git.exe"))

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        gh_desktop_root = Path(local_app_data) / "GitHubDesktop"
        if gh_desktop_root.is_dir():
            app_dirs = [
                p
                for p in gh_desktop_root.iterdir()
                if p.is_dir() and _GH_DESKTOP_APP_RE.match(p.name)
            ]
            app_dirs.sort(key=lambda p: _version_sort_key(p.name), reverse=True)
            for app_dir in app_dirs:
                _add(app_dir / "resources" / "app" / "git" / "cmd" / "git.exe")

    if not found:
        raise RuntimeError(
            "未找到 git.exe（已检查 PATH、Program Files\\Git 与 GitHub Desktop 内置 Git）。"
        )
    return found


def resolve_git_executable() -> str:
    """Locate the primary git.exe without hardcoding machine-specific usernames or versions."""
    return find_git_executables()[0]


def normalize_proxy_server(raw_proxy: str) -> str | None:
    """Normalize a Windows ProxyServer registry string or URL into an HTTP/SOCKS URL."""
    text = (raw_proxy or "").strip()
    if not text:
        return None

    if "=" in text:
        mapping: dict[str, str] = {}
        for part in text.split(";"):
            part = part.strip()
            if "=" not in part:
                continue
            scheme, addr = part.split("=", 1)
            scheme = scheme.strip().lower()
            addr = addr.strip()
            if scheme and addr:
                mapping[scheme] = addr
        for key, default_scheme in (("https", "http"), ("http", "http"), ("socks", "socks5")):
            if key in mapping:
                addr = mapping[key]
                return addr if "://" in addr else f"{default_scheme}://{addr}"
        return None

    return text if "://" in text else f"http://{text}"


def detect_windows_proxy() -> str | None:
    """Detect active proxy from environment variables or Windows Internet Settings."""
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return normalize_proxy_server(val)

    if sys.platform != "win32":
        return None

    try:
        import winreg

        reg_path = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
            proxy_enable, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if int(proxy_enable) != 1:
                return None
            proxy_server, _ = winreg.QueryValueEx(key, "ProxyServer")
            return normalize_proxy_server(str(proxy_server))
    except OSError:
        return None


def read_synced_version(root: Path = ROOT) -> str:
    """Verify all 4 version declarations match and return the canonical X.Y.Z string."""
    init_text = (root / "backend" / "__init__.py").read_text(encoding="utf-8")
    init_match = _INIT_VERSION_RE.search(init_text)
    if not init_match:
        raise RuntimeError("无法从 backend/__init__.py 解析 __version__")
    init_ver = init_match.group(1).strip()

    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    pyproject_match = _PYPROJECT_VERSION_RE.search(pyproject_text)
    if not pyproject_match:
        raise RuntimeError("无法从 pyproject.toml 解析 version")
    pyproject_ver = pyproject_match.group(1).strip()

    pkg_json = json.loads((root / "frontend" / "package.json").read_text(encoding="utf-8"))
    pkg_ver = str(pkg_json.get("version") or "").strip()

    lock_json = json.loads((root / "frontend" / "package-lock.json").read_text(encoding="utf-8"))
    lock_top_ver = str(lock_json.get("version") or "").strip()
    lock_root_pkg_ver = str(
        ((lock_json.get("packages") or {}).get("") or {}).get("version") or ""
    ).strip()

    versions = {
        "backend/__init__.py": init_ver,
        "pyproject.toml": pyproject_ver,
        "frontend/package.json": pkg_ver,
        "frontend/package-lock.json (top)": lock_top_ver,
        "frontend/package-lock.json (packages[''])": lock_root_pkg_ver,
    }
    unique = set(versions.values())
    if len(unique) != 1:
        details = "\n".join(f"  - {k}: {v!r}" for k, v in versions.items())
        raise RuntimeError(f"版本号未同步，请先统一以下文件版本号：\n{details}")

    if not _SEMVER_EXACT_RE.match(init_ver):
        raise RuntimeError(f"版本号格式无效（需为 X.Y.Z）：{init_ver!r}")

    return init_ver


def run_git(
    git_exe: str,
    args: list[str],
    *,
    root: Path = ROOT,
    proxy: str | None = None,
    use_proxy: bool = False,
    check: bool = True,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Run a git command with safe.directory, non-interactive auth, and optional proxy."""
    cmd = [git_exe, "-c", f"safe.directory={root.as_posix()}"]
    if use_proxy and proxy:
        cmd.extend(["-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}"])
    cmd.extend(args)

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"

    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} 失败 (exit={proc.returncode}): {stderr}")
    return proc


def check_worktree_and_branch(
    git_exe: str,
    *,
    root: Path = ROOT,
    allow_branch: bool = False,
) -> tuple[str, str]:
    """Ensure clean working tree on main and zero tracked sensitive/runtime files."""
    # Auto-restore benign TypeScript incremental build info if modified by `npm run build`
    for benign in BENIGN_DIRTY_FILES:
        if (root / benign).exists():
            status_benign = run_git(
                git_exe, ["status", "--porcelain", "--", benign], root=root
            ).stdout.strip()
            if status_benign:
                print(f"[preflight] 自动还原构建缓存变更: {benign}")
                run_git(git_exe, ["checkout", "--", benign], root=root)

    status_out = run_git(git_exe, ["status", "--porcelain"], root=root).stdout.strip()
    if status_out:
        raise RuntimeError(
            "工作区存在未提交变更，请先提交或清理后再执行推全量：\n" + status_out
        )

    branch = run_git(git_exe, ["rev-parse", "--abbrev-ref", "HEAD"], root=root).stdout.strip()
    if not allow_branch and branch != "main":
        raise RuntimeError(f"当前分支为 {branch!r}，推全量必须在 'main' 分支执行。")

    tracked = run_git(git_exe, ["ls-files"], root=root).stdout.splitlines()
    leaked = [
        p
        for p in tracked
        if p in FORBIDDEN_TRACKED_EXACT or p.startswith(FORBIDDEN_TRACKED_PREFIXES)
    ]
    if leaked:
        raise RuntimeError(f"检测到禁止入库文件被 Git 追踪：{leaked[:10]}")

    head_sha = run_git(git_exe, ["rev-parse", "HEAD"], root=root).stdout.strip()
    return branch, head_sha


def select_authenticated_git(
    candidates: list[str],
    *,
    root: Path = ROOT,
    proxy: str | None = None,
) -> str:
    """Verify non-interactive GitHub push credentials and return the working git executable."""
    print("[auth] 校验 GitHub 登录态与推送权限...")
    errors: list[str] = []
    for git_exe in candidates:
        proc = run_git(
            git_exe,
            ["push", "--dry-run", "origin", "main"],
            root=root,
            proxy=proxy,
            use_proxy=True,
            check=False,
            timeout=30,
        )
        if proc.returncode == 0:
            print(f"[auth] GitHub 登录态正常（使用 {git_exe}）。")
            return git_exe
        detail = (proc.stderr or proc.stdout or "").strip()
        errors.append(f"- {git_exe}: {detail}")

    raise RuntimeError(
        "GitHub 登录态或网络校验失败，已中止推全量（请检查 GitHub Desktop / Git 凭据管理器）：\n"
        + "\n".join(errors)
    )


def find_previous_version_tag(
    git_exe: str,
    current_version: str,
    *,
    root: Path = ROOT,
) -> str | None:
    """Find the highest vX.Y.Z tag strictly older than `current_version`."""
    raw = run_git(git_exe, ["tag", "-l", "v*"], root=root).stdout.splitlines()
    candidates: list[tuple[tuple[int, ...], str]] = []
    for tag in raw:
        tag = tag.strip()
        ver = tag.lstrip("vV")
        if not _SEMVER_EXACT_RE.match(ver):
            continue
        if is_newer_version(current_version, ver):
            candidates.append((parse_semver(ver), tag))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def build_default_release_notes(
    version: str,
    commit_subjects: list[str],
) -> str:
    """Build standard Chinese release notes from commit subjects."""
    bullets = [f"- {subj.strip()}" for subj in commit_subjects if subj.strip()]
    if not bullets:
        bullets = [f"- 发布 LaplacePilot v{version} 常规优化与稳定性更新。"]
    changes_block = "\n".join(bullets)
    return (
        f"## LaplacePilot v{version}\n\n"
        f"### 本次更新\n"
        f"{changes_block}\n\n"
        f"### 使用方式\n"
        f"- **已有旧版用户**：打开软件后点击弹窗中的「立即下载并重启更新」，"
        f"将在保留 `data/` 剧本与配置的前提下自动升级。\n"
        f"- **新用户**：下载下方 `LaplacePilot-v{version}-win64.zip` 解压后双击 "
        f"`LaplacePilot.exe` 运行。\n"
    )


def load_or_generate_release_notes(
    git_exe: str,
    version: str,
    prev_tag: str | None,
    *,
    root: Path = ROOT,
    notes_file: Path = NOTES_FILE,
) -> tuple[str, bool]:
    """Load custom notes from `data/release_notes.md` if present, else generate from git log."""
    if notes_file.is_file():
        custom = notes_file.read_text(encoding="utf-8").strip()
        if custom:
            print(f"[notes] 使用自定义更新日志：{notes_file.relative_to(root)}")
            return custom + "\n", True

    rev_range = f"{prev_tag}..HEAD" if prev_tag else "HEAD~5..HEAD"
    proc = run_git(
        git_exe,
        ["log", rev_range, "--no-merges", "--pretty=format:%s"],
        root=root,
        check=False,
    )
    subjects = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not subjects:
        subj = run_git(git_exe, ["log", "-n", "1", "--pretty=format:%s"], root=root).stdout.strip()
        if subj:
            subjects = [subj]
    print(f"[notes] 自动从 {len(subjects)} 条提交记录生成更新日志。")
    return build_default_release_notes(version, subjects), False


def get_remote_tag_target_sha(
    git_exe: str,
    tag_name: str,
    *,
    root: Path = ROOT,
    proxy: str | None = None,
) -> str | None:
    """Return the commit SHA that remote tag `tag_name` points to, or None if absent."""
    proc = run_git(
        git_exe,
        [
            "ls-remote",
            "--tags",
            "origin",
            f"refs/tags/{tag_name}",
            f"refs/tags/{tag_name}^{{}}",
        ],
        root=root,
        proxy=proxy,
        use_proxy=True,
    )
    peeled_sha: str | None = None
    direct_sha: str | None = None
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        sha, ref = parts[0], parts[1]
        if ref == f"refs/tags/{tag_name}^{{}}":
            peeled_sha = sha
        elif ref == f"refs/tags/{tag_name}":
            direct_sha = sha
    return peeled_sha or direct_sha


def _parse_github_timestamp(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _github_get_json(url: str, *, proxy: str | None = None) -> dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "LaplacePilot-Release-Script",
    }
    with httpx.Client(
        proxy=proxy or None,
        timeout=20.0,
        follow_redirects=True,
        headers=headers,
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def find_successful_workflow_run(
    repo: str,
    workflow_name: str,
    *,
    head_sha: str | None = None,
    proxy: str | None = None,
) -> dict[str, Any] | None:
    """Return the newest completed successful run matching `workflow_name` (and `head_sha`)."""
    data = _github_get_json(
        f"https://api.github.com/repos/{repo}/actions/runs?per_page=15",
        proxy=proxy,
    )
    for run in data.get("workflow_runs") or []:
        if run.get("name") != workflow_name:
            continue
        if head_sha and run.get("head_sha") != head_sha:
            continue
        if run.get("status") == "completed" and run.get("conclusion") == "success":
            return run
    return None


def wait_for_workflow_run(
    repo: str,
    workflow_name: str,
    *,
    since_utc: datetime,
    head_sha: str | None = None,
    proxy: str | None = None,
    poll_interval: float = 8.0,
    timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    """Poll GitHub Actions until the triggered workflow completes successfully."""
    deadline = time.monotonic() + timeout_seconds
    earliest = since_utc - timedelta(seconds=30)
    last_status = ""

    while time.monotonic() < deadline:
        data = _github_get_json(
            f"https://api.github.com/repos/{repo}/actions/runs?per_page=15",
            proxy=proxy,
        )
        matched: dict[str, Any] | None = None
        for run in data.get("workflow_runs") or []:
            if run.get("name") != workflow_name:
                continue
            if head_sha and run.get("head_sha") != head_sha:
                continue
            created_at = _parse_github_timestamp(run.get("created_at"))
            if created_at is not None and created_at < earliest:
                continue
            matched = run
            break

        if matched is not None:
            status = str(matched.get("status") or "")
            conclusion = str(matched.get("conclusion") or "")
            run_id = matched.get("id")
            html_url = matched.get("html_url")
            state_line = f"{workflow_name} #{run_id}: status={status}, conclusion={conclusion or '-'}"
            if state_line != last_status:
                print(f"[ci] {state_line}")
                last_status = state_line
            if status == "completed":
                if conclusion != "success":
                    raise RuntimeError(
                        f"工作流 {workflow_name} 执行失败 (conclusion={conclusion}): {html_url}"
                    )
                return matched
        else:
            if last_status != "waiting":
                print(f"[ci] 等待 GitHub Actions 触发 {workflow_name}...")
                last_status = "waiting"

        time.sleep(poll_interval)

    raise RuntimeError(f"等待工作流 {workflow_name} 完成超时（>{int(timeout_seconds)}s）。")


def is_already_latest_public_release(
    repo: str,
    version: str,
    *,
    proxy: str | None = None,
) -> bool:
    """Return True if GitHub /releases/latest already serves vX.Y.Z with its Windows ZIP."""
    expected_tag = f"v{version}"
    expected_asset = f"LaplacePilot-v{version}-win64.zip"
    try:
        latest = _github_get_json(
            f"https://api.github.com/repos/{repo}/releases/latest",
            proxy=proxy,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return False
        raise
    if str(latest.get("tag_name") or "").strip() != expected_tag:
        return False
    asset_names = {str(a.get("name") or "") for a in (latest.get("assets") or [])}
    return expected_asset in asset_names


def run_stage1_draft(
    git_exe: str,
    repo: str,
    version: str,
    head_sha: str,
    *,
    root: Path = ROOT,
    proxy: str | None = None,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Push `main` and `vX.Y.Z` tag and wait for Windows Draft Release build.

    Returns `(workflow_run, reused_existing)`.
    """
    tag_name = f"v{version}"
    print("[stage1] 推送 main 分支到 origin...")
    run_git(git_exe, ["push", "origin", "main"], root=root, proxy=proxy, use_proxy=True)

    remote_tag_sha = get_remote_tag_target_sha(git_exe, tag_name, root=root, proxy=proxy)
    if not force_rebuild and remote_tag_sha == head_sha:
        existing_run = find_successful_workflow_run(
            repo, WORKFLOW_DRAFT_NAME, head_sha=head_sha, proxy=proxy
        )
        if existing_run is not None:
            print(
                f"[stage1] 远端 {tag_name} 已指向当前提交 {head_sha[:7]} 且草稿构建已成功，"
                f"直接复用：{existing_run.get('html_url')}"
            )
            return existing_run, True

    trigger_time = datetime.now(UTC)
    print(f"[stage1] 创建并推送标签 {tag_name} ({head_sha[:7]})...")
    run_git(
        git_exe,
        ["tag", "-f", "-a", tag_name, "-m", f"LaplacePilot {tag_name}"],
        root=root,
    )
    if remote_tag_sha is not None and remote_tag_sha != head_sha:
        print(f"[stage1] 清理远端旧标签 {tag_name} ({remote_tag_sha[:7]})...")
        run_git(
            git_exe,
            ["push", "origin", f":refs/tags/{tag_name}"],
            root=root,
            proxy=proxy,
            use_proxy=True,
        )
    run_git(git_exe, ["push", "origin", tag_name], root=root, proxy=proxy, use_proxy=True)

    run = wait_for_workflow_run(
        repo,
        WORKFLOW_DRAFT_NAME,
        since_utc=trigger_time,
        head_sha=head_sha,
        proxy=proxy,
        poll_interval=10.0,
        timeout_seconds=900.0,
    )
    print(f"[stage1] 草稿构建完成：{run.get('html_url')}")
    return run, False


def run_stage2_promote(
    git_exe: str,
    repo: str,
    version: str,
    notes: str,
    *,
    root: Path = ROOT,
    proxy: str | None = None,
) -> dict[str, Any]:
    """Push temporary `publish-vX.Y.Z` annotated tag to promote Draft to public Latest."""
    publish_tag = f"publish-v{version}"
    trigger_time = datetime.now(UTC)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".md",
        delete=False,
    ) as tmp:
        tmp.write(notes)
        tmp_path = Path(tmp.name)

    try:
        print(f"[stage2] 创建并推送转正标签 {publish_tag}...")
        run_git(
            git_exe,
            ["tag", "-f", "-a", publish_tag, "-F", str(tmp_path)],
            root=root,
        )
        run_git(
            git_exe,
            ["push", "origin", publish_tag],
            root=root,
            proxy=proxy,
            use_proxy=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        run_git(git_exe, ["tag", "-d", publish_tag], root=root, check=False)

    run = wait_for_workflow_run(
        repo,
        WORKFLOW_PUBLISH_NAME,
        since_utc=trigger_time,
        proxy=proxy,
        poll_interval=5.0,
        timeout_seconds=300.0,
    )
    print(f"[stage2] 草稿转正完成：{run.get('html_url')}")
    return run


async def _verify_live_update_async(
    repo: str,
    version: str,
    prev_version: str,
    *,
    proxy: str | None = None,
) -> tuple[Any, Any]:
    expected_asset = f"LaplacePilot-v{version}-win64.zip"
    last_error: str = ""
    for attempt in range(1, 5):
        old = await check_github_update(repo, current_version=prev_version, proxy=proxy)
        cur = await check_github_update(repo, current_version=version, proxy=proxy)
        if (
            old.has_update
            and old.latest_version == version
            and old.asset_name == expected_asset
            and old.download_url
            and not cur.has_update
        ):
            return old, cur
        last_error = (
            f"attempt={attempt}: old=(has_update={old.has_update}, latest={old.latest_version}, "
            f"asset={old.asset_name}), cur=(has_update={cur.has_update}, latest={cur.latest_version})"
        )
        if attempt < 4:
            await asyncio.sleep(3.0)
    raise RuntimeError(f"线上自动更新闭环校验失败：{last_error}")


def verify_live_update(
    repo: str,
    version: str,
    prev_version: str,
    *,
    proxy: str | None = None,
) -> None:
    """Verify live GitHub Latest Release and in-app auto-updater detection."""
    print(f"[verify] 校验线上自动更新接口（对比 {prev_version} -> {version}）...")
    old, cur = asyncio.run(
        _verify_live_update_async(repo, version, prev_version, proxy=proxy)
    )
    size_mb = old.asset_size / 1048576.0
    print(
        f"[verify] OLD ({prev_version}) -> has_update={old.has_update}, "
        f"latest={old.latest_version}, asset={old.asset_name} ({size_mb:.1f} MB)"
    )
    print(f"[verify] CUR ({version}) -> has_update={cur.has_update}, latest={cur.latest_version}")
    print(f"[verify] Release URL: {old.html_url}")
    print("LIVE RELEASE & AUTO-UPDATE VERIFIED!")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LaplacePilot 一键推全量发布脚本（草稿构建 → 自动转正 → 线上验活）"
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub 仓库 slug")
    parser.add_argument("--draft-only", action="store_true", help="仅执行阶段一（构建草稿包）")
    parser.add_argument(
        "--promote-only", action="store_true", help="仅执行阶段二（将已有草稿转正并验活）"
    )
    parser.add_argument("--force-rebuild", action="store_true", help="强制重新触发草稿构建")
    parser.add_argument("--dry-run", action="store_true", help="仅做环境/版本/登录态校验，不推送")
    parser.add_argument("--allow-branch", action="store_true", help="允许非 main 分支（调试用）")
    args = parser.parse_args(argv)

    if args.draft_only and args.promote_only:
        raise RuntimeError("--draft-only 与 --promote-only 不能同时指定")

    version = read_synced_version(ROOT)
    git_candidates = find_git_executables()
    primary_git = git_candidates[0]
    proxy = detect_windows_proxy()
    branch, head_sha = check_worktree_and_branch(
        primary_git, root=ROOT, allow_branch=args.allow_branch
    )
    prev_tag = find_previous_version_tag(primary_git, version, root=ROOT)
    prev_version = prev_tag.lstrip("vV") if prev_tag else "0.0.0"
    notes, used_custom_notes = load_or_generate_release_notes(
        primary_git, version, prev_tag, root=ROOT
    )

    print(f"[info] 版本: v{version} (上一版本: v{prev_version})")
    print(f"[info] 分支: {branch} @ {head_sha[:7]}")
    print(f"[info] 代理: {proxy or '直连（未启用系统代理）'}")

    git_exe = select_authenticated_git(git_candidates, root=ROOT, proxy=proxy)

    if args.dry_run:
        print("[dry-run] 预检全部通过，未执行任何远端推送。")
        return 0

    reused_existing_draft = False
    if not args.promote_only:
        _, reused_existing_draft = run_stage1_draft(
            git_exe,
            args.repo,
            version,
            head_sha,
            root=ROOT,
            proxy=proxy,
            force_rebuild=args.force_rebuild,
        )

    if args.draft_only:
        print(f"[done] 阶段一草稿构建完成：https://github.com/{args.repo}/releases")
        return 0

    if reused_existing_draft and is_already_latest_public_release(
        args.repo, version, proxy=proxy
    ):
        print(
            f"[stage2] v{version} 已是线上公开 Latest Release，跳过重复转正并直接执行验活。"
        )
    else:
        run_stage2_promote(
            git_exe,
            args.repo,
            version,
            notes,
            root=ROOT,
            proxy=proxy,
        )

    if used_custom_notes and NOTES_FILE.is_file():
        NOTES_FILE.unlink(missing_ok=True)
        print("[notes] 已清理临时更新日志文件 data/release_notes.md。")

    verify_live_update(args.repo, version, prev_version, proxy=proxy)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
