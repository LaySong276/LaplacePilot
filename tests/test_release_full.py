"""Unit tests for scripts/release_full.py ("推全量" release automation)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import release_full


def _make_version_tree(tmp_path: Path, versions: dict[str, str]) -> Path:
    (tmp_path / "backend").mkdir(parents=True, exist_ok=True)
    (tmp_path / "frontend").mkdir(parents=True, exist_ok=True)
    (tmp_path / "backend" / "__init__.py").write_text(
        f'__version__ = "{versions["init"]}"\n',
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "laplace-pilot"\nversion = "{versions["pyproject"]}"\n',
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "package.json").write_text(
        json.dumps({"name": "laplace-pilot-frontend", "version": versions["pkg"]}),
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "package-lock.json").write_text(
        json.dumps(
            {
                "name": "laplace-pilot-frontend",
                "version": versions["lock_top"],
                "packages": {"": {"version": versions["lock_root"]}},
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        ("   ", None),
        ("127.0.0.1:7890", "http://127.0.0.1:7890"),
        ("http://127.0.0.1:7890", "http://127.0.0.1:7890"),
        ("http=127.0.0.1:7890;https=127.0.0.1:7891", "http://127.0.0.1:7891"),
        ("socks=127.0.0.1:1080", "socks5://127.0.0.1:1080"),
        ("https=http://127.0.0.1:8080", "http://127.0.0.1:8080"),
    ],
)
def test_normalize_proxy_server(raw: str, expected: str | None) -> None:
    assert release_full.normalize_proxy_server(raw) == expected


def test_read_synced_version_ok(tmp_path: Path) -> None:
    root = _make_version_tree(
        tmp_path,
        {
            "init": "0.1.17",
            "pyproject": "0.1.17",
            "pkg": "0.1.17",
            "lock_top": "0.1.17",
            "lock_root": "0.1.17",
        },
    )
    assert release_full.read_synced_version(root) == "0.1.17"


def test_read_synced_version_mismatch_raises(tmp_path: Path) -> None:
    root = _make_version_tree(
        tmp_path,
        {
            "init": "0.1.17",
            "pyproject": "0.1.17",
            "pkg": "0.1.17",
            "lock_top": "0.1.16",
            "lock_root": "0.1.17",
        },
    )
    with pytest.raises(RuntimeError, match="版本号未同步"):
        release_full.read_synced_version(root)


def test_load_or_generate_release_notes_custom_file(tmp_path: Path) -> None:
    notes_path = tmp_path / "data" / "release_notes.md"
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text("## 自定义更新说明\n- 修复了若干问题\n", encoding="utf-8")

    notes, used_custom = release_full.load_or_generate_release_notes(
        "git",
        "0.1.17",
        "v0.1.16",
        root=tmp_path,
        notes_file=notes_path,
    )
    assert used_custom is True
    assert "## 自定义更新说明" in notes


def test_load_or_generate_release_notes_from_git_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[git_exe, *args],
            returncode=0,
            stdout="feat: add one-shot release script\nfix: handle proxy detection\n",
            stderr="",
        )

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    notes, used_custom = release_full.load_or_generate_release_notes(
        "git",
        "0.1.17",
        "v0.1.16",
        root=tmp_path,
        notes_file=tmp_path / "data" / "release_notes.md",
    )
    assert used_custom is False
    assert "## LaplacePilot v0.1.17" in notes
    assert "- feat: add one-shot release script" in notes
    assert "LaplacePilot-v0.1.17-win64.zip" in notes


def test_find_previous_version_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[git_exe, *args],
            returncode=0,
            stdout="v0.1.14\nv0.1.15\nv0.1.16\nv0.1.17\nv0.2.0\nnot-a-ver\n",
            stderr="",
        )

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    assert release_full.find_previous_version_tag("git", "0.1.17") == "v0.1.16"
    assert release_full.find_previous_version_tag("git", "0.1.14") is None


def test_select_authenticated_git_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        calls.append(git_exe)
        if git_exe == "git-a":
            return subprocess.CompletedProcess(
                args=[git_exe, *args], returncode=128, stdout="", stderr="auth failed"
            )
        return subprocess.CompletedProcess(args=[git_exe, *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    selected = release_full.select_authenticated_git(["git-a", "git-b"])
    assert selected == "git-b"
    assert calls == ["git-a", "git-b"]


def test_select_authenticated_git_all_fail_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[git_exe, *args], returncode=128, stdout="", stderr="fatal: Authentication failed"
        )

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    with pytest.raises(RuntimeError, match="GitHub 登录态或网络校验失败"):
        release_full.select_authenticated_git(["git-a"])


def test_run_stage1_draft_reuses_existing_run(monkeypatch: pytest.MonkeyPatch) -> None:
    git_calls: list[list[str]] = []

    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        git_calls.append(args)
        return subprocess.CompletedProcess(args=[git_exe, *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    monkeypatch.setattr(release_full, "get_remote_tag_target_sha", lambda *a, **kw: "abc1234")
    monkeypatch.setattr(
        release_full,
        "find_successful_workflow_run",
        lambda *a, **kw: {"id": 99, "html_url": "https://example.com/runs/99"},
    )

    run, reused = release_full.run_stage1_draft("git", "owner/repo", "0.1.17", "abc1234")
    assert reused is True
    assert run["id"] == 99
    assert git_calls == [["push", "origin", "main"]]


def test_run_stage2_promote_cleans_local_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    git_calls: list[list[str]] = []

    def fake_run_git(
        git_exe: str, args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        git_calls.append(args)
        return subprocess.CompletedProcess(args=[git_exe, *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(release_full, "run_git", fake_run_git)
    monkeypatch.setattr(
        release_full,
        "wait_for_workflow_run",
        lambda *a, **kw: {"id": 100, "html_url": "https://example.com/runs/100"},
    )

    run = release_full.run_stage2_promote(
        "git",
        "owner/repo",
        "0.1.17",
        "## LaplacePilot v0.1.17\n",
    )
    assert run["id"] == 100
    assert git_calls[0][:4] == ["tag", "-f", "-a", "publish-v0.1.17"]
    assert git_calls[0][4] == "-F"
    assert git_calls[1] == ["push", "origin", "publish-v0.1.17"]
    assert git_calls[2] == ["tag", "-d", "publish-v0.1.17"]
