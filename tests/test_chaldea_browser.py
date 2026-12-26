"""Unit and API tests for embedded Chaldea browser manager, IP detection, and share capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.chaldea_browser import (
    ChaldeaBrowserManager,
    IpRegionResult,
    detect_default_chaldea_site,
    extract_chaldea_share_from_text,
    resolve_chaldea_url,
)
from backend.core.laplace.models import BattlePlan
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


@pytest.mark.asyncio
async def test_detect_default_chaldea_site_cn_global_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_cls = httpx.AsyncClient

    def _mock_client_factory(handler: Any) -> Any:
        transport = httpx.MockTransport(handler)

        def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = transport
            return orig_cls(*args, **kwargs)

        return _factory

    # 1. CN IP -> cn mirror
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _mock_client_factory(
            lambda req: httpx.Response(200, json={"ip": "1.2.3.4", "country": "CN"})
        ),
    )
    res_cn = await detect_default_chaldea_site()
    assert res_cn.default_site == "cn"
    assert res_cn.country_code == "CN"
    assert res_cn.detected is True

    # 2. Non-CN IP (JP) -> global site
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _mock_client_factory(
            lambda req: httpx.Response(200, json={"ip": "8.8.8.8", "country": "JP"})
        ),
    )
    res_jp = await detect_default_chaldea_site()
    assert res_jp.default_site == "global"
    assert res_jp.country_code == "JP"
    assert res_jp.detected is True

    # 3. Network failure -> fallback to cn mirror
    def _fail_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client_factory(_fail_handler))
    res_fail = await detect_default_chaldea_site()
    assert res_fail.default_site == "cn"
    assert res_fail.country_code is None
    assert res_fail.detected is False


def test_extract_chaldea_share_from_text() -> None:
    # Full ?data= share link
    full = extract_chaldea_share_from_text(SAMPLE_SHARE_URL)
    assert full is not None
    assert full.kind == "data"
    assert full.turns_count == 3
    assert full.share_input == SAMPLE_SHARE_URL

    # Embedded in surrounding chat/notes text
    embedded = extract_chaldea_share_from_text(f"这是我的3T队伍 {SAMPLE_SHARE_URL} 快来试试")
    assert embedded is not None
    assert embedded.kind == "data"
    assert embedded.share_input == SAMPLE_SHARE_URL

    # Short link ?id=
    short = extract_chaldea_share_from_text(
        "https://link.chaldea.center/laplace/share?id=111875"
    )
    assert short is not None
    assert short.kind == "short_id"
    assert short.share_id == 111875

    # Unrelated URLs or invalid data are ignored
    assert extract_chaldea_share_from_text("https://example.com/laplace/share?id=123") is None
    assert extract_chaldea_share_from_text("https://link.chaldea.center/laplace/share?data=bad") is None
    assert extract_chaldea_share_from_text("普通文本") is None


def test_chaldea_browser_manager_clipboard_capture_and_dismiss(tmp_path: Path) -> None:
    clipboard_state = {"text": SAMPLE_SHARE_URL}
    events: list[dict[str, Any]] = []

    mgr = ChaldeaBrowserManager(
        on_share_captured=events.append,
        clipboard_reader=lambda: clipboard_state["text"],
        profile_dir=tmp_path / "profile",
    )
    # Set baseline so pre-existing clipboard doesn't trigger immediately
    mgr._last_seen_clipboard = clipboard_state["text"]
    assert mgr.poll_clipboard_once() is None
    assert mgr.status()["pending_share"] is None

    # Copying a new Chaldea short link triggers capture + event
    clipboard_state["text"] = "https://link.chaldea.center/laplace/share?id=223344"
    captured = mgr.poll_clipboard_once()
    assert captured is not None
    assert captured.kind == "short_id"
    assert captured.share_id == 223344
    assert len(events) == 1
    assert events[0]["type"] == "chaldea_share_detected"
    assert mgr.status()["pending_share"]["share_id"] == 223344

    # Dismissing clears pending_share and ignores the same link if copied again
    mgr.dismiss_pending_share(captured.capture_id)
    assert mgr.status()["pending_share"] is None
    clipboard_state["text"] = "other text"
    assert mgr.poll_clipboard_once() is None
    clipboard_state["text"] = "https://link.chaldea.center/laplace/share?id=223344"
    assert mgr.poll_clipboard_once() is None


def test_chaldea_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)

    async def _fake_detect(proxy: str | None = None, timeout: float = 2.5) -> IpRegionResult:
        return IpRegionResult(
            default_site="global",
            country_code="JP",
            detected=True,
            source="mock",
        )

    monkeypatch.setattr("backend.api.app.detect_default_chaldea_site", _fake_detect)

    # Detect site updates default to global
    r = client.get("/api/chaldea/detect-site")
    assert r.status_code == 200
    body = r.json()
    assert body["current_site"] == "global"
    assert body["ip_region"]["country_code"] == "JP"

    # Switch site manually to CN
    r = client.post("/api/chaldea/switch-site", json={"site": "cn"})
    assert r.status_code == 200
    assert r.json()["current_site"] == "cn"
    assert r.json()["current_url"] == "https://cn.chaldea.center"

    # Dismiss share endpoint works cleanly even when none pending
    r = client.post("/api/chaldea/dismiss-share", json={})
    assert r.status_code == 200
    assert r.json()["pending_share"] is None


def test_resolve_chaldea_url_rewrites_host_to_active_mirror() -> None:
    # Empty or non-Chaldea URL falls back to site root
    assert resolve_chaldea_url("cn", None) == "https://cn.chaldea.center"
    assert resolve_chaldea_url("global", "") == "https://chaldea.center"
    assert resolve_chaldea_url("cn", "https://example.com/laplace/share?id=1") == (
        "https://cn.chaldea.center"
    )

    # Full ?data= link preserves path & query while switching to chosen mirror
    cn_full = resolve_chaldea_url("cn", SAMPLE_SHARE_URL)
    assert cn_full.startswith("https://cn.chaldea.center/laplace/share?data=")
    assert "questId=94164108" in cn_full
    global_full = resolve_chaldea_url("global", SAMPLE_SHARE_URL)
    assert global_full.startswith("https://chaldea.center/laplace/share?data=")
    assert "enemyHash=1_0647_b3119b3" in global_full

    # Short ?id= link & hash route
    assert (
        resolve_chaldea_url("cn", "https://link.chaldea.center/laplace/share?id=111875")
        == "https://cn.chaldea.center/laplace/share?id=111875"
    )
    assert (
        resolve_chaldea_url("global", "https://cn.chaldea.center/#/laplace/share?id=111875")
        == "https://chaldea.center/#/laplace/share?id=111875"
    )

    # /teams/<id> API or web link normalizes to /laplace/share?id=<id>
    assert (
        resolve_chaldea_url("cn", "https://api.chaldea.center/api/v1/teams/111875")
        == "https://cn.chaldea.center/laplace/share?id=111875"
    )


def test_chaldea_manager_opens_plan_share_url_and_preserves_live_edits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    created_windows: list[Any] = []

    class _FakeEventHook:
        def __init__(self) -> None:
            self.handlers: list[Any] = []

        def __iadd__(self, fn: Any) -> Any:
            self.handlers.append(fn)
            return self

    class _FakeEvents:
        def __init__(self) -> None:
            self.closing = _FakeEventHook()

    class _FakeWindow:
        def __init__(self, title: str, url: str) -> None:
            self.title = title
            self.url = url
            self.events = _FakeEvents()
            self.loaded_urls: list[str] = []
            self.titles: list[str] = [title]
            self.show_count = 0
            self.restore_count = 0
            self.hide_count = 0

        def load_url(self, url: str) -> None:
            self.url = url
            self.loaded_urls.append(url)

        def set_title(self, title: str) -> None:
            self.title = title
            self.titles.append(title)

        def show(self) -> None:
            self.show_count += 1

        def restore(self) -> None:
            self.restore_count += 1

        def hide(self) -> None:
            self.hide_count += 1

        def destroy(self) -> None:
            pass

    fake_webview = types.SimpleNamespace(
        create_window=lambda **kwargs: (
            created_windows.append(_FakeWindow(kwargs["title"], kwargs["url"]))
            or created_windows[-1]
        )
    )
    monkeypatch.setitem(sys.modules, "webview", fake_webview)

    clipboard = {"text": ""}
    mgr = ChaldeaBrowserManager(
        clipboard_reader=lambda: clipboard["text"],
        profile_dir=tmp_path / "profile",
    )
    mgr.set_webview_enabled(True)

    try:
        # 1. Opening with an imported plan's share link creates window directly at that URL
        st = mgr.open_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=111875",
        )
        assert len(created_windows) == 1
        win = created_windows[0]
        assert win.url == "https://cn.chaldea.center/laplace/share?id=111875"
        assert st["current_url"] == "https://cn.chaldea.center/laplace/share?id=111875"
        assert win.loaded_urls == []

        # 2. Focusing again with same site & same share link does NOT reload
        mgr.open_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=111875",
        )
        assert win.loaded_urls == []
        assert win.show_count == 1
        assert win.restore_count == 1

        # 3. Switching to another imported plan navigates to the new share link
        mgr.open_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=223344",
        )
        assert win.loaded_urls == ["https://cn.chaldea.center/laplace/share?id=223344"]

        # 4. Switching site while open reloads onto new mirror with same share link & updates title
        st = mgr.switch_site("global")
        assert st["current_site"] == "global"
        assert st["current_url"] == "https://chaldea.center/laplace/share?id=223344"
        assert win.loaded_urls[-1] == "https://chaldea.center/laplace/share?id=223344"
        assert "海外主站" in win.title

        # 5. Share captured during live session won't force-reload when clicking "切回 Chaldea"
        clipboard["text"] = "https://link.chaldea.center/laplace/share?id=556677"
        captured = mgr.poll_clipboard_once()
        assert captured is not None
        prev_loads = len(win.loaded_urls)
        mgr.open_window(
            site="global",
            share_url="https://link.chaldea.center/laplace/share?id=556677",
        )
        assert len(win.loaded_urls) == prev_loads

        # 6. Clearing plan share_url=None navigates back to site root
        mgr.open_window(site="global", share_url=None)
        assert win.loaded_urls[-1] == "https://chaldea.center"
    finally:
        mgr.shutdown()


def test_chaldea_api_open_resolves_plan_source_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    ctx = app.state.ctx
    saved = ctx.plan_store.save(
        BattlePlan(
            name="测试3T编队",
            server="JP",
            source_url="https://link.chaldea.center/laplace/share?id=111875",
        )
    )
    opened_urls: list[str] = []

    def _fake_fallback(url: str, *, relaunch: bool) -> None:
        opened_urls.append(url)

    monkeypatch.setattr(ctx.chaldea_browser, "_open_fallback_browser_locked", _fake_fallback)
    client = TestClient(app)

    try:
        # Open via plan_id -> backend looks up plan.source_url and rewrites to active mirror
        r = client.post("/api/chaldea/open", json={"site": "cn", "plan_id": saved.plan_id})
        assert r.status_code == 200
        body = r.json()
        assert body["current_url"] == "https://cn.chaldea.center/laplace/share?id=111875"
        assert opened_urls == ["https://cn.chaldea.center/laplace/share?id=111875"]

        # Switch site to global with plan_id -> preserves share link on global mirror
        r = client.post("/api/chaldea/switch-site", json={"site": "global", "plan_id": saved.plan_id})
        assert r.status_code == 200
        assert r.json()["current_url"] == "https://chaldea.center/laplace/share?id=111875"
        assert opened_urls[-1] == "https://chaldea.center/laplace/share?id=111875"
    finally:
        ctx.chaldea_browser.shutdown()


def test_chaldea_manager_background_preload_focus_restore_and_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    created_windows: list[Any] = []

    class _FakeEventHook:
        def __init__(self) -> None:
            self.handlers: list[Any] = []

        def __iadd__(self, fn: Any) -> Any:
            self.handlers.append(fn)
            return self

        def fire(self) -> list[Any]:
            return [fn() for fn in list(self.handlers)]

    class _FakeEvents:
        def __init__(self) -> None:
            self.closing = _FakeEventHook()
            self.loaded = _FakeEventHook()

    class _FakeWindow:
        def __init__(self, kwargs: dict[str, Any]) -> None:
            self.title = kwargs["title"]
            self.url = kwargs["url"]
            self.hidden = kwargs.get("hidden", False)
            self.focus = kwargs.get("focus", True)
            self.events = _FakeEvents()
            self.loaded_urls: list[str] = []
            self.show_count = 0
            self.restore_count = 0
            self.destroyed = False

        def load_url(self, url: str) -> None:
            self.url = url
            self.loaded_urls.append(url)

        def set_title(self, title: str) -> None:
            self.title = title

        def show(self) -> None:
            self.show_count += 1

        def restore(self) -> None:
            self.restore_count += 1

        def hide(self) -> None:
            pass

        def destroy(self) -> None:
            results = self.events.closing.fire()
            if all(res is not False for res in results):
                self.destroyed = True

    fake_webview = types.SimpleNamespace(
        create_window=lambda **kwargs: (
            created_windows.append(_FakeWindow(kwargs)) or created_windows[-1]
        )
    )
    monkeypatch.setitem(sys.modules, "webview", fake_webview)

    mgr = ChaldeaBrowserManager(
        clipboard_reader=lambda: "",
        profile_dir=tmp_path / "profile",
    )

    try:
        # 1. Fallback browser_app mode: preload is a strict no-op
        st = mgr.preload_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=111875",
        )
        assert st["preload_state"] == "idle"
        assert len(created_windows) == 0

        # 2. WebView mode: creates hidden non-activating window without starting clipboard watcher
        mgr.set_webview_enabled(True)
        st = mgr.preload_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=111875",
        )
        assert len(created_windows) == 1
        win = created_windows[0]
        assert win.hidden is True
        assert win.focus is False
        assert win.url == "https://cn.chaldea.center/laplace/share?id=111875"
        assert st["is_open"] is False
        assert st["preload_state"] == "loading"
        assert st["preloaded_url"] == "https://cn.chaldea.center/laplace/share?id=111875"
        assert mgr._watcher_thread is None

        # Loaded event marks preload ready
        win.events.loaded.fire()
        assert mgr.status()["preload_state"] == "ready"

        # Same URL preload is a no-op
        mgr.preload_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=111875",
        )
        assert win.loaded_urls == []

        # New plan share URL silently navigates hidden window
        st = mgr.preload_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=223344",
        )
        assert st["is_open"] is False
        assert st["preload_state"] == "loading"
        assert win.loaded_urls == ["https://cn.chaldea.center/laplace/share?id=223344"]
        assert win.show_count == 0
        win.events.loaded.fire()
        assert mgr.status()["preload_state"] == "ready"

        # 3. Opening the preloaded window restores focus capability and shows without reloading
        st = mgr.open_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=223344",
        )
        assert st["is_open"] is True
        assert win.focus is True
        assert win.show_count == 1
        assert win.restore_count == 1
        assert win.loaded_urls == ["https://cn.chaldea.center/laplace/share?id=223344"]

        # Preload while open never hijacks active user window
        mgr.preload_window(
            site="cn",
            share_url="https://link.chaldea.center/laplace/share?id=999999",
        )
        assert win.loaded_urls == ["https://cn.chaldea.center/laplace/share?id=223344"]

        # 4. Closing hides window, and release_hidden_preload destroys it cleanly to free RAM
        mgr.close_window()
        st = mgr.release_hidden_preload()
        assert win.destroyed is True
        assert st["preload_state"] == "idle"
        assert st["preloaded_url"] is None
    finally:
        mgr.shutdown()


def test_chaldea_api_preload_defers_while_farming_and_releases_when_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    app = create_app(AppSettings(data_dir=tmp_path))
    ctx = app.state.ctx
    ctx.chaldea_browser.set_webview_enabled(True)
    saved = ctx.plan_store.save(
        BattlePlan(
            name="预载测试编队",
            server="JP",
            source_url="https://link.chaldea.center/laplace/share?id=334455",
        )
    )

    preloaded_calls: list[str] = []
    released_calls: list[bool] = []

    def _fake_preload(url: str, *, update_title: bool = False) -> None:
        preloaded_calls.append(url)
        ctx.chaldea_browser._window = object()
        ctx.chaldea_browser._preload_state = "ready"

    orig_release = ctx.chaldea_browser.release_hidden_preload

    def _spy_release() -> dict[str, Any]:
        released_calls.append(True)
        ctx.chaldea_browser._window = None
        return orig_release()

    monkeypatch.setattr(ctx.chaldea_browser, "_preload_pywebview_locked", _fake_preload)
    monkeypatch.setattr(ctx.chaldea_browser, "release_hidden_preload", _spy_release)

    class _FakeRunner:
        def __init__(self, running: bool) -> None:
            self.running = running

        def is_running(self) -> bool:
            return self.running

        def status(self) -> Any:
            from backend.core.engine import EngineStatus

            return EngineStatus(state="running" if self.running else "finished")

    fake_runner = _FakeRunner(running=True)
    ctx.runner = fake_runner  # type: ignore[assignment]

    client = TestClient(app)
    try:
        # 1. While farming is active, preload is deferred and does not touch WebView
        r = client.post("/api/chaldea/preload", json={"site": "cn", "plan_id": saved.plan_id})
        assert r.status_code == 200
        assert r.json()["preload_state"] == "deferred"
        assert preloaded_calls == []

        # 2. When farming finishes, deferred preload executes automatically
        fake_runner.running = False
        ctx._handle_runner_event({"type": "status", "status": {"state": "finished"}})
        deadline = time.monotonic() + 2.0
        while not preloaded_calls and time.monotonic() < deadline:
            time.sleep(0.02)
        assert preloaded_calls == ["https://cn.chaldea.center/laplace/share?id=334455"]

        # 3. Switching site while hidden & preloaded updates hidden window to global mirror
        r = client.post(
            "/api/chaldea/switch-site",
            json={"site": "global", "plan_id": saved.plan_id},
        )
        assert r.status_code == 200
        assert preloaded_calls[-1] == "https://chaldea.center/laplace/share?id=334455"

        # 4. Disabling preload_chaldea_browser in settings releases hidden window immediately
        current_settings = client.get("/api/settings").json()
        current_settings["preload_chaldea_browser"] = False
        r = client.put("/api/settings", json=current_settings)
        assert r.status_code == 200
        assert r.json()["preload_chaldea_browser"] is False
        assert len(released_calls) == 1

        # 5. Further preload requests are ignored while disabled
        prev_count = len(preloaded_calls)
        r = client.post("/api/chaldea/preload", json={"site": "cn", "plan_id": saved.plan_id})
        assert r.status_code == 200
        assert len(preloaded_calls) == prev_count
    finally:
        ctx.chaldea_browser.shutdown()
