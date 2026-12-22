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
)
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
