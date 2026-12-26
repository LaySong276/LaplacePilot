"""Chaldea Web simulator subwindow launcher, IP geo-routing, and clipboard share capture."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from backend.config import WRITABLE_ROOT
from backend.core.laplace.decoder import (
    LaplaceDecodeError,
    decode_laplace_share,
    extract_chaldea_share_id,
)

logger = logging.getLogger(__name__)

ChaldeaSite = Literal["cn", "global"]
ChaldeaPreloadState = Literal["idle", "loading", "ready", "deferred"]

CHALDEA_SITE_URLS: dict[ChaldeaSite, str] = {
    "cn": "https://cn.chaldea.center",
    "global": "https://chaldea.center",
}

CHALDEA_SITE_LABELS: dict[ChaldeaSite, str] = {
    "cn": "国内镜像 (cn.chaldea.center)",
    "global": "海外主站 (chaldea.center)",
}

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>]+")
_CHALDEA_HOSTS = {
    "chaldea.center",
    "cn.chaldea.center",
    "link.chaldea.center",
    "api.chaldea.center",
}

_UNSET: Any = object()


def normalize_chaldea_share_url(url: str | None) -> str | None:
    """Validate and clean a Chaldea share URL, returning None if not a valid Chaldea link."""
    raw = (url or "").strip()
    if not raw:
        return None

    candidate = raw
    if not candidate.startswith(("http://", "https://")):
        matches = _URL_IN_TEXT_RE.findall(candidate)
        if not matches:
            return None
        candidate = matches[0]
    candidate = candidate.rstrip(".,;:!?)]}>\"'")

    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host not in _CHALDEA_HOSTS and not host.endswith(".chaldea.center"):
        return None
    return candidate


def resolve_chaldea_url(site: ChaldeaSite, share_url: str | None = None) -> str:
    """Resolve the target Chaldea web URL for a site mirror and optional plan share link.

    Rewrites the share link host to the active site mirror (`cn.chaldea.center` or
    `chaldea.center`) while preserving path, query, and fragment so that:
    - Domestic / Global site selection is always respected;
    - IndexedDB / Service Worker cache (FGO database) stays on the same origin.
    """
    base_url = CHALDEA_SITE_URLS[site]
    cleaned = normalize_chaldea_share_url(share_url)
    if not cleaned:
        return base_url

    parsed = urllib.parse.urlparse(cleaned)
    base_parsed = urllib.parse.urlparse(base_url)

    # Normalize `/teams/<id>` or `/api/v1/teams/<id>` links into the web share route.
    qs = urllib.parse.parse_qs(parsed.query)
    if not qs.get("data") and not qs.get("id"):
        share_id = extract_chaldea_share_id(cleaned)
        if share_id is not None:
            return f"{base_url}/laplace/share?id={share_id}"

    path = parsed.path or ""
    if not path and not parsed.query and not parsed.fragment:
        return base_url

    return urllib.parse.urlunparse(
        (
            base_parsed.scheme,
            base_parsed.netloc,
            path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )

# Fast, keyless IP country-code lookup endpoints (tried in order with short timeout).
_IP_GEO_ENDPOINTS: tuple[tuple[str, Literal["json_country", "plain"]], ...] = (
    ("https://api.country.is/", "json_country"),
    ("https://ipapi.co/country/", "plain"),
    ("https://ifconfig.co/country-iso", "plain"),
)


@dataclass
class IpRegionResult:
    """Result of IP geolocation used to choose default Chaldea site."""

    default_site: ChaldeaSite = "cn"
    country_code: str | None = None
    detected: bool = False
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_site": self.default_site,
            "country_code": self.country_code,
            "detected": self.detected,
            "source": self.source,
        }


@dataclass
class CapturedChaldeaShare:
    """A Chaldea Laplace share link captured from the user's clipboard."""

    capture_id: str
    share_input: str
    kind: Literal["data", "short_id"]
    share_id: int | None = None
    quest_id: int | None = None
    turns_count: int | None = None
    detected_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "capture_id": self.capture_id,
            "share_input": self.share_input,
            "kind": self.kind,
            "share_id": self.share_id,
            "quest_id": self.quest_id,
            "turns_count": self.turns_count,
            "detected_at": self.detected_at,
        }


def _normalize_country_code(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper()
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return None


async def detect_default_chaldea_site(
    proxy: str | None = None,
    timeout: float = 2.5,
) -> IpRegionResult:
    """Detect user's IP country to select default Chaldea site.

    - China Mainland (`CN`) -> `"cn"` (`https://cn.chaldea.center`)
    - Other regions -> `"global"` (`https://chaldea.center`)
    - Detection failure / offline -> fallback to `"cn"`
    """
    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(timeout),
        "follow_redirects": True,
        "headers": {"User-Agent": "LaplacePilot"},
    }
    if proxy:
        client_kwargs["proxy"] = proxy

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            for url, mode in _IP_GEO_ENDPOINTS:
                try:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        continue
                    code: str | None = None
                    if mode == "json_country":
                        payload = resp.json()
                        if isinstance(payload, dict):
                            code = _normalize_country_code(str(payload.get("country") or ""))
                    else:
                        code = _normalize_country_code(resp.text)
                    if code:
                        site: ChaldeaSite = "cn" if code == "CN" else "global"
                        return IpRegionResult(
                            default_site=site,
                            country_code=code,
                            detected=True,
                            source=url,
                        )
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    logger.debug("IP geo probe %s failed: %s", url, exc)
                    continue
    except (httpx.HTTPError, ValueError, OSError) as exc:
        logger.debug("IP geo detection failed: %s", exc)

    return IpRegionResult(default_site="cn", country_code=None, detected=False, source=None)


def extract_chaldea_share_from_text(text: str) -> CapturedChaldeaShare | None:
    """Validate and extract a Chaldea Laplace share link from clipboard text."""
    raw = (text or "").strip()
    if not raw or len(raw) > 20000:
        return None

    candidates: list[str] = []
    if raw.startswith(("http://", "https://")):
        candidates.append(raw)
    else:
        candidates.extend(_URL_IN_TEXT_RE.findall(raw))

    for candidate in candidates:
        cleaned = candidate.rstrip(".,;:!?)]}>\"'")
        parsed = urllib.parse.urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if host not in _CHALDEA_HOSTS and not host.endswith(".chaldea.center"):
            continue

        qs = urllib.parse.parse_qs(parsed.query)
        capture_id = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]

        # Case 1: Full `?data=...` payload
        if qs.get("data"):
            try:
                share_data = decode_laplace_share(cleaned)
            except LaplaceDecodeError:
                continue
            turns_count = sum(1 for act in share_data.actions if act.type == "attack")
            return CapturedChaldeaShare(
                capture_id=capture_id,
                share_input=cleaned,
                kind="data",
                quest_id=share_data.quest.id if share_data.quest else None,
                turns_count=turns_count or None,
                detected_at=time.time(),
            )

        # Case 2: Short link `?id=111875` or `/teams/111875`
        share_id = extract_chaldea_share_id(cleaned)
        if share_id is not None:
            return CapturedChaldeaShare(
                capture_id=capture_id,
                share_input=cleaned,
                kind="short_id",
                share_id=share_id,
                detected_at=time.time(),
            )

    return None


def read_windows_clipboard_text() -> str | None:
    """Read Unicode text from the Windows clipboard using Win32 API (zero external deps)."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL

    if not user32.OpenClipboard(None):
        return None
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    except Exception:  # noqa: BLE001
        return None
    finally:
        user32.CloseClipboard()


def _find_chromium_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def _restore_window_focus_capability(win: Any) -> None:
    """Clear WS_EX_NOACTIVATE set by `focus=False` before showing a preloaded window."""
    try:
        if getattr(win, "focus", True) is False:
            win.focus = True
        native = getattr(win, "native", None)
        if os.name == "nt" and native is not None and hasattr(native, "Handle"):
            import ctypes

            hwnd = native.Handle.ToInt32()
            gwl_exstyle = -20
            ws_ex_noactivate = 0x08000000
            user32 = ctypes.windll.user32
            cur_style = user32.GetWindowLongW(hwnd, gwl_exstyle)
            if cur_style & ws_ex_noactivate:
                user32.SetWindowLongW(hwnd, gwl_exstyle, cur_style & ~ws_ex_noactivate)
    except Exception:
        logger.debug("Failed to clear WS_EX_NOACTIVATE on Chaldea window", exc_info=True)


class ChaldeaBrowserManager:
    """Manages the embedded Chaldea WebView subwindow and clipboard share watcher."""

    def __init__(
        self,
        *,
        on_share_captured: Callable[[dict[str, Any]], None] | None = None,
        clipboard_reader: Callable[[], str | None] = read_windows_clipboard_text,
        profile_dir: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._on_share_captured = on_share_captured
        self._clipboard_reader = clipboard_reader
        self._profile_dir = profile_dir or (WRITABLE_ROOT / "data" / "chaldea_browser_profile")

        self._webview_enabled = False
        self._window: Any = None
        self._fallback_proc: subprocess.Popen[bytes] | None = None
        self._is_open = False
        self._current_site: ChaldeaSite = "cn"
        self._target_share_url: str | None = None
        self._loaded_url: str | None = None
        self._preload_state: ChaldeaPreloadState = "idle"
        self._deferred_preload: tuple[ChaldeaSite | None, str | None] | None = None
        self._allowing_destroy = False
        self._session_captured_urls: set[str] = set()
        self._shutting_down = False

        self._ip_region: IpRegionResult | None = None
        self._pending_share: CapturedChaldeaShare | None = None
        self._last_seen_clipboard: str | None = None
        self._dismissed_capture_ids: set[str] = set()

        self._watcher_stop = threading.Event()
        self._watcher_thread: threading.Thread | None = None

    def set_webview_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._webview_enabled = enabled

    def set_ip_region(self, result: IpRegionResult) -> None:
        with self._lock:
            self._ip_region = result

    def ip_region(self) -> IpRegionResult | None:
        with self._lock:
            return self._ip_region

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._fallback_proc is not None and self._fallback_proc.poll() is not None:
                self._fallback_proc = None
                self._is_open = False
                self._loaded_url = None
                self._session_captured_urls.clear()
                self._stop_watcher_locked()
            current_url = resolve_chaldea_url(self._current_site, self._target_share_url)
            return {
                "is_open": self._is_open,
                "current_site": self._current_site,
                "current_url": current_url,
                "target_share_url": self._target_share_url,
                "preload_state": self._preload_state,
                "preloaded_url": self._loaded_url if self._window is not None else None,
                "mode": "webview" if self._webview_enabled else "browser_app",
                "ip_region": self._ip_region.to_dict() if self._ip_region else None,
                "pending_share": self._pending_share.to_dict() if self._pending_share else None,
                "sites": [
                    {"id": site_id, "label": CHALDEA_SITE_LABELS[site_id], "url": url}
                    for site_id, url in CHALDEA_SITE_URLS.items()
                ],
            }

    def defer_preload(
        self,
        site: ChaldeaSite | None = None,
        *,
        share_url: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Record a preload request to run later (e.g., once farming finishes)."""
        with self._lock:
            target_site: ChaldeaSite = site or (
                self._ip_region.default_site if self._ip_region else self._current_site
            )
            if share_url is not _UNSET:
                self._target_share_url = normalize_chaldea_share_url(share_url)
            self._deferred_preload = (target_site, self._target_share_url)
            if not self._is_open and self._preload_state != "ready":
                self._preload_state = "deferred"
            return self.status()

    def take_deferred_preload(self) -> tuple[ChaldeaSite | None, str | None] | None:
        """Consume and return any pending deferred preload request."""
        with self._lock:
            pending = self._deferred_preload
            self._deferred_preload = None
            return pending

    def preload_window(
        self,
        site: ChaldeaSite | None = None,
        *,
        share_url: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Silently create or navigate a hidden WebView2 window without stealing focus.

        No-op when:
        - Running in fallback external browser mode (`not self._webview_enabled`);
        - The Chaldea window is currently visible/open (`self._is_open`);
        - The hidden window has already loaded the exact target URL.
        """
        with self._lock:
            if self._shutting_down or not self._webview_enabled or self._is_open:
                return self.status()

            target_site: ChaldeaSite = site or (
                self._ip_region.default_site if self._ip_region else self._current_site
            )
            if share_url is not _UNSET:
                self._target_share_url = normalize_chaldea_share_url(share_url)

            url = resolve_chaldea_url(target_site, self._target_share_url)
            site_changed = target_site != self._current_site
            self._current_site = target_site
            self._deferred_preload = None

            if self._window is not None and self._loaded_url == url:
                return self.status()

            self._preload_state = "loading"
            self._preload_pywebview_locked(url, update_title=site_changed)
            self._loaded_url = url
            return self.status()

    def release_hidden_preload(self) -> dict[str, Any]:
        """Destroy a hidden preloaded window (e.g. when user disables preloading) to free RAM."""
        win: Any = None
        with self._lock:
            self._deferred_preload = None
            if self._is_open:
                return self.status()
            win = self._window
            self._window = None
            self._loaded_url = None
            self._preload_state = "idle"
            if win is not None:
                self._allowing_destroy = True

        if win is not None:
            try:
                win.destroy()
            except Exception:
                logger.debug("Failed to destroy hidden preloaded Chaldea window", exc_info=True)
            finally:
                with self._lock:
                    self._allowing_destroy = False
        return self.status()

    def open_window(
        self,
        site: ChaldeaSite | None = None,
        *,
        share_url: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Open (or focus/switch) the Chaldea simulator window and start clipboard capture."""
        with self._lock:
            target_site: ChaldeaSite = site or (
                self._ip_region.default_site if self._ip_region else self._current_site
            )
            if share_url is not _UNSET:
                self._target_share_url = normalize_chaldea_share_url(share_url)

            url = resolve_chaldea_url(target_site, self._target_share_url)
            site_changed = target_site != self._current_site
            url_changed = self._loaded_url is not None and url != self._loaded_url
            captured_in_live_session = (
                self._is_open
                and self._target_share_url is not None
                and self._target_share_url in self._session_captured_urls
            )
            should_navigate = site_changed or (url_changed and not captured_in_live_session)
            self._current_site = target_site
            self._deferred_preload = None

            if self._webview_enabled:
                if should_navigate or self._window is None:
                    self._preload_state = "loading"
                self._open_pywebview_locked(
                    url,
                    reload_url=should_navigate,
                    update_title=site_changed,
                )
            else:
                self._open_fallback_browser_locked(url, relaunch=should_navigate)

            if self._loaded_url is None or should_navigate or captured_in_live_session:
                self._loaded_url = url
            self._is_open = True
            self._start_watcher_locked()
            return self.status()

    def switch_site(
        self,
        site: ChaldeaSite,
        *,
        share_url: str | None = _UNSET,
    ) -> dict[str, Any]:
        """Switch between CN mirror and Global site."""
        with self._lock:
            if share_url is not _UNSET:
                self._target_share_url = normalize_chaldea_share_url(share_url)
            if self._is_open:
                return self.open_window(site)
            self._current_site = site
            return self.status()

    def close_window(self) -> dict[str, Any]:
        """Hide/close the Chaldea window and pause clipboard watching."""
        with self._lock:
            if self._window is not None:
                try:
                    self._window.hide()
                except Exception:  # noqa: BLE001
                    self._window = None
                    self._loaded_url = None
            if self._fallback_proc is not None:
                with suppress(Exception):
                    self._fallback_proc.terminate()
                self._fallback_proc = None
                self._loaded_url = None
            self._is_open = False
            self._session_captured_urls.clear()
            self._stop_watcher_locked()
            return self.status()

    def dismiss_pending_share(self, capture_id: str | None = None) -> dict[str, Any]:
        """Clear pending share prompt and prevent re-triggering for the same link."""
        with self._lock:
            if capture_id:
                self._dismissed_capture_ids.add(capture_id)
            elif self._pending_share is not None:
                self._dismissed_capture_ids.add(self._pending_share.capture_id)
            if (
                self._pending_share is not None
                and (capture_id is None or self._pending_share.capture_id == capture_id)
            ):
                self._pending_share = None
            return self.status()

    def shutdown(self) -> None:
        """Destroy any live subwindow cleanly when the main desktop app exits."""
        with self._lock:
            self._shutting_down = True
            self._is_open = False
            self._stop_watcher_locked()
            win = self._window
            self._window = None
            proc = self._fallback_proc
            self._fallback_proc = None

        if win is not None:
            with suppress(Exception):
                win.destroy()
        if proc is not None:
            with suppress(Exception):
                proc.terminate()

    def _attach_window_hooks_locked(self, win: Any) -> None:
        def _on_closing() -> bool:
            with self._lock:
                if self._shutting_down or self._allowing_destroy:
                    return True
                self._is_open = False
                self._session_captured_urls.clear()
                self._stop_watcher_locked()
            with suppress(Exception):
                win.hide()
            return False

        def _on_loaded() -> None:
            with self._lock:
                if self._window is win:
                    self._preload_state = "ready"

        win.events.closing += _on_closing
        if hasattr(win.events, "loaded"):
            with suppress(Exception):
                win.events.loaded += _on_loaded

    def _preload_pywebview_locked(self, url: str, *, update_title: bool = False) -> None:
        import webview

        title = f"Chaldea 战斗模拟器 — {CHALDEA_SITE_LABELS[self._current_site]}"
        if self._window is not None:
            try:
                if update_title:
                    with suppress(Exception):
                        self._window.set_title(title)
                self._window.load_url(url)
                return
            except Exception:  # noqa: BLE001
                self._window = None
                self._loaded_url = None

        win = webview.create_window(
            title=title,
            url=url,
            width=1180,
            height=820,
            min_size=(860, 620),
            background_color="#0B1020",
            hidden=True,
            focus=False,
        )
        if win is None:
            raise RuntimeError("无法预载 Chaldea 模拟子窗口")

        self._attach_window_hooks_locked(win)
        self._window = win

    def _open_pywebview_locked(
        self,
        url: str,
        *,
        reload_url: bool,
        update_title: bool = False,
    ) -> None:
        import webview

        title = f"Chaldea 战斗模拟器 — {CHALDEA_SITE_LABELS[self._current_site]}"
        if self._window is not None:
            try:
                if update_title:
                    with suppress(Exception):
                        self._window.set_title(title)
                if reload_url:
                    self._window.load_url(url)
                _restore_window_focus_capability(self._window)
                self._window.show()
                self._window.restore()
                return
            except Exception:  # noqa: BLE001
                self._window = None
                self._loaded_url = None

        win = webview.create_window(
            title=title,
            url=url,
            width=1180,
            height=820,
            min_size=(860, 620),
            background_color="#0B1020",
        )
        if win is None:
            raise RuntimeError("无法创建 Chaldea 模拟子窗口")

        self._attach_window_hooks_locked(win)
        self._window = win

    def _open_fallback_browser_locked(self, url: str, *, relaunch: bool) -> None:
        if self._fallback_proc is not None:
            if self._fallback_proc.poll() is None and not relaunch:
                return
            with suppress(Exception):
                self._fallback_proc.terminate()
            self._fallback_proc = None

        browser = _find_chromium_browser()
        if browser:
            self._profile_dir.mkdir(parents=True, exist_ok=True)
            self._fallback_proc = subprocess.Popen(
                [
                    browser,
                    f"--app={url}",
                    "--window-size=1180,820",
                    f"--user-data-dir={self._profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ]
            )
        else:
            webbrowser.open(url)

    def _start_watcher_locked(self) -> None:
        # Capture baseline clipboard so pre-existing links don't immediately pop up.
        try:
            self._last_seen_clipboard = self._clipboard_reader()
        except Exception:  # noqa: BLE001
            self._last_seen_clipboard = None

        if self._watcher_thread is not None and self._watcher_thread.is_alive():
            return
        self._watcher_stop.clear()
        self._watcher_thread = threading.Thread(
            target=self._watch_clipboard_loop,
            name="chaldea-clipboard-watcher",
            daemon=True,
        )
        self._watcher_thread.start()

    def _stop_watcher_locked(self) -> None:
        self._watcher_stop.set()

    def poll_clipboard_once(self) -> CapturedChaldeaShare | None:
        """Inspect clipboard once; returns a newly captured share if found."""
        try:
            text = self._clipboard_reader()
        except Exception:  # noqa: BLE001
            return None

        if not text:
            return None

        with self._lock:
            if text == self._last_seen_clipboard:
                return None
            self._last_seen_clipboard = text

        captured = extract_chaldea_share_from_text(text)
        if captured is None:
            return None

        with self._lock:
            if captured.capture_id in self._dismissed_capture_ids:
                return None
            if (
                self._pending_share is not None
                and self._pending_share.capture_id == captured.capture_id
            ):
                return None
            self._pending_share = captured
            normalized_captured = normalize_chaldea_share_url(captured.share_input)
            if normalized_captured:
                self._session_captured_urls.add(normalized_captured)

        if self._on_share_captured is not None:
            try:
                self._on_share_captured(
                    {
                        "type": "chaldea_share_detected",
                        "share": captured.to_dict(),
                    }
                )
            except Exception:
                logger.debug("Failed to publish chaldea_share_detected event", exc_info=True)
        return captured

    def _watch_clipboard_loop(self) -> None:
        while not self._watcher_stop.is_set():
            self.poll_clipboard_once()
            self._watcher_stop.wait(0.5)
