"""Structured in-memory & file-backed debug log collector for troubleshooting."""

from __future__ import annotations

import json
import logging
import platform
import sys
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from backend import __version__


@dataclass(slots=True)
class DebugLogEntry:
    """Single timestamped diagnostic record stored in the ring buffer."""

    ts: float
    level: str
    source: str
    message: str
    detail: dict[str, Any] | None = None

    def format_line(self) -> str:
        dt = datetime.fromtimestamp(self.ts).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        head = f"[{dt}] [{self.level:<5}] [{self.source}] {self.message}"
        if not self.detail:
            return head
        try:
            detail_str = json.dumps(self.detail, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            detail_str = str(self.detail)
        return f"{head}\n    detail: {detail_str}"


class _WeakStoreLogHandler(logging.Handler):
    """Forwards stdlib `backend.*` log records into a `DebugLogStore` without leaking refs."""

    def __init__(self, store: DebugLogStore) -> None:
        super().__init__(level=logging.DEBUG)
        self._store_ref = weakref.ref(store)

    def emit(self, record: logging.LogRecord) -> None:
        store = self._store_ref()
        if store is None:
            return
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg = f"{msg}\n{self.formatException(record.exc_info)}"
            store.record(
                level=record.levelname,
                source=record.name,
                message=msg,
            )
        except Exception:  # noqa: BLE001
            return


class DebugLogStore:
    """Thread-safe ring buffer of detailed runtime diagnostics with one-click export."""

    def __init__(
        self,
        *,
        logs_dir: Path | None = None,
        max_entries: int = 2500,
    ) -> None:
        self.logs_dir = logs_dir
        self._lock = threading.Lock()
        self._entries: deque[DebugLogEntry] = deque(maxlen=max_entries)
        self._handler: _WeakStoreLogHandler | None = None
        self._session_file: Path | None = (
            (logs_dir / "session_latest.log") if logs_dir is not None else None
        )
        if self._session_file is not None:
            try:
                self._session_file.parent.mkdir(parents=True, exist_ok=True)
                if (
                    self._session_file.exists()
                    and self._session_file.stat().st_size > 4 * 1024 * 1024
                ):
                    self._session_file.write_text("", encoding="utf-8")
            except OSError:
                pass

    def attach_python_logger(self, logger_name: str = "backend") -> None:
        """Attach a handler to capture `backend.*` Python logger entries."""
        target = logging.getLogger(logger_name)
        if target.level == logging.NOTSET or target.level > logging.DEBUG:
            target.setLevel(logging.DEBUG)
        # Clean up any dead weak-ref handlers left from previous AppContext instances
        for existing in list(target.handlers):
            if isinstance(existing, _WeakStoreLogHandler) and existing._store_ref() is None:
                target.removeHandler(existing)
        if self._handler is not None and self._handler in target.handlers:
            return
        handler = _WeakStoreLogHandler(self)
        target.addHandler(handler)
        self._handler = handler

    def detach_python_logger(self, logger_name: str = "backend") -> None:
        if self._handler is None:
            return
        target = logging.getLogger(logger_name)
        if self._handler in target.handlers:
            target.removeHandler(self._handler)
        self._handler = None

    def record(
        self,
        level: str,
        source: str,
        message: str,
        detail: dict[str, Any] | None = None,
    ) -> DebugLogEntry:
        entry = DebugLogEntry(
            ts=time.time(),
            level=level.upper(),
            source=source,
            message=message,
            detail=detail,
        )
        line = entry.format_line()
        with self._lock:
            self._entries.append(entry)
            if self._session_file is not None:
                try:
                    with self._session_file.open("a", encoding="utf-8") as fp:
                        fp.write(line + "\n")
                except OSError:
                    pass
        return entry

    def record_runner_event(self, payload: dict[str, Any]) -> None:
        """Record any event emitted by `BattleRunner` (including verbose `debug` events)."""
        ev_type = str(payload.get("type") or "event")
        message = str(payload.get("message") or "")
        raw_detail = payload.get("detail")
        # Skip empty progress heartbeats to keep diagnostic logs concise and readable
        if ev_type == "progress" and not message and not raw_detail:
            return
        level_map = {
            "error": "ERROR",
            "alert": "WARN",
            "notice": "WARN",
            "status": "INFO",
            "log": "INFO",
            "debug": "DEBUG",
        }
        level = level_map.get(ev_type, "INFO")
        source = str(payload.get("source") or f"engine.{ev_type}")
        detail: dict[str, Any] | None = None
        if isinstance(raw_detail, dict) and raw_detail:
            detail = raw_detail
        elif ev_type in ("alert", "notice", "error"):
            extra = {
                k: v
                for k, v in payload.items()
                if k not in ("type", "message", "status", "source", "detail")
            }
            if extra:
                detail = extra
        self.record(level=level, source=source, message=message, detail=detail)

    def entries(self) -> list[DebugLogEntry]:
        with self._lock:
            return list(self._entries)

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def build_export_text(
        self,
        *,
        server: str,
        device_info: dict[str, Any] | None = None,
        mapper_info: dict[str, Any] | None = None,
        engine_status: dict[str, Any] | None = None,
        plan_snapshot: dict[str, Any] | None = None,
    ) -> tuple[str, int]:
        """Render a complete, sanitized diagnostic report suitable for sharing with developers."""
        snapshot = self.entries()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines: list[str] = [
            "================================================================================",
            "LaplacePilot 详细调试日志 (Debug Diagnostic Export)",
            "================================================================================",
            f"导出时间: {now_str}",
            f"软件版本: v{__version__}",
            f"目标区服: {server}",
            f"运行环境: {platform.system()} {platform.release()} / Python {sys.version.split()[0]}",
        ]

        if device_info:
            lines.append("")
            lines.append("--- 设备与画面映射 ---")
            lines.append(json.dumps(device_info, ensure_ascii=False, indent=2, default=str))
        if mapper_info:
            lines.append("--- 坐标映射参数 ---")
            lines.append(json.dumps(mapper_info, ensure_ascii=False, indent=2, default=str))
        if engine_status:
            lines.append("")
            lines.append("--- 引擎当前状态 ---")
            lines.append(json.dumps(engine_status, ensure_ascii=False, indent=2, default=str))
        if plan_snapshot:
            lines.append("")
            lines.append("--- 当前剧本与助战/校验配置 ---")
            lines.append(json.dumps(plan_snapshot, ensure_ascii=False, indent=2, default=str))

        lines.append("")
        lines.append(f"=== 详细事件与视觉识别日志（共 {len(snapshot)} 条） ===")
        if not snapshot:
            lines.append("(当前会话暂无运行日志)")
        else:
            for entry in snapshot:
                lines.append(entry.format_line())
        lines.append("")
        return "\n".join(lines), len(snapshot)

    def export_to_file(
        self,
        *,
        server: str,
        device_info: dict[str, Any] | None = None,
        mapper_info: dict[str, Any] | None = None,
        engine_status: dict[str, Any] | None = None,
        plan_snapshot: dict[str, Any] | None = None,
    ) -> tuple[str, Path | None, str, int]:
        """Build the diagnostic report and also persist a copy under `data/logs/`."""
        content, entry_count = self.build_export_text(
            server=server,
            device_info=device_info,
            mapper_info=mapper_info,
            engine_status=engine_status,
            plan_snapshot=plan_snapshot,
        )
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = f"LaplacePilot-debug-{stamp}.log"
        saved_path: Path | None = None
        if self.logs_dir is not None:
            try:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                target = self.logs_dir / filename
                target.write_text(content, encoding="utf-8")
                saved_path = target
            except OSError:
                saved_path = None
        return filename, saved_path, content, entry_count
