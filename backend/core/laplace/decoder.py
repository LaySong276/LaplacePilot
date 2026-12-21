"""Decoder for Chaldea Laplace share links and compressed share payloads."""

from __future__ import annotations

import base64
import gzip
import json
import re
import urllib.parse

import httpx
from pydantic import ValidationError

from backend.core.laplace.models import LaplaceShareData

CHALDEA_TEAM_API_BASE = "https://api.chaldea.center/api/v1/teams"
_TEAM_PATH_ID_RE = re.compile(r"/teams/(\d+)(?:/|$)")


def extract_chaldea_share_id(url_or_data: str) -> int | None:
    """Return numeric Chaldea shared team ID for short links like `?id=111875`, else None."""
    text = url_or_data.strip()
    if not text or text.startswith("{") or "data=" in text:
        return None
    if "://" in text or "id=" in text:
        parsed = urllib.parse.urlparse(text)
        query_source = parsed.query if parsed.query else text
        qs = urllib.parse.parse_qs(query_source)
        if qs.get("id"):
            raw_id = qs["id"][0].strip()
            if raw_id.isdigit():
                return int(raw_id)
        m = _TEAM_PATH_ID_RE.search(parsed.path or "")
        if m:
            return int(m.group(1))
    return None


class LaplaceDecodeError(ValueError):
    """Raised when a Chaldea Laplace share URL or payload cannot be decoded."""


def _extract_raw_data_token(url_or_data: str) -> tuple[str, dict[str, str]]:
    text = url_or_data.strip()
    if not text:
        raise LaplaceDecodeError("Input share link or payload is empty.")

    extra_params: dict[str, str] = {}

    if text.startswith("{"):
        return text, extra_params

    if "://" in text or "data=" in text:
        parsed = urllib.parse.urlparse(text)
        query_source = parsed.query if parsed.query else text
        qs = urllib.parse.parse_qs(query_source)
        if qs.get("data"):
            for key in ("questId", "phase", "enemyHash"):
                if qs.get(key):
                    extra_params[key] = qs[key][0]
            return qs["data"][0].strip(), extra_params

    return text, extra_params


def _b64_decode_flexible(token: str) -> bytes:
    cleaned = token.strip()
    padding = (-len(cleaned)) % 4
    if padding:
        cleaned += "=" * padding
    try:
        return base64.urlsafe_b64decode(cleaned.encode("ascii"))
    except Exception as exc:
        raise LaplaceDecodeError(f"Failed to base64-decode Laplace payload: {exc}") from exc


def decode_laplace_share(url_or_data: str) -> LaplaceShareData:
    """Decode a Chaldea Laplace share URL or raw `data` string into `LaplaceShareData`.

    Supported input forms:
    - Full share URL: `https://link.chaldea.center/laplace/share?data=GH4sI...`
    - Prefixed payload token: `GH4sI...` (`G` prefix + urlsafe_b64 + gzip JSON)
    - Unprefixed gzipped base64: `H4sI...`
    - Plain JSON string: `{...}`
    """
    token, query_params = _extract_raw_data_token(url_or_data)

    if token.startswith("{"):
        json_text = token
    else:
        share_id = extract_chaldea_share_id(url_or_data)
        if share_id is not None:
            raise LaplaceDecodeError(
                f"检测到 Chaldea 短链分享（ID={share_id}），请使用异步导入接口或复制完整 ?data= 分享链接。"
            )
        raw_bytes: bytes
        if token.startswith("G") and len(token) > 1:
            raw_bytes = _b64_decode_flexible(token[1:])
        else:
            raw_bytes = _b64_decode_flexible(token)

        # Gzip magic header is 0x1f 0x8b
        if raw_bytes[:2] == b"\x1f\x8b":
            try:
                json_text = gzip.decompress(raw_bytes).decode("utf-8")
            except Exception as exc:
                raise LaplaceDecodeError(f"Failed to gzip-decompress Laplace payload: {exc}") from exc
        else:
            try:
                json_text = raw_bytes.decode("utf-8")
            except Exception as exc:
                raise LaplaceDecodeError(
                    f"Decoded payload is neither gzipped nor valid UTF-8 JSON: {exc}"
                ) from exc

    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise LaplaceDecodeError(f"Invalid JSON inside Laplace payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise LaplaceDecodeError("Laplace payload root must be a JSON object.")

    # Fill quest fields from URL query parameters if missing in JSON body
    if "quest" not in payload and "questId" in query_params:
        try:
            payload["quest"] = {
                "id": int(query_params["questId"]),
                "phase": int(query_params.get("phase", "1")),
                "enemyHash": query_params.get("enemyHash"),
            }
        except ValueError:
            pass

    try:
        return LaplaceShareData.model_validate(payload)
    except ValidationError as exc:
        raise LaplaceDecodeError(f"Laplace payload schema mismatch: {exc}") from exc


async def resolve_laplace_share_async(
    url_or_data: str,
    *,
    proxy: str | None = None,
    timeout: float = 15.0,
) -> LaplaceShareData:
    """Resolve either a classic `?data=...` payload OR a Chaldea short link `?id=111875`."""
    share_id = extract_chaldea_share_id(url_or_data)
    if share_id is None:
        return decode_laplace_share(url_or_data)

    api_url = f"{CHALDEA_TEAM_API_BASE}/{share_id}"
    try:
        async with httpx.AsyncClient(
            proxy=proxy or None,
            timeout=timeout,
            follow_redirects=True,
            headers={"Accept": "application/json", "User-Agent": "LaplacePilot"},
        ) as client:
            resp = await client.get(api_url)
            if resp.status_code == 404:
                raise LaplaceDecodeError(
                    f"Chaldea 共享队伍（ID={share_id}）不存在或已被删除，请在 Chaldea「详情」页复制包含 ?data= 的完整分享链接。"
                )
            resp.raise_for_status()
            body = resp.json()
    except LaplaceDecodeError:
        raise
    except Exception as exc:
        raise LaplaceDecodeError(
            f"拉取 Chaldea 短链队伍（ID={share_id}）失败：{exc}。"
            "请检查网络或代理设置，或在 Chaldea 队伍「详情」页复制更长的 ?data= 分享链接。"
        ) from exc

    raw_data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(raw_data, str) or not raw_data.strip():
        raise LaplaceDecodeError(
            f"Chaldea 短链队伍（ID={share_id}）未包含可解析的战斗数据，请在「详情」页复制更长的 ?data= 分享链接。"
        )

    params: dict[str, str] = {"data": raw_data.strip()}
    if body.get("quest_id") is not None:
        params["questId"] = str(body["quest_id"])
    if body.get("phase") is not None:
        params["phase"] = str(body["phase"])
    if body.get("enemy_hash"):
        params["enemyHash"] = str(body["enemy_hash"])

    canonical_url = "https://link.chaldea.center/laplace/share?" + urllib.parse.urlencode(params)
    return decode_laplace_share(canonical_url)
