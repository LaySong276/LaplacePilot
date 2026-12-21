"""Decoder for Chaldea Laplace share links and compressed share payloads."""

from __future__ import annotations

import base64
import gzip
import json
import urllib.parse

from pydantic import ValidationError

from backend.core.laplace.models import LaplaceShareData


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
