"""Async HTTP client for Atlas Academy API & static assets with proxy support."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Self

import httpx

from backend.config import ServerRegion


class AtlasAPIError(RuntimeError):
    """Raised when an Atlas Academy API or asset download request fails."""


class AtlasNotFoundError(AtlasAPIError):
    """Raised when the requested entity ID does not exist in the target region."""


class AtlasClient:
    """Thin async wrapper around `api.atlasacademy.io` supporting HTTP/SOCKS5 proxies."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.atlasacademy.io",
        proxy: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.proxy = proxy
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> Self:
        self._ensure_client()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(self.timeout),
                "follow_redirects": True,
                "trust_env": True,
                "headers": {"User-Agent": "LaplacePilot/0.1 (+https://apps.atlasacademy.io/db)"},
            }
            if self.proxy:
                kwargs["proxy"] = self.proxy
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_json(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        client = self._ensure_client()
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.get(url, params=params)
                if resp.status_code == 404:
                    raise AtlasNotFoundError(f"Atlas entity not found: {url}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp.json()
            except AtlasNotFoundError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                break

        raise AtlasAPIError(
            f"Failed to fetch {url}: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    async def fetch_servant(self, svt_id: int, region: ServerRegion = "JP") -> dict[str, Any]:
        return await self._get_json(f"nice/{region}/servant/{svt_id}")

    async def fetch_equip(self, ce_id: int, region: ServerRegion = "JP") -> dict[str, Any]:
        return await self._get_json(f"nice/{region}/equip/{ce_id}")

    async def fetch_mystic_code(self, mc_id: int, region: ServerRegion = "JP") -> dict[str, Any]:
        return await self._get_json(f"nice/{region}/MC/{mc_id}")

    async def fetch_quest(
        self,
        quest_id: int,
        phase: int = 1,
        region: ServerRegion = "JP",
    ) -> dict[str, Any]:
        return await self._get_json(f"nice/{region}/quest/{quest_id}/{phase}")

    async def fetch_nice_equip_export(self, region: ServerRegion = "JP") -> list[dict[str, Any]]:
        """Download full `nice_equip.json` export for a server region (used to index bond CEs)."""
        return await self._fetch_export_list(f"export/{region}/nice_equip.json")

    async def fetch_basic_servant_export(self, region: ServerRegion = "JP") -> list[dict[str, Any]]:
        """Download compact `basic_servant.json` export (~500 KB) with names & base traits for all servants."""
        return await self._fetch_export_list(f"export/{region}/basic_servant.json")

    async def fetch_basic_servant_search_by_trait(
        self, trait_id: int, region: ServerRegion = "JP"
    ) -> list[dict[str, Any]]:
        """Query `basic/{region}/servant/search?trait={trait_id}` to capture retroactive `traitAdd` traits."""
        return await self._fetch_export_list(f"basic/{region}/servant/search?trait={int(trait_id)}")

    async def _fetch_export_list(self, rel_path: str) -> list[dict[str, Any]]:
        client = self._ensure_client()
        url = f"{self.base_url}/{rel_path.lstrip('/')}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.get(url, timeout=max(45.0, self.timeout * 2.0))
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise AtlasAPIError(f"Unexpected export payload type from {url}")
                return data
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                break
        raise AtlasAPIError(
            f"Failed to fetch {url}: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc

    async def download_asset(self, url: str, dest: Path) -> Path:
        client = self._ensure_client()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_suffix(dest.suffix + ".tmp")
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.get(url)
                if resp.status_code == 404:
                    raise AtlasNotFoundError(f"Asset not found: {url}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                tmp_path.write_bytes(resp.content)
                tmp_path.replace(dest)
                return dest
            except AtlasNotFoundError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                break
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

        raise AtlasAPIError(
            f"Failed to download asset {url}: {type(last_exc).__name__}: {last_exc}"
        ) from last_exc
