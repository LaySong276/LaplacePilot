"""SQLite metadata index and on-disk asset cache for Atlas Academy entities."""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CachedEntity:
    entity_type: str
    entity_id: int
    region: str
    fetched_at: float
    name: str | None
    name_cn: str | None
    meta_path: Path

    def load_meta(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))


class AtlasCacheStore:
    """Manages local metadata JSON files, downloaded image assets, and SQLite index."""

    def __init__(self, db_path: Path, assets_dir: Path) -> None:
        self.db_path = db_path
        self.assets_dir = assets_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    entity_type TEXT NOT NULL,
                    entity_id   INTEGER NOT NULL,
                    region      TEXT NOT NULL,
                    fetched_at  REAL NOT NULL,
                    name        TEXT,
                    name_cn     TEXT,
                    meta_path   TEXT NOT NULL,
                    PRIMARY KEY (entity_type, entity_id, region)
                );

                CREATE TABLE IF NOT EXISTS assets (
                    entity_type   TEXT NOT NULL,
                    entity_id     INTEGER NOT NULL,
                    category      TEXT NOT NULL,
                    variant_key   TEXT NOT NULL,
                    url           TEXT NOT NULL,
                    local_path    TEXT NOT NULL,
                    downloaded_at REAL NOT NULL,
                    PRIMARY KEY (entity_type, entity_id, category, variant_key)
                );

                CREATE TABLE IF NOT EXISTS aliases (
                    entity_type TEXT NOT NULL,
                    entity_id   INTEGER NOT NULL,
                    alias_name  TEXT NOT NULL,
                    PRIMARY KEY (entity_type, entity_id)
                );
                """
            )

    def entity_dir(self, entity_type: str, entity_id: int) -> Path:
        path = self.assets_dir / entity_type / str(entity_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def meta_file_path(self, entity_type: str, entity_id: int, region: str) -> Path:
        return self.entity_dir(entity_type, entity_id) / f"meta_{region.lower()}.json"

    def asset_file_path(
        self,
        entity_type: str,
        entity_id: int,
        category: str,
        variant_key: str,
        ext: str = ".png",
    ) -> Path:
        safe_variant = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(variant_key))
        folder = self.entity_dir(entity_type, entity_id) / category
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{safe_variant}{ext}"

    def get_entity(
        self,
        entity_type: str,
        entity_id: int,
        region: str,
        *,
        max_age_seconds: float | None = None,
    ) -> CachedEntity | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT entity_type, entity_id, region, fetched_at, name, name_cn, meta_path
                FROM entities
                WHERE entity_type = ? AND entity_id = ? AND region = ?
                """,
                (entity_type, entity_id, region),
            ).fetchone()
        if row is None:
            return None
        meta_path = Path(row["meta_path"])
        if not meta_path.is_file():
            return None
        if max_age_seconds is not None and (time.time() - row["fetched_at"]) > max_age_seconds:
            return None
        return CachedEntity(
            entity_type=row["entity_type"],
            entity_id=row["entity_id"],
            region=row["region"],
            fetched_at=row["fetched_at"],
            name=row["name"],
            name_cn=row["name_cn"],
            meta_path=meta_path,
        )

    def upsert_entity(
        self,
        entity_type: str,
        entity_id: int,
        region: str,
        meta: dict[str, Any],
        *,
        name: str | None = None,
        name_cn: str | None = None,
    ) -> CachedEntity:
        meta_path = self.meta_file_path(entity_type, entity_id, region)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        now = time.time()
        resolved_name = name if name is not None else meta.get("name")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO entities (entity_type, entity_id, region, fetched_at, name, name_cn, meta_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, entity_id, region) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    name       = COALESCE(excluded.name, entities.name),
                    name_cn    = COALESCE(excluded.name_cn, entities.name_cn),
                    meta_path  = excluded.meta_path
                """,
                (entity_type, entity_id, region, now, resolved_name, name_cn, str(meta_path)),
            )
        return CachedEntity(
            entity_type=entity_type,
            entity_id=entity_id,
            region=region,
            fetched_at=now,
            name=resolved_name,
            name_cn=name_cn,
            meta_path=meta_path,
        )

    def update_entity_cn_name(
        self,
        entity_type: str,
        entity_id: int,
        region: str,
        name_cn: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE entities SET name_cn = ?
                WHERE entity_type = ? AND entity_id = ? AND region = ?
                """,
                (name_cn, entity_type, entity_id, region),
            )

    def get_asset_path(
        self,
        entity_type: str,
        entity_id: int,
        category: str,
        variant_key: str,
    ) -> Path | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT local_path FROM assets
                WHERE entity_type = ? AND entity_id = ? AND category = ? AND variant_key = ?
                """,
                (entity_type, entity_id, category, variant_key),
            ).fetchone()
        if row is None:
            return None
        path = Path(row["local_path"])
        return path if path.is_file() else None

    def list_entity_assets(
        self,
        entity_type: str,
        entity_id: int,
        category: str | None = None,
    ) -> dict[str, Path]:
        with self._connect() as conn:
            if category is not None:
                rows = conn.execute(
                    """
                    SELECT variant_key, local_path FROM assets
                    WHERE entity_type = ? AND entity_id = ? AND category = ?
                    ORDER BY variant_key
                    """,
                    (entity_type, entity_id, category),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT category || '/' || variant_key AS variant_key, local_path FROM assets
                    WHERE entity_type = ? AND entity_id = ?
                    ORDER BY category, variant_key
                    """,
                    (entity_type, entity_id),
                ).fetchall()
        result: dict[str, Path] = {}
        for row in rows:
            p = Path(row["local_path"])
            if p.is_file():
                result[row["variant_key"]] = p
        return result

    def upsert_asset(
        self,
        entity_type: str,
        entity_id: int,
        category: str,
        variant_key: str,
        url: str,
        local_path: Path,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO assets (entity_type, entity_id, category, variant_key, url, local_path, downloaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, entity_id, category, variant_key) DO UPDATE SET
                    url           = excluded.url,
                    local_path    = excluded.local_path,
                    downloaded_at = excluded.downloaded_at
                """,
                (entity_type, entity_id, category, variant_key, url, str(local_path), time.time()),
            )

    def get_alias(self, entity_type: str, entity_id: int) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT alias_name FROM aliases WHERE entity_type = ? AND entity_id = ?",
                (entity_type, entity_id),
            ).fetchone()
        return row["alias_name"] if row else None

    def set_alias(self, entity_type: str, entity_id: int, alias_name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO aliases (entity_type, entity_id, alias_name)
                VALUES (?, ?, ?)
                ON CONFLICT(entity_type, entity_id) DO UPDATE SET alias_name = excluded.alias_name
                """,
                (entity_type, entity_id, alias_name),
            )

    def list_cached_entities(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.entity_type, e.entity_id, e.region, e.fetched_at, e.name, e.name_cn,
                       a.alias_name,
                       (SELECT COUNT(*) FROM assets s
                        WHERE s.entity_type = e.entity_type AND s.entity_id = e.entity_id) AS asset_count
                FROM entities e
                LEFT JOIN aliases a
                  ON a.entity_type = e.entity_type AND a.entity_id = e.entity_id
                ORDER BY e.fetched_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_entity_cache(self, entity_type: str, entity_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM entities WHERE entity_type = ? AND entity_id = ?",
                (entity_type, entity_id),
            )
            conn.execute(
                "DELETE FROM assets WHERE entity_type = ? AND entity_id = ?",
                (entity_type, entity_id),
            )
        folder = self.assets_dir / entity_type / str(entity_id)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
