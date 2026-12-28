"""Local JSON persistence for saved BattlePlans and user runtime config."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend.config import ServerRegion
from backend.core.laplace.models import BattlePlan, CardMissPolicy

logger = logging.getLogger(__name__)


class PersistedSettings(BaseModel):
    """User-editable settings stored in `data/settings.json`."""

    server: ServerRegion = "JP"
    proxy: str | None = None
    adb_path: str | None = None
    last_device_serial: str | None = None
    target_runs: int = Field(default=10, ge=1, le=9999)
    apple_priority: list[str] = Field(default_factory=lambda: ["gold", "silver", "blue", "copper"])
    allow_other_apple: bool = True
    clear_ap_after_target: bool = False
    stop_on_full_bond: bool = True
    on_card_miss: CardMissPolicy = "max_damage"
    tutorial_seen: bool = False
    auto_team_tutorial_seen: bool = False
    auto_team_support_policy: Literal["keep", "self_replace"] = "keep"
    auto_team_sync_ce: bool = True
    auto_team_respect_member_ce_toggle: bool = True
    auto_team_require_mlb_ce: bool = True
    auto_team_sync_mc: bool = True
    auto_check_update: bool = True
    auto_download_update: bool = True
    preload_chaldea_browser: bool = True


class PlanSummary(BaseModel):
    plan_id: str
    name: str
    server: ServerRegion
    quest_name: str | None = None
    turns_count: int = 0
    is_crit_team: bool = False
    updated_at: float
    servant_faces: list[str | None] = Field(default_factory=list)


class PlanStore:
    """Stores compiled and user-edited `BattlePlan` JSON files under `data/plans/`."""

    def __init__(self, plans_dir: Path) -> None:
        self.plans_dir = plans_dir
        self.plans_dir.mkdir(parents=True, exist_ok=True)

    def _plan_path(self, plan_id: str) -> Path:
        safe = "".join(c for c in plan_id if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError("Invalid plan_id")
        return self.plans_dir / f"{safe}.json"

    def save(self, plan: BattlePlan) -> BattlePlan:
        if not plan.plan_id:
            plan.plan_id = uuid.uuid4().hex[:12]
        path = self._plan_path(plan.plan_id)
        payload = plan.model_dump(mode="json")
        payload["_updated_at"] = time.time()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return plan

    def get(self, plan_id: str) -> BattlePlan | None:
        path = self._plan_path(plan_id)
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw.pop("_updated_at", None)
        return BattlePlan.model_validate(raw)

    def list_summaries(self) -> list[PlanSummary]:
        summaries: list[PlanSummary] = []
        for path in self.plans_dir.glob("*.json"):
            try:
                raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
                updated_at = float(raw.pop("_updated_at", path.stat().st_mtime))
                plan = BattlePlan.model_validate(raw)
                quest_name = None
                if plan.quest:
                    quest_name = plan.quest.name_cn or plan.quest.name
                summaries.append(
                    PlanSummary(
                        plan_id=plan.plan_id or path.stem,
                        name=plan.name,
                        server=plan.server,
                        quest_name=quest_name,
                        turns_count=len(plan.turns),
                        is_crit_team=plan.is_crit_team,
                        updated_at=updated_at,
                        servant_faces=[m.face_asset for m in plan.team[:3]],
                    )
                )
            except (OSError, ValueError, ValidationError) as exc:
                logger.warning("Skipping invalid plan file %s: %s", path.name, exc)
                continue
        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return summaries

    def delete(self, plan_id: str) -> bool:
        path = self._plan_path(plan_id)
        if path.is_file():
            path.unlink()
            return True
        return False


class SettingsStore:
    """Loads and saves `PersistedSettings` to `data/settings.json`."""

    def __init__(self, settings_path: Path) -> None:
        self.settings_path = settings_path
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> PersistedSettings:
        if not self.settings_path.is_file():
            return PersistedSettings()
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            return PersistedSettings.model_validate(raw)
        except (OSError, ValueError, ValidationError):
            return PersistedSettings()

    def save(self, settings: PersistedSettings) -> PersistedSettings:
        self.settings_path.write_text(
            json.dumps(settings.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return settings
