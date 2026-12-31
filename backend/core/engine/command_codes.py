"""Offline comparison of fixed servant detail slots. No battle-hand inference."""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

from backend.core.laplace.models import TeamMember


@dataclass(frozen=True)
class CommandCodeCheck:
    member_slot: int
    svt_id: int
    card_number: int
    expected: int | None
    actual: int | None
    status: Literal["match", "mismatch", "unavailable"]


def compare_command_codes(
    member: TeamMember,
    confirmed_slots: Mapping[int, int | None],
    *,
    known_ids: AbstractSet[int],
    strict: bool = False,
) -> list[CommandCodeCheck]:
    """Use one-based share positions after card order and regional IDs are verified.

    Omit uncertain observations (including inaccessible support details). Only an
    explicitly confirmed empty slot may be supplied as None. No rows means no checks.
    """
    ids = member.command_code_ids
    if ids is None or len(ids) != 5:
        return []

    checks = []
    for number, expected in enumerate(ids, start=1):
        if expected is None and not strict:
            continue
        actual = confirmed_slots.get(number)
        if (
            number not in confirmed_slots
            or (expected is not None and expected not in known_ids)
            or (actual is not None and actual not in known_ids)
        ):
            status = "unavailable"
        else:
            status = "match" if expected == actual else "mismatch"
        checks.append(
            CommandCodeCheck(member.slot, member.svt_id, number, expected, actual, status)
        )
    return checks
