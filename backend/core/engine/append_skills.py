"""Append skill (被动技能) checks. Only a confirmed locked/low slot may fail."""

from collections.abc import Callable, Sequence

ReadLevels = Callable[[], Sequence[int | None]]


def append_differences(
    minimums: Sequence[int], read: ReadLevels | None
) -> tuple[list[str], list[str]]:
    """Return confirmed shortfalls and unresolved requirements, retrying unknowns once."""
    required = {i: lv for i, lv in enumerate(minimums[:5]) if lv > 0}
    failures: list[str] = []
    if read and required:
        for _ in range(2):
            levels = read()
            for i, minimum in list(required.items()):
                lv = levels[i] if i < len(levels) else None
                if type(lv) is not int or not 0 <= lv <= 10:
                    continue
                del required[i]
                if lv < minimum:
                    if lv == 0:
                        failures.append(f"被动{i + 1} 未开启，要求满 {minimum} 级")
                    elif minimum >= 10:
                        failures.append(f"被动{i + 1} 未满 10 级")
                    else:
                        failures.append(f"被动{i + 1} {lv} 级，要求 ≥ {minimum} 级")
            if not required or failures:
                break
    unknown = [
        f"被动{i + 1} 无法确认（要求满 {lv} 级）" if lv >= 10 else f"被动{i + 1} 无法确认（要求 ≥ {lv} 级）"
        for i, lv in required.items()
    ]
    return failures, unknown
