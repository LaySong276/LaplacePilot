"""Append skill checks. Only a confirmed locked slot may be reported as zero."""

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
                    actual = f"{lv} 级" if lv else "未解锁"
                    failures.append(f"AS{i + 1} {actual}，要求 ≥ {minimum} 级")
            if not required or failures:
                break
    unknown = [f"AS{i + 1} 未知，要求 ≥ {lv} 级" for i, lv in required.items()]
    return failures, unknown
