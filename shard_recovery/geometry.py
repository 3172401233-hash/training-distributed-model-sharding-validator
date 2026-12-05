"""Small interval and coverage helpers used by the migration planner."""

from typing import Iterable, List, Optional, Sequence, Tuple


Interval = Tuple[int, int]


def interval_length(interval: Interval) -> int:
    start, end = interval
    return end - start


def intersect_intervals(left: Interval, right: Interval) -> Optional[Interval]:
    """Return the half-open intersection ``[max starts, min ends)``."""

    start = max(left[0], right[0])
    end = min(left[1], right[1])
    if start < end:
        return start, end
    return None


def merge_intervals(intervals: Iterable[Interval]) -> List[Interval]:
    """Merge overlapping or adjacent half-open intervals."""

    ordered = sorted((int(start), int(end)) for start, end in intervals if start < end)
    merged: List[Interval] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def subtract_intervals(target: Interval, covered: Iterable[Interval]) -> List[Interval]:
    """Return parts of ``target`` not covered by any interval."""

    target_start, target_end = target
    blocked = merge_intervals(
        (
            intersect_intervals(target, interval)
            for interval in covered
            if intersect_intervals(target, interval) is not None
        )
    )
    remaining: List[Interval] = []
    cursor = target_start
    for start, end in blocked:
        if cursor < start:
            remaining.append((cursor, start))
        cursor = max(cursor, end)
        if cursor >= target_end:
            break
    if cursor < target_end:
        remaining.append((cursor, target_end))
    return remaining


def segment_points(target_start: int, target_end: int, boundaries: Iterable[int]) -> List[int]:
    """Return sorted unique breakpoints inside a target interval."""

    points = {target_start, target_end}
    for point in boundaries:
        point = int(point)
        if target_start <= point <= target_end:
            points.add(point)
    return sorted(points)


def product_shape(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total
