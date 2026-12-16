# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Point series helpers shared by the remote metrics managers (``dhcore``, ``prometheus``)."""

from __future__ import annotations

from collections.abc import Sequence


def sum_by_time(parts: Sequence[Sequence[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Several series summed by timestamp; a timestamp counts where all of them have it."""
    if len(parts) == 1:
        return list(parts[0])
    common = set.intersection(*(set(t for t, _ in p) for p in parts)) if parts else set()
    totals: dict[float, float] = {}
    for points in parts:
        for t, v in points:
            if t in common:
                totals[t] = totals.get(t, 0.0) + v
    return sorted(totals.items())


def rates(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """A counter as rates per second between consecutive points; a reset (a drop) is skipped."""
    result = []
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t1 > t0 and v1 >= v0:
            result.append((t1, (v1 - v0) / (t1 - t0)))
    return result


def median_step(points: Sequence[tuple[float, float]]) -> float | None:
    times = sorted({t for t, _ in points})
    if len(times) < 2:
        return None
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    return gaps[len(gaps) // 2]


def counter_rates(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Rates of a counter sampled on a grid: between the points where its value changes.

    A range query repeats the last sample at every step until the next one, so
    rates between consecutive steps would be zero, then a spike. Taken between
    updates, each rate is an increase over the time it took. A counter that
    does not change at all has rate zero over the whole span.
    """
    if len(points) < 2:
        return []
    kept = [points[0]]
    for t, v in points[1:]:
        if v != kept[-1][1]:
            kept.append((t, v))
    if len(kept) == 1:
        kept.append(points[-1])
    return rates(kept)
