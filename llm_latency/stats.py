"""Percentile statistics with no third-party dependencies.

Percentiles use linear interpolation between closest ranks (the same
method as numpy's default ``linear`` interpolation), so numbers are
comparable with what most benchmarking tools report.
"""
from __future__ import annotations

import math
import statistics


def percentile(values, q):
    """Return the q-th percentile (0..100) of values, or None if empty."""
    if not values:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    frac = rank - low
    return float(ordered[low] * (1 - frac) + ordered[high] * frac)


def summarize(values):
    """Summary dict for a list of numbers; Nones are dropped first."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "p50": None, "p90": None,
                "p95": None, "p99": None, "min": None, "max": None,
                "stdev": None}
    return {
        "n": len(clean),
        "mean": statistics.fmean(clean),
        "p50": percentile(clean, 50),
        "p90": percentile(clean, 90),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "min": min(clean),
        "max": max(clean),
        "stdev": statistics.pstdev(clean) if len(clean) > 1 else 0.0,
    }
