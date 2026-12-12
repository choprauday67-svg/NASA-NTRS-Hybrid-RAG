"""Statistics for small eval sets: bootstrap CIs, paired bootstrap tests, Cohen's kappa, percentiles.

With ~100 questions, a 3-point difference can be noise. Every reported mean gets a 95% bootstrap CI,
and adjacent ablation steps are compared with a paired bootstrap on the SAME questions, which is
much more sensitive than comparing two independent CIs.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

N_BOOT = 5000
SEED = 1234


def _clean(xs: Sequence[float | None]) -> np.ndarray:
    return np.asarray([x for x in xs if x is not None], dtype=float)


def mean_ci(xs: Sequence[float | None], alpha: float = 0.05) -> tuple[float, float, float, int]:
    """(mean, lo, hi, n) with a percentile bootstrap CI; None values are ignored."""
    a = _clean(xs)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(SEED)
    boots = a[rng.integers(0, a.size, size=(N_BOOT, a.size))].mean(axis=1)
    return float(a.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)), int(a.size)


def paired_diff(a: Sequence[float | None], b: Sequence[float | None], alpha: float = 0.05) -> dict:
    """Paired bootstrap of mean(b - a) over items where both are present. Two-sided p-value."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": len(pairs)}
    d = np.asarray([y - x for x, y in pairs], dtype=float)
    if np.allclose(d, 0):
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0, "n": d.size}
    rng = np.random.default_rng(SEED)
    boots = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, alpha / 2)),
            "hi": float(np.quantile(boots, 1 - alpha / 2)), "p": float(min(p, 1.0)), "n": int(d.size)}


def cohen_kappa(x: Sequence, y: Sequence) -> float:
    """Unweighted Cohen's kappa for two raters over the same items."""
    assert len(x) == len(y) and len(x) > 0
    cats = sorted(set(x) | set(y), key=str)
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((list(x).count(c) / n) * (list(y).count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def percentile(xs: Sequence[float], q: float) -> float:
    a = _clean(xs)
    return float(np.percentile(a, q)) if a.size else float("nan")
