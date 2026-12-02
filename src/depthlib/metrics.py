"""
Ewaluacja map głębi: metryki, ECDF, liniowa korekcja skali (slope / intercept).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def valid_mask(pred: np.ndarray, gt: np.ndarray, roi: Optional[np.ndarray] = None,
               min_depth: float = 0.0, max_depth: float = np.inf) -> np.ndarray:
    m = np.isfinite(pred) & np.isfinite(gt) & (pred > 0) & (gt > min_depth) & (gt < max_depth)
    if roi is not None:
        m &= roi
    return m


def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray,
                  gt_valid: Optional[np.ndarray] = None) -> Dict[str, float]:

    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    n = p.size
    if n == 0:
        return {"n": 0}
    err = p - g
    ae = np.abs(err)
    ratio = np.maximum(p / g, g / p)
    log_diff = np.log(p) - np.log(g)
    out = {
        "n": int(n),
        "MAE [m]": ae.mean(),
        "RMSE [m]": np.sqrt((err ** 2).mean()),
        "MedAE [m]": np.median(ae),
        "P90 AE [m]": np.percentile(ae, 90),
        "bias [m]": err.mean(),
        "AbsRel": (ae / g).mean(),
        "SqRel": ((err ** 2) / g).mean(),
        "RMSE_log": np.sqrt((log_diff ** 2).mean()),
        "SILog": np.sqrt(max((log_diff ** 2).mean() - log_diff.mean() ** 2, 0)) * 100,
        "d1 (<1.25)": (ratio < 1.25).mean(),
        "d2 (<1.25^2)": (ratio < 1.25 ** 2).mean(),
        "d3 (<1.25^3)": (ratio < 1.25 ** 3).mean(),
    }
    if gt_valid is not None and gt_valid.sum() > 0:
        out["coverage"] = n / gt_valid.sum()
    return out


def ecdf(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical Cumulative Distribution Function: x posortowane, y = i/n."""
    x = np.sort(np.asarray(values).ravel())
    y = np.arange(1, x.size + 1) / x.size
    return x, y


def sample(values: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if values.size <= k:
        return values
    return rng.choice(values, size=k, replace=False)


def fit_linear_correction(depth_src: np.ndarray, depth_ref: np.ndarray, mask: np.ndarray,
                          n_iter: int = 3, k_mad: float = 3.0,
                          max_points: Optional[int] = 20000,
                          rng: Optional[np.random.Generator] = None) -> Dict[str, float]:

    x = depth_src[mask].astype(np.float64)
    y = depth_ref[mask].astype(np.float64)
    if max_points is not None and x.size > max_points:
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(x.size, max_points, replace=False)
        x, y = x[idx], y[idx]
    n0 = x.size
    if n0 < 10:
        return {"slope": 1.0, "intercept": 0.0, "n_used": int(n0), "n_total": int(n0), "ok": False}
    keep = np.ones(n0, dtype=bool)
    slope, intercept = 1.0, 0.0
    for _ in range(n_iter):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        res = y - (slope * x + intercept)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826
        if mad <= 0:
            break
        keep = np.abs(res) < k_mad * mad
        if keep.sum() < 10:
            break
    r = np.corrcoef(x[keep], y[keep])[0, 1] if keep.sum() > 2 else np.nan
    return {"slope": float(slope), "intercept": float(intercept), "r": float(r),
            "n_used": int(keep.sum()), "n_total": int(n0), "ok": True}


def apply_linear_correction(depth: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    out = depth * slope + intercept
    out[depth <= 0] = 0
    out[out < 0] = 0
    return out.astype(np.float32)


def error_by_depth_bins(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, bins: np.ndarray):
    """Mediana i 90 percentyl błędu bezwzględnego w przedziałach głębi GT."""
    g = gt[mask]
    ae = np.abs(pred[mask] - g)
    centers, med, p90, count = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (g >= lo) & (g < hi)
        centers.append((lo + hi) / 2)
        count.append(int(sel.sum()))
        med.append(np.median(ae[sel]) if sel.any() else np.nan)
        p90.append(np.percentile(ae[sel], 90) if sel.any() else np.nan)
    return np.array(centers), np.array(med), np.array(p90), np.array(count)
