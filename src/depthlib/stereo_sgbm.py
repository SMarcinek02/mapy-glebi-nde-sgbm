from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

_MODES = {
    "SGBM": cv2.STEREO_SGBM_MODE_SGBM,
    "HH": cv2.STEREO_SGBM_MODE_HH,
    "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    "HH4": cv2.STEREO_SGBM_MODE_HH4,
}


def create_sgbm(params: dict) -> cv2.StereoSGBM:
    p = dict(params)
    mode = _MODES[p.pop("mode", "HH")]
    return cv2.StereoSGBM_create(mode=mode, **p)


def compute_disparity(sgbm: cv2.StereoSGBM, left: np.ndarray, right: np.ndarray,
                      roi_rows=None, roi_cols=None) -> np.ndarray:

    disp16 = sgbm.compute(left, right)
    disp = disp16.astype(np.float32) / 16.0  # OpenCV zwraca paralaksę * 16
    disp[disp16 <= (sgbm.getMinDisparity() - 1) * 16] = np.nan
    disp[disp <= 0] = np.nan
    if roi_rows is not None and roi_cols is not None:
        out = np.full_like(disp, np.nan)
        out[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = disp[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]]
        disp = out
    return disp


def disparity_to_depth(disp: np.ndarray, fx: float, baseline: float,
                       cx_left: float, cx_right: Optional[float] = None,
                       min_depth: float = 0.0, max_depth: float = np.inf) -> np.ndarray:

    doff = 0.0 if cx_right is None else (cx_left - cx_right)
    p = disp - doff
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = fx * baseline / p
    bad = ~np.isfinite(depth) | (p <= 0) | (depth < min_depth) | (depth > max_depth)
    depth[bad] = 0
    return depth.astype(np.float32)


def build_Q(fx: float, cx: float, cy: float, baseline: float, cx_right: Optional[float] = None) -> np.ndarray:
    """Macierz Q dla cv2.reprojectImageTo3D (konwencja OpenCV stereoRectify)."""
    cx_right = cx if cx_right is None else cx_right
    Q = np.eye(4)
    Q[0, 3] = -cx
    Q[1, 3] = -cy
    Q[2, 2] = 0.0
    Q[2, 3] = fx
    Q[3, 2] = 1.0 / baseline
    Q[3, 3] = -(cx - cx_right) / baseline
    return Q


def disparity_to_points_opencv(disp: np.ndarray, Q: np.ndarray, min_depth=0.0, max_depth=np.inf):
    """Chmura punktów funkcją cv2.reprojectImageTo3D (jak w stereo_matching_node)."""
    d = np.nan_to_num(disp, nan=-1.0).astype(np.float32)
    pts = cv2.reprojectImageTo3D(d, Q, handleMissingValues=True)
    z = pts[..., 2]
    valid = (d > 0) & np.isfinite(z) & (z > min_depth) & (z < max_depth)
    return pts, valid
