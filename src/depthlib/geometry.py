"""
Geometria: mapa głębi -> punkty 3D, transformacje SE(3), kwaterniony, woksele.
Wzory zgodne z wykładem "Mapy głębi" (slajdy: transformacja głębi na współrzędne 3D,
przeliczenie paralaksy na głębię, transformacja do układu world).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def quat_to_rotation(q, order: str = "wxyz") -> np.ndarray:
    """Kwaternion jednostkowy -> macierz obrotu 3x3 (scipy.spatial.transform)."""
    q = np.asarray(q, dtype=np.float64)
    if order == "wxyz":
        q = q[[1, 2, 3, 0]]  # scipy oczekuje (x, y, z, w)
    return Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()


def make_se3(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).ravel()
    return T


def transform_points(T: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """X_W = [I 0] T X_C  (punkty jako wiersze Nx3)."""
    return xyz @ T[:3, :3].T + T[:3, 3]


def depth_to_points(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                    mask: Optional[np.ndarray] = None, step: int = 1,
                    min_depth: float = 0.0, max_depth: float = np.inf,
                    return_pixels: bool = False):
    """
    Mapa głębi -> chmura punktów w układzie kamery.
        X = (c - cx) / fx * d,   Y = (r - cy) / fy * d,   Z = d
    (na wykładzie x = c - W/2 + 0.5 - tu zamiast środka zdjęcia używamy punktu głównego
    z kalibracji, co jest dokładniejsze dla zdjęć po rektyfikacji).
    """
    H, W = depth.shape
    rr, cc = np.mgrid[0:H:step, 0:W:step]
    d = depth[::step, ::step]
    valid = np.isfinite(d) & (d > min_depth) & (d < max_depth)
    if mask is not None:
        valid &= mask[::step, ::step]
    r, c, z = rr[valid], cc[valid], d[valid].astype(np.float64)
    X = (c - cx) / fx * z
    Y = (r - cy) / fy * z
    xyz = np.stack([X, Y, z], axis=1)
    if return_pixels:
        return xyz, r, c
    return xyz


def roi_mask(shape: Tuple[int, int], roi_rows, roi_cols) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = True
    return m


def voxel_downsample(xyz: np.ndarray, voxel: float, values: Optional[np.ndarray] = None):
    """Prosty voxel grid (średnia w wokselu) w czystym NumPy."""
    if voxel is None or voxel <= 0 or len(xyz) == 0:
        return (xyz, values) if values is not None else xyz
    origin = xyz.min(axis=0)
    idx = np.floor((xyz - origin) / voxel).astype(np.int64)
    _, inv, counts = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, xyz)
    out /= counts[:, None]
    if values is None:
        return out
    v = np.zeros(len(counts))
    np.add.at(v, inv, values.astype(np.float64))
    return out, v / counts
