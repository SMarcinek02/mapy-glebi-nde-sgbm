"""Wspólne funkcje do wykresów (spójne kolory metod we wszystkich notebookach)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# stała paleta: ta sama metoda = ten sam kolor na każdym wykresie
_PALETTE = ["#2a78b5", "#e07b28", "#2f9e57", "#c43c5c", "#8159b8", "#8a6a3b", "#d264b6", "#5f6b73"]
_ORDER = ["sgbm", "unidepth", "depth_anything_vitl_indoor", "depth_anything_vits_indoor",
          "depth_pro", "metric3d_convnext_large"]


def method_color(method: str) -> str:
    base = method.replace("_corrected", "")
    idx = _ORDER.index(base) if base in _ORDER else (sum(map(ord, base)) % len(_PALETTE))
    return _PALETTE[idx % len(_PALETTE)]


def method_style(method: str) -> dict:
    return {"color": method_color(method), "linestyle": "--" if method.endswith("_corrected") else "-"}


def show_depth(ax, depth, title="", vmin=None, vmax=None, cmap="turbo"):
    d = np.where(depth > 0, depth, np.nan)
    im = ax.imshow(d, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    return im


def savefig(fig, path: Path, dpi=150):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"zapisano: {path}")
