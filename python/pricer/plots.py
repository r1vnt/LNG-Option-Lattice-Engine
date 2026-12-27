"""Shared publication-quality Matplotlib style and figure-saving utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Colorblind-safe Okabe-Ito-inspired palette for LNG / UNG / TTF / SPY / SPX charts.
PALETTE: dict[str, str] = {
    "lng": "#0072B2",  # Deep blue (Cheniere Energy)
    "ung": "#D55E00",  # Vermilion (Henry Hub / UNG)
    "ttf": "#009E73",  # Bluish green (European TTF)
    "spread": "#CC79A7",  # Reddish purple (TTF - 1.15*HH export spread)
    "spy": "#56B4E9",  # Sky blue (SPY)
    "spx": "#333333",  # Charcoal (^SPX)
    "accent": "#E69F00",  # Orange highlight (ex-dividend dates / exercise boundary)
    "muted": "#888888",  # Neutral grey
}


def apply_plot_style() -> None:
    """Apply clean, consistent publication styling to Matplotlib."""
    plt.rcParams.update(
        {
            "figure.figsize": (8.5, 4.8),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
        }
    )


def save_figure(
    fig: Figure,
    name: str,
    *,
    figures_dir: Path | str = "figures",
    formats: tuple[str, ...] = ("png", "pdf"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Save a Matplotlib Figure in requested formats (default PNG 300 DPI + PDF)."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    saved: list[Path] = []
    for ext in formats:
        ext_clean = ext.lstrip(".")
        path = out_dir / f"{stem}.{ext_clean}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        saved.append(path)
    if close:
        plt.close(fig)
    return saved
