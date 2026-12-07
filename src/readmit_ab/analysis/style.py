"""Shared figure style for every offline study.

All figures end up in slides and in the written report, so they share one visual grammar: a 16:9 canvas,
a title that states the finding (not the chart type), a grey subtitle with the method, direct labels
instead of legends, and a fixed colour per variant that matches the Grafana dashboard (A = slate,
B = teal). matplotlib is imported lazily so that the numerical part of every study can be imported and
unit-tested on machines where matplotlib is not installed.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

COLOR_A = "#5B6C7D"
COLOR_B = "#0F8B8D"
COLOR_ACCENT = "#E3A008"
COLOR_BAD = "#C0392B"
COLOR_INK = "#1F2933"
COLOR_MUTED = "#7B8794"
COLOR_GRID = "#CBD2D9"

#: 16:9 canvas in inches: drops into a slide without cropping and into the report at full text width.
FIGSIZE = (10.0, 5.625)


def have_matplotlib() -> bool:
    """Return True when matplotlib can be imported (figures are skipped otherwise)."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def apply_style() -> None:
    """Set the matplotlib rcParams shared by every figure of the project.

    The non-interactive Agg backend is forced because the studies run inside a container without a
    display; choosing it here keeps every study free of backend boilerplate.
    """
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": COLOR_INK,
            "axes.labelcolor": COLOR_INK,
            "axes.edgecolor": COLOR_INK,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.color": COLOR_GRID,
            "grid.linewidth": 0.8,
            "xtick.color": COLOR_INK,
            "ytick.color": COLOR_INK,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
        }
    )


def new_figure(ncols: int = 1, **kwargs: Any) -> tuple[Any, Any]:
    """Create a styled 16:9 figure and return ``(fig, ax)`` (``ax`` is a list when ``ncols > 1``).

    Room is reserved at the top for the two-line heading drawn by :func:`heading` and at the bottom for
    the source footnote, so that study code never has to tune margins by hand.
    """
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(1, ncols, figsize=FIGSIZE, **kwargs)
    fig.subplots_adjust(left=0.085, right=0.955, top=0.80, bottom=0.15, wspace=0.28)
    if ncols == 1:
        return fig, axes
    return fig, list(axes)


def heading(fig: Any, title: str, subtitle: str = "") -> None:
    """Write the finding as a bold left-aligned title, with the method as a muted subtitle.

    Long sentences are wrapped rather than shrunk: a finding stated in full is worth a second line, and
    wrapping keeps the text inside the 16:9 canvas so the exported figure keeps its aspect ratio.
    """
    title_lines = textwrap.wrap(title, 84) or [""]
    top = 0.965 + 0.058 * (len(title_lines) - 1)
    fig.text(
        0.02, top, "\n".join(title_lines), ha="left", va="top", fontsize=14.5, fontweight="bold",
        color=COLOR_INK, linespacing=1.25,
    )  # fmt: skip
    if subtitle:
        fig.text(
            0.02, 0.905, "\n".join(textwrap.wrap(subtitle, 128)), ha="left", va="top", fontsize=10.5,
            color=COLOR_MUTED, linespacing=1.3,
        )  # fmt: skip


def footnote(fig: Any, text: str) -> None:
    """Add a small source / method note in the bottom-left corner of the figure."""
    fig.text(
        0.02, 0.012, "\n".join(textwrap.wrap(text, 165)), ha="left", va="bottom", fontsize=8.5, color=COLOR_MUTED
    )  # fmt: skip


def direct_label(ax: Any, x: float, y: float, text: str, color: str, **kwargs: Any) -> None:
    """Label a series next to its last point instead of using a legend box.

    Direct labels remove the eye travel between a legend and the lines, which matters on a slide that is
    shown for a few seconds.
    """
    options: dict[str, Any] = {
        "xytext": (6, 0),
        "textcoords": "offset points",
        "ha": "left",
        "va": "center",
        "fontsize": 10,
        "fontweight": "bold",
        "color": color,
        "annotation_clip": False,
    }
    options.update(kwargs)
    ax.annotate(text, xy=(x, y), **options)


def reference_line(ax: Any, value: float, label: str = "", axis: str = "y", color: str = COLOR_INK) -> None:
    """Draw a thin dashed reference line (nominal alpha, guardrail, ground truth) with an optional label."""
    if axis == "y":
        ax.axhline(value, color=color, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        if label:
            ax.annotate(
                label,
                xy=(0.995, value),
                xycoords=("axes fraction", "data"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=9,
                color=color,
            )
    else:
        ax.axvline(value, color=color, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        if label:
            ax.annotate(
                label,
                xy=(value, 0.985),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=9,
                color=color,
            )


def thousands(value: float, _pos: int | None = None) -> str:
    """Format a count for an axis tick: 180000 -> '180k', 1000000 -> '1M'."""
    magnitude = abs(value)
    if magnitude >= 1e6:
        return f"{value / 1e6:g}M"
    if magnitude >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def format_count_axis(axis: Any) -> None:
    """Use compact 10k / 1M tick labels on a count axis (also removes log-scale minor labels)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter

    axis.set_major_formatter(FuncFormatter(thousands))
    axis.set_minor_formatter(NullFormatter())


def save(fig: Any, name: str, reports_dir: str | Path | None = None) -> list[str]:
    """Write ``<reports_dir>/figures/<name>.png`` and ``.svg``, close the figure, return both paths.

    PNG (200 dpi) goes into the slides, SVG into the report so that text stays selectable and sharp.
    ``reports_dir`` defaults to the configured reports directory.
    """
    import matplotlib.pyplot as plt

    if reports_dir is None:
        from readmit_ab.config import get_settings

        reports_dir = get_settings().reports_dir
    out_dir = Path(reports_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "svg"):
        path = out_dir / f"{name}.{suffix}"
        fig.savefig(path)
        paths.append(str(path))
    plt.close(fig)
    return paths
