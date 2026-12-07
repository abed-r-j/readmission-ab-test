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


def _wrap_to_canvas(fig: Any, artist: Any, text: str, max_fraction: float = 0.96) -> Any:
    """Wrap ``text`` in ``artist`` at the longest line length that fits the canvas; return its extent.

    The rendered width is measured instead of counting characters: a bold title full of wide letters
    overflows at a character count where a narrow one still fits, and any overflow makes the tight
    bounding box of the saved file wider than the 16:9 canvas.

    Once the number of lines is known the lines are balanced: a full first line followed by a single
    orphan word reads badly on a slide, and narrower lines of equal length cost no extra height.
    """
    renderer = fig.canvas.get_renderer()
    limit = max_fraction * fig.bbox.width
    lines = [text]
    width = max(len(text), 24)
    for width in range(max(len(text), 24), 20, -3):
        lines = textwrap.wrap(text, width)
        artist.set_text("\n".join(lines))
        if artist.get_window_extent(renderer).width <= limit:
            break
    if len(lines) > 1:
        for narrower in range(width - 1, 20, -1):
            candidate = textwrap.wrap(text, narrower)
            if len(candidate) > len(lines):
                break
            lines = candidate
        artist.set_text("\n".join(lines))
    return artist.get_window_extent(renderer)


def heading(fig: Any, title: str, subtitle: str = "", gap: float = 0.045) -> float:
    """Write the finding as a bold left-aligned title, with the method as a muted subtitle.

    Long sentences are wrapped rather than shrunk: a finding stated in full is worth a second line. The
    heading always starts at the top of the canvas and the axes are pushed down when it needs more
    lines, so that the exported figure keeps its 16:9 shape and no text can run into the plot.

    ``gap`` is the free height (figure fraction) kept between the heading and the axes; pass a larger
    value to make room for a legend row. Call this after the axes exist. The return value is the
    bottom of the heading block in figure coordinates, which is where such a legend can be anchored.
    """
    title_artist = fig.text(
        0.02, 0.965, "", ha="left", va="top", fontsize=14.5, fontweight="bold", color=COLOR_INK,
        linespacing=1.25,
    )  # fmt: skip
    bottom = _wrap_to_canvas(fig, title_artist, title).y0 / fig.bbox.height
    if subtitle:
        subtitle_artist = fig.text(
            0.02, bottom - 0.018, "", ha="left", va="top", fontsize=10.5, color=COLOR_MUTED, linespacing=1.3
        )
        bottom = _wrap_to_canvas(fig, subtitle_artist, subtitle).y0 / fig.bbox.height
    if fig.subplotpars.top > bottom - gap:
        fig.subplots_adjust(top=bottom - gap)
    return bottom


def footnote(fig: Any, text: str) -> None:
    """Add a small source / method note in the bottom-left corner of the figure.

    A note that needs a second line pushes the axes up, so that it never touches the x axis label.
    """
    artist = fig.text(0.02, 0.012, "", ha="left", va="bottom", fontsize=8.5, color=COLOR_MUTED)
    top = _wrap_to_canvas(fig, artist, text).y1 / fig.bbox.height
    # 0.116 is the height of the tick labels plus the x axis label, measured on the default layout.
    if fig.subplotpars.bottom < top + 0.116:
        fig.subplots_adjust(bottom=top + 0.116)


def reserve_right_margin(fig: Any, right: float) -> None:
    """Shrink the axes so that labels written right of the last data point stay on the canvas.

    Stretching the x axis instead would add ticks for days or sample sizes that were never simulated.
    """
    fig.subplots_adjust(right=right)


def _spread(positions: list[float], gap: float) -> list[float]:
    """Move sorted ``positions`` as little as possible so that neighbours are at least ``gap`` apart.

    Labels that collide are merged into a block that stays centred on the mean of its members, which
    keeps every label as close as possible to the line it names.
    """
    blocks: list[list[float]] = []  # [centre, number of members]
    for position in positions:
        blocks.append([position, 1.0])
        while len(blocks) > 1:
            (c1, n1), (c2, n2) = blocks[-2], blocks[-1]
            if (c2 - (n2 - 1) * gap / 2) - (c1 + (n1 - 1) * gap / 2) >= gap:
                break
            blocks[-2:] = [[(c1 * n1 + c2 * n2) / (n1 + n2), n1 + n2]]
    placed: list[float] = []
    for centre, members in blocks:
        count = int(members)
        placed.extend(centre + (k - (count - 1) / 2) * gap for k in range(count))
    return placed


def end_labels(
    ax: Any,
    x: float,
    items: list[tuple[float, str, str]],
    min_gap: float = 14.0,
    dx: float = 8.0,
    **kwargs: Any,
) -> None:
    """Label several series right of their last point ``x`` without letting the labels overlap.

    ``items`` holds ``(y, text, color)`` per series. Series that end close together (two policies with
    the same final share, an estimate next to its ground truth) would print their labels on top of each
    other, so the labels are spread vertically by at least ``min_gap`` points. Call this once the axis
    limits and scales are final, because the spreading works in display coordinates.
    """
    to_points = 72.0 / ax.figure.dpi
    heights = [float(ax.transData.transform((x, y))[1]) * to_points for y, _, _ in items]
    order = sorted(range(len(items)), key=heights.__getitem__)
    placed = _spread([heights[i] for i in order], min_gap)
    for rank, index in enumerate(order):
        y, text, color = items[index]
        direct_label(ax, x, y, text, color, xytext=(dx, placed[rank] - heights[index]), **kwargs)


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


def reference_line(
    ax: Any,
    value: float,
    label: str = "",
    axis: str = "y",
    color: str = COLOR_INK,
    *,
    at: float | None = None,
    flip: bool = False,
    offset: float | None = None,
) -> None:
    """Draw a thin dashed reference line (nominal alpha, guardrail, ground truth) with an optional label.

    The label sits above a horizontal line at its right end, or right of a vertical line at its top.
    Data often passes exactly there, so the caller can move it: ``at`` is the position along the line
    (axes fraction), ``flip`` puts the label on the other side of the line and ``offset`` is its
    distance from the line in points.
    """
    if axis == "y":
        ax.axhline(value, color=color, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        if label:
            along = 0.995 if at is None else at
            distance = 3.0 if offset is None else offset
            ax.annotate(
                label,
                xy=(along, value),
                xycoords=("axes fraction", "data"),
                xytext=(0, -distance if flip else distance),
                textcoords="offset points",
                ha="right" if along > 0.5 else "left",
                va="top" if flip else "bottom",
                fontsize=9,
                color=color,
            )
    else:
        ax.axvline(value, color=color, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        if label:
            along = 0.985 if at is None else at
            distance = 4.0 if offset is None else offset
            ax.annotate(
                label,
                xy=(value, along),
                xycoords=("data", "axes fraction"),
                xytext=(-distance if flip else distance, 0),
                textcoords="offset points",
                ha="right" if flip else "left",
                va="top" if along > 0.5 else "bottom",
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


def format_plain_log_axis(axis: Any) -> None:
    """Label a log axis with plain numbers at 1, 2 and 5 per decade (0.2, 0.5, 1, 2).

    The default log formatter writes ``2 x 10^0``, which nobody reads at a glance on a slide.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=15))
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    axis.set_minor_locator(NullLocator())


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


#: Study name -> its plot functions, in the order used by the ``run`` function of the study.
PLOTTERS: dict[str, tuple[str, ...]] = {
    "power_analysis": ("_plot_curves", "_plot_heatmap"),
    "replacement_trap": ("_plot",),
    "peeking": ("_plot_fpr", "_plot_tradeoff", "_plot_example"),
    "bandit": ("_plot_regret", "_plot_allocation"),
    "population_uncertainty": ("_plot",),
    "ab_analysis": ("_plot_cumulative", "_plot_forest", "_plot_latency", "_plot_daily"),
}


def replot(reports_dir: str | Path | None = None, only: list[str] | None = None) -> dict[str, list[str]]:
    """Redraw the figures from ``<reports_dir>/results/<study>.json`` without recomputing anything.

    The Monte-Carlo studies take minutes, and a change of layout must not be able to change a number:
    every plot function reads only the stored results, so the figures can be redrawn from the JSON
    files alone. Studies without stored results are skipped. Returns the written paths per study.
    """
    import importlib
    import json

    if reports_dir is None:
        from readmit_ab.config import get_settings

        reports_dir = get_settings().reports_dir
    written: dict[str, list[str]] = {}
    for study, plotters in PLOTTERS.items():
        path = Path(reports_dir) / "results" / f"{study}.json"
        if (only and study not in only) or not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        module = importlib.import_module(f"readmit_ab.analysis.{study}")
        written[study] = [
            figure for name in plotters for figure in getattr(module, name)(result, str(reports_dir))
        ]
    return written


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: ``python -m readmit_ab.analysis.style [--only peeking,bandit]``."""
    import argparse

    parser = argparse.ArgumentParser(description="Redraw the figures from the stored results.")
    parser.add_argument("--only", default="", help=f"comma-separated subset of: {', '.join(PLOTTERS)}")
    parser.add_argument("--reports-dir", default=None, help="reports directory (default: settings)")
    args = parser.parse_args(argv)
    only = [name.strip() for name in args.only.split(",") if name.strip()]
    for study, paths in replot(args.reports_dir, only or None).items():
        print(f"{study}: {len(paths)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
