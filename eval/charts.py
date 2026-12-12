"""Draw the README charts from the aggregate scores in results/, in dark mode.

python eval/charts.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
THEME = {
    "surface": "#0d1117",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#262c36",
    # the same colors as the diagram: blue for retrieval, orange for local models
    "new": "#338ced",
    "model": "#e76624",
    "old": "#6e7681",
}
# windows' icon font; the diagram is drawn without icons where it is missing
ICON_FONT = "C:/Windows/Fonts/SegoeIcons.ttf"
# matplotlib measures every font with the text "lp", which an icon font doesn't have
warnings.filterwarnings("ignore", message="Glyph 1(08|12) .* missing from font")
# each step of the new search, in the order it was added
RETRIEVAL_STEPS = {
    "baseline": "First version (Chroma, nomic-embed)",
    "v2-keyword": "Keywords only (BM25)",
    "v2-dense-no-vision": "bge-m3, scanned pages skipped",
    "v2-dense": "bge-m3, scans read by gemma4",
    "v2-hybrid": "BM25 + bge-m3, fused",
    "v2-rerank": "+ reranker on both result lists",
    "v2-exam-ft": "+ both fine-tuned on the courses",
}


CHAT_MODELS = {
    "v2-llama3.2": "Llama 3.2 3B",
    "v2-gemma4": "Gemma 4 E4B",
    "v2-qwen3": "Qwen3 8B",
}


def runs_of(system: str) -> list[dict]:
    """Every measured run of a system: the first one, then its repeats (system-run2.json...)."""
    paths = [RESULTS / f"{system}.json", *sorted(RESULTS.glob(f"{system}-run*.json"))]
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.exists()]


def read(system: str) -> dict | None:
    path = RESULTS / f"{system}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def style(axes: Axes) -> None:
    axes.set_facecolor(THEME["surface"])
    axes.set_axisbelow(True)
    axes.grid(axis="x", color=THEME["grid"], linewidth=1)
    axes.tick_params(colors=THEME["muted"], length=0, labelsize=11)
    for side in axes.spines.values():
        side.set_visible(False)


def title(axes: Axes, text: str, detail: str) -> None:
    axes.text(0, 1.14, text, transform=axes.transAxes, color=THEME["text"], fontsize=15)
    axes.text(0, 1.05, detail, transform=axes.transAxes, color=THEME["muted"], fontsize=11)


def draw_retrieval() -> plt.Figure:
    steps = [(name, read(system)) for system, name in RETRIEVAL_STEPS.items()]
    steps = [(name, result) for name, result in steps if result is not None]
    scores = [100 * result["retrieval"]["recall@5"] for _, result in steps]
    figure, axes = plt.subplots(figsize=(7.4, 0.5 * len(steps) + 1.2))
    figure.set_facecolor(THEME["surface"])
    style(axes)
    colors = [THEME["old"]] + [THEME["new"]] * (len(steps) - 1)
    axes.barh([name for name, _ in steps], scores, height=0.6, color=colors)
    for row, score in enumerate(scores):
        axes.text(score + 1, row, f"{score:.0f}%", va="center", color=THEME["text"], fontsize=12)
    axes.invert_yaxis()
    axes.set_xlim(0, 105)
    axes.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    first = steps[0][1]["questions"]["answerable"]
    title(axes, "Right page in the top 5", f"{first} questions, exams held out of the index")
    return figure


def draw_models() -> plt.Figure | None:
    """Two panels, not two axes on one chart: answer quality and answer time per chat model.

    A model measured several times shows its mean, with a line from its lowest to highest run.
    """
    models = [(name, runs_of(system)) for system, name in CHAT_MODELS.items()]
    models = [(name, runs) for name, runs in models if runs]
    if not models:
        return None
    names = [name for name, _ in models]
    figure, (quality, speed) = plt.subplots(1, 2, figsize=(8.4, 0.55 * len(models) + 1.5))
    figure.set_facecolor(THEME["surface"])
    accuracy = [[100 * run["answers"]["accuracy"] for run in runs] for _, runs in models]
    seconds = [[run["latency"]["median_seconds"] for run in runs] for _, runs in models]
    panels = ((quality, accuracy, "{:.0f}%", 105), (speed, seconds, "{:.1f} s", None))
    for axes, measured, label, limit in panels:
        style(axes)
        means = [sum(values) / len(values) for values in measured]
        axes.barh(names, means, height=0.6, color=THEME["model"])
        right = limit or max(max(values) for values in measured) * 1.25
        for row, (mean, values) in enumerate(zip(means, measured, strict=True)):
            if len(values) > 1:
                axes.plot(
                    [min(values), max(values)], [row, row], color=THEME["text"], linewidth=1.5
                )
            axes.text(max(values) + right * 0.015, row, label.format(mean), va="center",
                      color=THEME["text"], fontsize=12)  # fmt: skip
        axes.set_xlim(0, right)
        axes.invert_yaxis()
    speed.set_yticks(range(len(names)), [""] * len(names))
    quality.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    speed.xaxis.set_major_formatter(lambda value, _: f"{value:.0f} s")
    repeated = max(len(runs) for _, runs in models)
    detail = (
        f"same 5 pages; mean of {repeated} runs where repeated" if repeated > 1 else "same 5 pages"
    )
    title(quality, "Correct answers", detail)
    title(speed, "Median time for a full answer", "on an 8 GB laptop gpu")
    figure.subplots_adjust(wspace=0.22)
    return figure


def draw_architecture() -> plt.Figure:
    figure = plt.figure(figsize=(9.4, 3.9))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, 9.4), ylim=(0, 3.9))
    axes.axis("off")
    icons = FontProperties(fname=ICON_FONT) if Path(ICON_FONT).exists() else None
    columns, top, bottom, width, height = (0.95, 2.8, 4.65, 6.5, 8.35), 2.6, 0.8, 1.62, 1.12

    def card(x: float, y: float, icon: int, name: str, role: str, color: str) -> None:
        left, base = x - width / 2, y - height / 2
        shape = "round,pad=0,rounding_size=0.12"
        axes.add_patch(
            FancyBboxPatch(
                (left, base), width, height, boxstyle=shape, facecolor=color + "1f",
                edgecolor=color, linewidth=1.6,
            )
        )  # fmt: skip
        badge = (left + 0.27, y + 0.24)
        axes.add_patch(Circle(badge, 0.17, facecolor=color, edgecolor="none"))
        if icons is not None:
            axes.text(*badge, chr(icon), fontproperties=icons, fontsize=11, ha="center",
                      va="center", color=THEME["surface"])  # fmt: skip
        axes.text(left + 0.52, y + 0.24, name, va="center", color=THEME["text"], fontsize=11.5)
        axes.text(x, y - 0.2, role, ha="center", va="center", color=THEME["muted"],
                  fontsize=9.5, linespacing=1.25)  # fmt: skip

    def arrow(start: tuple[float, float], end: tuple[float, float], color: str) -> None:
        head = {"arrowstyle": "-|>", "color": color, "linewidth": 1.5, "mutation_scale": 12}
        axes.annotate("", xy=end, xytext=start, arrowprops=head)

    # one color per kind of step
    kinds = {
        "input": "#9887ef",
        "retrieval": "#338ced",
        "local model": "#e76624",
        "guardrail": "#0aac23",
    }
    answering = (
        (0xE8BD, "Question", "from the app,\nor Claude by MCP", kinds["input"]),
        (0xE721, "Search", "BM25 + bge-m3,\nfused (RRF)", kinds["retrieval"]),
        (0xE71C, "Rerank", "cross-encoder keeps\nthe 5 best pages", kinds["retrieval"]),
        (0xE99A, "Answer", "qwen3 8B cites pages\nor declines", kinds["local model"]),
        (0xEA18, "Check", "drops citations of\npages never shown", kinds["guardrail"]),
    )
    indexing = (
        (0xE8B7, "Courses", "pdf, code, notes,\npast exams", kinds["input"]),
        (0xEE6F, "Read", "PyMuPDF; gemma4\nreads the scans", kinds["local model"]),
        (0xE8C6, "Chunk", "one per page, with\ncourse and type", kinds["retrieval"]),
        (0xEE94, "Index", "Chroma vectors\n+ BM25 keywords", kinds["retrieval"]),
    )
    for x, step in zip(columns, answering, strict=True):
        card(x, top, *step)
    for x, step in zip(columns, indexing, strict=False):
        card(x, bottom, *step)
    for row, count in ((top, 5), (bottom, 4)):
        for left, right in zip(columns[: count - 1], columns[1:count], strict=True):
            arrow((left + width / 2 + 0.02, row), (right - width / 2 - 0.02, row), THEME["muted"])
    # the index feeds the search: up from the index card, then left, then up into the search card
    middle = (top + bottom) / 2
    link = "#338ced"
    axes.plot([columns[3], columns[3], columns[1]], [bottom + height / 2, middle, middle],
              color=link, linewidth=1.5)  # fmt: skip
    arrow((columns[1], middle), (columns[1], top - height / 2), link)
    # legend, right-aligned on the line of the first row label
    legend_y = top + height / 2 + 0.24
    labels = [
        axes.text(0, legend_y, kind, va="center", color=THEME["muted"], fontsize=9.5)
        for kind in kinds
    ]
    # measure each label as drawn, then lay the entries out from the right edge
    renderer = figure.canvas.get_renderer()
    to_data = axes.transData.inverted()
    widths = [
        to_data.transform((label.get_window_extent(renderer).width, 0))[0]
        - to_data.transform((0, 0))[0]
        for label in labels
    ]
    x = columns[4] + width / 2
    for label, color, text_width in reversed(
        list(zip(labels, kinds.values(), widths, strict=True))
    ):
        x -= text_width
        label.set_x(x)
        axes.add_patch(Circle((x - 0.13, legend_y), 0.06, facecolor=color, edgecolor="none"))
        x -= 0.5
    for y, label in (
        (top + height / 2 + 0.2, "ANSWERING"),
        (bottom + height / 2 + 0.2, "INDEXING"),
    ):
        axes.text(columns[0] - width / 2, y, label, color=THEME["muted"], fontsize=9,
                  fontweight="bold")  # fmt: skip
    return figure


def main() -> None:
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    charts = {"architecture": draw_architecture, "retrieval": draw_retrieval, "models": draw_models}
    for name, draw in charts.items():
        figure = draw()
        # a chart whose results don't exist yet is skipped
        if figure is None:
            continue
        path = DOCS / f"{name}.png"
        figure.savefig(
            path, dpi=160, facecolor=THEME["surface"], bbox_inches="tight", pad_inches=0.2
        )
        plt.close(figure)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
