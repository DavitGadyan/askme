"""Charts: PNG via matplotlib (saved) and text via plotext (terminal)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from yoda.util import slugify

GREENS = ["#2E7D32", "#26C6DA", "#FFB300", "#81C784", "#7E57C2", "#EF5350", "#8D6E63", "#43A047"]


def _pick_xy(df: pd.DataFrame, x: str | None, y: str | list[str] | None) -> tuple[str, list[str]]:
    cols = list(df.columns)
    if x is None or x not in cols:
        non_num = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        x = non_num[0] if non_num else cols[0]
    if isinstance(y, str):
        y = [y]
    if not y or any(c not in cols for c in y):
        y = [c for c in cols if c != x and pd.api.types.is_numeric_dtype(df[c])][:3]
    if not y:
        raise ValueError("no numeric column to plot")
    return x, y


def save_png(df: pd.DataFrame, path: Path, kind: str = "bar", x: str | None = None, y=None,
             title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, ys = _pick_xy(df, x, y)
    data = df.head(60)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=110)
    labels = data[x].astype(str)
    if kind == "line":
        for i, c in enumerate(ys):
            ax.plot(labels, data[c], marker="o", color=GREENS[i % len(GREENS)], label=c, linewidth=2)
    elif kind == "pie":
        ax.pie(data[ys[0]], labels=labels, colors=GREENS, autopct="%1.0f%%", startangle=90)
        ax.axis("equal")
    elif kind == "scatter":
        ax.scatter(data[x], data[ys[0]], color=GREENS[0])
        ax.set_xlabel(x)
        ax.set_ylabel(ys[0])
    else:
        width = 0.8 / len(ys)
        idx = range(len(data))
        for i, c in enumerate(ys):
            ax.bar([j + i * width for j in idx], data[c], width=width, color=GREENS[i % len(GREENS)], label=c)
        ax.set_xticks([j + width * (len(ys) - 1) / 2 for j in idx])
        ax.set_xticklabels(labels)
    if kind != "pie":
        if len(ys) > 1:
            ax.legend()
        plt.setp(ax.get_xticklabels(), rotation=35 if len(data) > 6 else 0, ha="right" if len(data) > 6 else "center")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    ax.set_title(title or f"{', '.join(ys)} by {x}", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def chart_path(reports_dir: Path, title: str) -> Path:
    base = slugify(title or "chart", 50)
    p = reports_dir / f"{base}.png"
    i = 2
    while p.exists():
        p = reports_dir / f"{base}_{i}.png"
        i += 1
    return p


def terminal_chart(df: pd.DataFrame, kind: str = "bar", x: str | None = None, y=None, title: str = "",
                   width: int = 90, height: int = 20) -> str:
    import plotext as plt

    x, ys = _pick_xy(df, x, y)
    data = df.head(40)
    plt.clear_figure()
    plt.plotsize(width, height)
    plt.theme("clear")
    labels = [str(v)[:14] for v in data[x]]
    if kind == "line":
        for c in ys:
            plt.plot(list(range(len(labels))), [float(v) if pd.notna(v) else 0 for v in data[c]], label=c,
                     marker="braille")
        step = max(1, len(labels) // 10)
        plt.xticks(list(range(0, len(labels), step)), labels[::step])
    elif len(ys) == 1:
        plt.bar(labels, [float(v) if pd.notna(v) else 0 for v in data[ys[0]]], orientation="horizontal"
                if len(labels) > 8 else "vertical", color="green")
    else:
        plt.multiple_bar(labels, [[float(v) if pd.notna(v) else 0 for v in data[c]] for c in ys], labels=ys)
    plt.title(title or f"{', '.join(ys)} by {x}")
    return plt.build()
