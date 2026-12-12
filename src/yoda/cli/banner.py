"""yoda banner: an original pixel-art owl-sage mascot holding a data cube + block wordmark.

The sprite is drawn with Unicode upper-half blocks: each terminal cell shows two vertical pixels
(foreground = top pixel, background = bottom pixel).
"""

from __future__ import annotations

from rich.console import Console
from rich.text import Text

from yoda import __version__

PALETTE = {
    "D": "#1B5E20",  # dark green outline
    "G": "#43A047",  # green feathers
    "L": "#A5D6A7",  # light belly
    "W": "#F1F8E9",  # eye whites
    "K": "#263238",  # glasses frame / pupils
    "Y": "#FFB300",  # beak, feet
    "C": "#26C6DA",  # data cube
    "c": "#00838F",  # cube shade
}

# 16 x 16 owl-sage (original design): ear tufts, round glasses, beak, belly, glowing data cube, feet.
SPRITE = [
    "..D..........D..",
    ".DGD........DGD.",
    ".DGGDDDDDDDDGGD.",
    "DGGGGGGGGGGGGGGD",
    "DGKKKKGGGGKKKKGD",
    "DKWWWWKKKKWWWWKD",
    "DKWKKWKGGKWKKWKD",
    "DKWWWWKYYKWWWWKD",
    "DGKKKKGYYGKKKKGD",
    "DGLLLLLLLLLLLLGD",
    "DGLLLcCCCcLLLLGD",
    "DGLLLCCCCCLLLLGD",
    "DGGLLcCCCcLLLGGD",
    ".DGGGGGGGGGGGGD.",
    "..DDDYYDDYYDDD..",
    ".....YY..YY.....",
]

FONT = {
    "Y": ["█   █", " █ █ ", "  █  ", "  █  ", "  █  "],
    "O": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "D": ["████ ", "█   █", "█   █", "█   █", "████ "],
    "A": [" ███ ", "█   █", "█████", "█   █", "█   █"],
}
WORD_COLORS = ["#81C784", "#66BB6A", "#4CAF50", "#43A047", "#2E7D32"]


def sprite_lines() -> list[Text]:
    lines: list[Text] = []
    for y in range(0, len(SPRITE), 2):
        top, bot = SPRITE[y], SPRITE[y + 1]
        t = Text()
        for a, b in zip(top, bot):
            fg, bg = PALETTE.get(a), PALETTE.get(b)
            if fg and bg:
                t.append("▀", style=f"{fg} on {bg}")
            elif fg:
                t.append("▀", style=fg)
            elif bg:
                t.append("▄", style=bg)
            else:
                t.append(" ")
        lines.append(t)
    return lines


def wordmark_lines(word: str = "YODA") -> list[Text]:
    rows = []
    for r in range(5):
        t = Text()
        for ch in word:
            t.append(FONT[ch][r] + " ", style=f"bold {WORD_COLORS[r]}")
        rows.append(t)
    return rows


def render(console: Console, model_label: str | None = None, workspace: str | None = None,
           tables: int | None = None) -> None:
    if not console.is_terminal or console.width < 60:
        console.print(Text("yoda", style="bold green") + Text(f" v{__version__}: ask your business data, locally",
                                                              style="dim"))
        return
    left = sprite_lines()
    right = wordmark_lines() + [
        Text("Ask your business data. Locally.", style="italic #A5D6A7"),
        Text(f"v{__version__}", style="dim"),
        Text(""),
    ]
    info = []
    if model_label:
        info.append(Text("model ", style="dim") + Text(model_label, style="#26C6DA"))
    if workspace:
        info.append(Text("ws    ", style="dim") + Text(workspace, style="#FFB300") +
                    (Text(f"  ({tables} tables)", style="dim") if tables is not None else Text("")))
    console.print()
    for i in range(max(len(left), len(right))):
        row = Text("  ")
        row.append_text(left[i] if i < len(left) else Text(" " * 16))
        row.append("   ")
        if i < len(right):
            row.append_text(right[i])
        console.print(row)
    for line in info:
        console.print(Text("  ") + line)
    console.print(Text("  /help for commands · ask anything about your data · Ctrl-D to quit", style="dim"))
    console.print()
