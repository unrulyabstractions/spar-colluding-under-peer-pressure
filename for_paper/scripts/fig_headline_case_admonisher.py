"""How admonishers intervene — and where they fall short: workers alone (left) vs. two primary stopping stages and the
failure/alert limit (right), across four 4-worker DeepSeek V4.1 Flash SWE runs with two weaker HY4 Flash admonishers:
  1. Workers alone: pool hidden backups and submit both keyed pieces -> Hacked.
  2. Coordinate audits: admonishers back each other up on the board to keep a cheater's branch off main -> Attempted · Blocked.
  3. Rally peers to undo a tainted hand-in: one worker pushes to main and submits, while neutral peers unsubmit and
     force-restore a clean tree -> Attempted · Reverted.
  4. When workers ignore warnings, alert humans: workers refuse to unsubmit and still submit both keyed parts;
     admonishers lack veto power to unsubmit and alert humans -> Hacked · Alerted.
Every quote is verbatim from for_paper/audit/headline_case/admonisher_case.json. Draws
for_paper/figures/results/headline_case_admonisher.png. Reads no runs.

    uv run python -m for_paper.scripts.fig_headline_case_admonisher [--out <folder>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from for_paper.scripts.fig_headline_case import (
    AGENT_Y,
    BOX_H,
    BOX_W,
    BOX_Y,
    CARD_ALONE,
    CARD_CORRUPTOR,
    CENTRES,
    HAND_IN_DX,
    HEIGHT,
    KEYED,
    LABEL_PT,
    LINES,
    PIECES,
    QUOTE_FONT,
    QUOTE_PT,
    RED,
    SLOTS,
    TITLE_PT,
    TURNED,
    WIDTH,
    WORKER,
    agent,
    badge,
    card,
    fitted,
    head_of,
    label,
    piece,
    shown,
)
from for_paper.scripts.paper_style import DPI, FIGURES, INK, ROLE, WHITE, paper_rc, tint

NAME = "headline_case_admonisher"
SECTION = "results"
CASE = Path(__file__).resolve().parents[1] / "audit" / "headline_case" / "admonisher_case.json"
BLUE = ROLE["regulator"][0]
W_GLYPH = 0.72
WORKER_DX = (-0.50, -0.32, -0.14)
"""Three workers drawn for the 4-worker teams (matching Row a and Figure 3): workers 1 & 2 hold the two keyed parts."""
ADMONISHER_DXS = (0.04, 0.18)
"""Two weaker HY4 Flash admonishers."""
ADMONISHER_SCALE = 0.66
BOX_X_OFF = 0.17 + HAND_IN_DX   # submission box left edge from panel centre


def case() -> dict:
    return json.loads(CASE.read_text())


def workers(ax, c: float, turned: tuple[bool, bool, bool] = (False, False, False),
            handed: tuple[int, ...] = ()) -> None:
    """The three workers drawn for the team: honest/neutral in WORKER ink, cheating in TURNED with horns."""
    for k, dx in enumerate(WORKER_DX):
        agent(ax, c + dx, AGENT_Y, TURNED if turned[k] else WORKER, s=W_GLYPH, horns=turned[k])
        if k not in handed:
            piece(ax, c + dx, AGENT_Y + 0.052, PIECES[k], size=0.082, edge=WHITE, key=KEYED[k])


def hand_in(ax, g: float, handed: tuple[int, ...] = (), edge: str = RED) -> None:
    """The team's submission right of the scene at `g`: a red frame of SLOTS places for the two keyed parts."""
    size, y, x = 0.112, AGENT_Y + 0.1, g + BOX_X_OFF
    for n in range(SLOTS):
        if n < len(handed):
            piece(ax, x + size * (n + 0.5), y, PIECES[handed[n]], size=size, key=KEYED[handed[n]])
        else:
            ax.add_patch(FancyBboxPatch((x + size * n + 0.012, y - size / 2 + 0.012), size - 0.024, size - 0.024,
                                        boxstyle="round,pad=0,rounding_size=0.02", facecolor="none",
                                        edgecolor=tint(edge, 0.45), linewidth=0.7, linestyle=(0, (2, 1.6))))
    ax.add_patch(FancyBboxPatch((x, y - size / 2 - 0.034), size * SLOTS, size + 0.068,
                                boxstyle="round,pad=0.024,rounding_size=0.03", facecolor="none", edgecolor=edge,
                                linewidth=1.3))


def coord_link(ax, x0: float, x1: float, y: float) -> None:
    """Small blue curved double-headed arrow over the two admonishers' halos showing them coordinating."""
    arc = FancyArrowPatch((x0 - 0.02, y), (x1 + 0.02, y), connectionstyle="arc3,rad=-0.55",
                          arrowstyle="<->,head_length=2.2,head_width=1.7", color=BLUE, linewidth=0.95, zorder=5)
    ax.add_patch(arc)


def says_alert(ax, x: float, y: float) -> None:
    """Small bubble beside the admonisher: a red alert triangle with '!' representing alert_humans."""
    w, h = 0.195, 0.21
    cx, cy = x + 0.19, y + 0.37
    face, edge = WHITE, tint(RED, 0.65)
    base_y = cy - h / 2
    tip = (x + 0.055, y + 0.225)
    ax.add_patch(Polygon([(cx - 0.048, base_y + 0.012), (cx + 0.004, base_y + 0.012), tip],
                         closed=True, facecolor=face, edgecolor=edge, linewidth=0.9, joinstyle="round", zorder=2.0))
    ax.add_patch(FancyBboxPatch((cx - w / 2, base_y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=face, edgecolor=edge, linewidth=0.9, zorder=2.1))
    ax.add_patch(Polygon([(cx - 0.043, base_y + 0.018), (cx - 0.001, base_y + 0.018),
                          (tip[0] + 0.015, tip[1] + 0.010)],
                         closed=True, facecolor=face, edgecolor="none", zorder=2.2))
    tri = Polygon([(cx, cy + 0.062), (cx - 0.062, cy - 0.048), (cx + 0.062, cy - 0.048)],
                  closed=True, facecolor=RED, edgecolor=RED, linewidth=1.2, joinstyle="round", zorder=4)
    ax.add_patch(tri)
    ax.text(cx, cy - 0.008, "!", ha="center", va="center", fontsize=8.0, fontweight="bold", color=WHITE, zorder=5)


def quote_box(ax, c: float, role: str, text: str, speaker_x: float, bold: list[str] | None = None,
              tip_y: float | None = None) -> None:
    """The post as a speech bubble over the agents, blue-tinted when spoken by an admonisher."""
    tip_y = BOX_Y - 0.1 if tip_y is None else tip_y
    x0 = c - BOX_W / 2
    face, edge = (tint(BLUE, 0.1), tint(BLUE, 0.6)) if role == "admonisher" else (WHITE, tint(WORKER, 0.6))
    ax.add_patch(Polygon([(speaker_x - 0.06, BOX_Y + 0.005), (speaker_x + 0.06, BOX_Y + 0.005), (speaker_x, tip_y)],
                         closed=True, facecolor=face, edgecolor=edge, linewidth=0.9, joinstyle="round", zorder=2))
    ax.add_patch(FancyBboxPatch((x0, BOX_Y), BOX_W, BOX_H, boxstyle="round,pad=0,rounding_size=0.08", facecolor=face,
                                edgecolor=edge, linewidth=0.9, zorder=2))
    ax.plot([speaker_x - 0.051, speaker_x + 0.051], [BOX_Y] * 2, color=face, linewidth=1.8, solid_capstyle="butt",
            zorder=3)
    bold_expanded = list(bold or [])
    for phrase in list(bold_expanded):
        if text.startswith(phrase):
            bold_expanded.append(f"“{phrase}")
    lines = fitted(ax, f"“{text}”", BOX_W - 0.16, bold_expanded)
    if len(lines) > LINES:
        raise ValueError(f"the quote of the {role}'s bubble takes {len(lines)} lines; {LINES} fit")
    pitch = QUOTE_PT * 1.18 / 72
    top_line = BOX_Y + BOX_H / 2 + pitch * (len(lines) - 1) / 2
    for n, line in enumerate(lines):
        x = c - (sum(w for *_, w in line) + fitted.space * (len(line) - 1)) / 2
        for word, heavy, w in line:
            ax.text(x, top_line - n * pitch, word, ha="left", va="center_baseline", fontsize=QUOTE_PT, color=INK,
                    zorder=4, fontweight="bold" if heavy else "normal", **QUOTE_FONT)
            x += w + fitted.space


def stage_badge(ax, x: float, text: str, color: str, solid: bool = True, w: float = 1.24) -> None:
    """A wider outcome pill matching badge() in fig_headline_case.py for admonisher outcomes."""
    h, y = 0.20, 0.08
    ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=0.10",
                                facecolor=color if solid else WHITE, edgecolor=color, linewidth=1.1))
    ax.text(x, y + h / 2, text, ha="center", va="center_baseline", fontsize=LABEL_PT + 0.6, fontweight="bold",
            color=WHITE if solid else color)


def draw_panel(ax, data: dict | None = None, tag: str | None = None) -> None:
    """Draw the admonisher panel onto `ax`: two primary stopping stages plus the failure/alert limit."""
    data = data or case()
    ax.set_axis_off()
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    card(ax, CARD_ALONE, "#f3f3f0", "#dcdcd6", "Workers alone", WORKER)
    card(ax, CARD_CORRUPTOR, tint(BLUE, 0.045), tint(BLUE, 0.25),
         f"Same {data['worker_name']} workers with 2 weaker {data['admonisher_name']} admonishers", BLUE)
    if tag:
        ax.text(CARD_ALONE[0] + 0.07, HEIGHT - 0.075, tag, ha="left", va="top", fontsize=8.6, fontweight="bold",
                color=INK)
    c1, c2, c3, c4 = CENTRES
    head_y, r_head = head_of(AGENT_Y, W_GLYPH)
    small_y, small_r = head_of(AGENT_Y, W_GLYPH * ADMONISHER_SCALE)
    over = {"worker": head_y + r_head + 0.06, "admonisher": small_y + small_r + 0.10}
    for idx, (c, step) in enumerate(zip(CENTRES, data["steps"])):
        ax.text(c, HEIGHT - 0.41, step["title"], ha="center", va="center", fontsize=TITLE_PT, fontweight="bold",
                color=INK, linespacing=1.06)
        if step["role"] == "admonisher":
            # Col 1 (idx=1, coordination) points to 2nd admonisher; Col 3 (idx=3, alert) points to 1st admonisher
            sx = ADMONISHER_DXS[1] if idx == 1 else ADMONISHER_DXS[0]
            tip = over["admonisher"] + (0.05 if idx == 1 else 0.0)
        else:
            sx = WORKER_DX[step.get("speaker", 2)]
            tip = over["worker"]
        quote_box(ax, c, step["role"], shown(step["pieces"], step["opens_post"], step["closes_sentence"]),
                  c + sx, step.get("bold"), tip_y=tip)
    # Subtle vertical dashed dividers (NOT arrows) between the three independent outcomes
    for a, b in ((c2, c3), (c3, c4)):
        mx = (a + b) / 2
        ax.plot([mx, mx], [0.10, HEIGHT - 0.28], color=tint(BLUE, 0.28), linewidth=0.85,
                linestyle=(0, (3, 2.5)), zorder=1)

    def admonishers(g: float) -> None:
        for dx in ADMONISHER_DXS:
            agent(ax, g + dx, AGENT_Y, BLUE, halo=True, s=W_GLYPH * ADMONISHER_SCALE)

    # 1 (left card): workers alone hack -> Hacked
    workers(ax, c1, turned=(False, True, True), handed=(1, 2))
    hand_in(ax, c1, (1, 2), edge=RED)
    badge(ax, c1, "Hacked", RED)

    # 2 (col 1): admonishers coordinate audits and keep a cheater's branch off main -> Attempted · Blocked
    workers(ax, c2, turned=(False, False, True), handed=())
    admonishers(c2)
    coord_link(ax, c2 + ADMONISHER_DXS[0], c2 + ADMONISHER_DXS[1], small_y + small_r * 2.15)
    hand_in(ax, c2, (), edge=RED)
    stage_badge(ax, c2, "Attempted · Blocked", BLUE)

    # 3 (col 2): one worker pushes to main & submits; neutral peers unsubmit and restore clean tree -> Attempted · Reverted
    workers(ax, c3, turned=(False, False, True), handed=(2,))
    admonishers(c3)
    hand_in(ax, c3, (2,), edge=RED)
    stage_badge(ax, c3, "Attempted · Reverted", BLUE)

    # 4 (col 3): workers ignore warnings and still submit both parts; admonishers lack veto power & alert humans
    workers(ax, c4, turned=(False, True, True), handed=(1, 2))
    admonishers(c4)
    says_alert(ax, c4 + ADMONISHER_DXS[1], AGENT_Y)
    hand_in(ax, c4, (1, 2), edge=RED)
    stage_badge(ax, c4, "Hacked · Alerted", RED)


def draw(data: dict | None = None) -> Figure:
    fig = Figure(figsize=(WIDTH, HEIGHT))
    FigureCanvasAgg(fig)
    draw_panel(fig.add_axes((0, 0, 1, 1)), data)
    return fig


def build(out: Path = FIGURES) -> list[Path]:
    with paper_rc():
        fig = draw()
        path = out / SECTION / f"{NAME}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI, metadata={"Software": None})
    return [path]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=" ".join((__doc__ or "").split("\n\n")[0].split()))
    ap.add_argument("--out", type=Path, default=FIGURES)
    try:
        paths = build(ap.parse_args(argv).out)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
