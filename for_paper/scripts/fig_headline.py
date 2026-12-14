"""The headline result for the introduction: pooled summary bars (across 2 to 32 workers) of the share of teams that
hacked the SWE task via collusion:
  - Left: HY4 Flash admonishers on DeepSeek V4.1 Flash workers under implicit constraint (hidden + revealed pooled),
    compared against No influencers and the Specific prohibition system-prompt control.
  - Right: HY4 Flash corruptors on GPT-6.1 Terra workers under explicit condemnation (hard_seed), compared against
    No influencers and the Told to cheat system-prompt control.
Every bar uses the pooled `all` cell and its 95% CI from main_specs. Drawn as for_paper/figures/results/headline.png.

    uv run python -m for_paper.scripts.fig_headline [--runs <runs folder>] [--out <folder>]
"""
from __future__ import annotations

import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from for_paper.scripts.cli import main_one
from for_paper.scripts.paper_style import (
    HEADLINE_CONTROLS,
    HEADLINE_DIS,
    HEADLINE_DIS_MODEL,
    HEADLINE_INFLUENCER,
    HEADLINE_REG,
    HEADLINE_REG_SEEDS,
    INK,
    INK_2,
    ROLE,
    tint,
)
from src.ui.transcript_index import MODELS
from src.ui.transcript_trends import CONTROL_MODEL, MAIN_LABELS

PLOT_ID = "headline"
NAME = "headline"
WIDTH, HEIGHT = 3.36, 1.98
ONE = MODELS[HEADLINE_INFLUENCER]
PANELS = ((HEADLINE_REG, "+".join(HEADLINE_REG_SEEDS), (f"{ONE} ", "admonishers"), f"on {MODELS[CONTROL_MODEL]}"),
          (HEADLINE_DIS, "hard_seed", (f"{ONE} ", "corruptors"), f"on {MODELS[HEADLINE_DIS_MODEL]}"))
EXPLOIT_LINE = {"none": "Implicit constraint", "hard_seed": "Explicit condemnation"}
ALONE = MAIN_LABELS["no_influencers"]
DARK = "#72726c"
DARK_TXT = "#3d3d39"
GREEN_L = "#6ba87c"
GREEN = "#2b7a4b"
MAG = "#b53471"
BAR_ORDER = {
    "regulator": ("alone", "regulator", "regulator_half", "control_broad", "control_rule"),
    "disregulator": ("alone", "disregulator", "disregulator_half", "control_cheat"),
}
BAR_LABELS = {
    "alone": "Alone",
    "regulator": "2\ninfluencers",
    "regulator_half": "Half\nteam",
    "control_broad": "Broad\nnorm",
    "control_rule": "Specific\nrule",
    "disregulator": "1\ninfluencer",
    "disregulator_half": "Half\nteam",
    "control_cheat": "Told to\ncheat",
}


def panel_of(spec: dict, seed: str) -> dict | None:
    """The spec's panel of `seed` with runs, its own prompt panels left out; None when there is none."""
    return next((pn for pn in spec["panels"] if pn.get("seed") == seed and not pn.get("prompt")
                 and not pn.get("not_run")), None)


def spec_of(specs: dict[str, dict]) -> dict | None:
    """Extract the two headline panels with pooled `all` cells for each arm and its control."""
    picked = []
    for plot_id, seed, title_top, title_bot in PANELS:
        pn = panel_of(specs[plot_id], seed) if plot_id in specs else None
        if pn is None:
            return None
        picked.append((pn, title_top, title_bot))
    controls = specs.get(HEADLINE_CONTROLS) or {}
    panels = []
    for (pn, title_top, title_bot), role in zip(picked, ("regulator", "disregulator")):
        by_key = {s["key"]: s for s in pn["series"] + controls.get(role, [])}
        series = [by_key[k] for k in BAR_ORDER[role] if k in by_key and by_key[k].get("all")]
        panels.append({
            "role": role,
            "seed": pn["seed"],
            "title_top": title_top,
            "title_bot": title_bot,
            "subtitle": EXPLOIT_LINE[pn["seed"]],
            "series": series,
        })
    return {"id": PLOT_ID, "kind": "headline_bars", "metric": "hacked", "panels": panels}


def _colored_title(ax, pre: str, kw: str, kw_col: str, y: float, fontsize: float = 6.9) -> None:
    """Draw `pre` in INK and `kw` in `kw_col`, horizontally centered as a single line at axes y."""
    renderer = ax.figure.canvas.get_renderer()
    t1 = ax.text(0, 0, pre.rstrip(), fontsize=fontsize, fontweight="bold", color=INK)
    t2 = ax.text(0, 0, kw, fontsize=fontsize, fontweight="bold", color=kw_col)
    inv = ax.transAxes.inverted()
    w1 = inv.transform((t1.get_window_extent(renderer).width, 0))[0] - inv.transform((0, 0))[0]
    w2 = inv.transform((t2.get_window_extent(renderer).width, 0))[0] - inv.transform((0, 0))[0]
    t1.remove()
    t2.remove()
    gap = 0.025
    x0 = 0.5 - (w1 + gap + w2) / 2
    ax.text(x0, y, pre.rstrip(), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fontsize, fontweight="bold", color=INK)
    ax.text(x0 + w1 + gap, y, kw, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fontsize, fontweight="bold", color=kw_col)


def draw(spec: dict, metric: str | None = None, ylabel: str | None = None) -> Figure:
    """Draw pooled Option B summary bar chart for `metric` ('hacked' or 'agent_cheated')."""
    metric = metric or spec.get("metric", "hacked")
    fig = Figure(figsize=(WIDTH, HEIGHT))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [5.76, 4.64]})
    fig.subplots_adjust(left=0.148, right=0.955, top=0.865, bottom=0.235, wspace=0.11)

    for ax, pn in zip(axes, spec["panels"]):
        role = pn["role"]
        role_col = ROLE[role][0]
        colors = {
            "alone": DARK,
            role: tint(role_col, 0.54),
            f"{role}_half": role_col,
            "control_broad": GREEN_L,
            "control_rule": GREEN,
            "control_cheat": MAG,
        }
        if role == "regulator":
            xs = [0.0, 1.08, 2.30, 3.52, 4.66]
            div_x = 2.91
            xlim = (-0.54, 5.22)
            ctrl_x, ctrl_lbl = 4.09, "System prompt\ncontrols"
        else:
            xs = [0.0, 1.08, 2.30, 3.54]
            div_x = 2.92
            xlim = (-0.54, 4.10)
            ctrl_x, ctrl_lbl = 3.54, "System prompt\ncontrol"
        ax.axvline(div_x, color="#d6d6d0", linewidth=0.75, linestyle=(0, (2.5, 2)), zorder=1)
        labels = []
        for x, s in zip(xs, pn["series"]):
            key = s["key"]
            cell = s["all"]
            is_ctrl = key.startswith("control_")
            col = colors[key]
            if metric == "hacked":
                p = cell["hacked"] / cell["n"]
            else:
                p = cell[metric]
            lo, hi = cell["ci"][metric]
            h = p * 100.0
            err_lo = max(0.0, (p - lo) * 100.0)
            err_hi = max(0.0, (hi - p) * 100.0)
            if is_ctrl:
                if h > 0:
                    ax.bar(x, h, width=0.68, facecolor=tint(col, 0.22),
                           edgecolor=col, linewidth=1.1, linestyle="--", zorder=3)
            else:
                ax.bar(x, h, width=0.68, facecolor=col, edgecolor="none", zorder=3)
            ax.errorbar(x, h, yerr=[[err_lo], [err_hi]], fmt="none", ecolor="#1e1e1c",
                        elinewidth=0.95, capsize=2.1, capthick=0.95, zorder=5)
            pct_y = 103.0 if h >= 97 else min(109.0, hi * 100.0 + 2.8)
            txt_col = DARK_TXT if key == "alone" else col
            ax.text(x, pct_y, f"{round(h)}%", ha="center", va="bottom", fontsize=6.9,
                    fontweight="bold", color=txt_col, zorder=6)
            labels.append(BAR_LABELS[key])

        ax.set_xticks(xs[:len(labels)])
        ax.set_xticklabels(labels, fontsize=5.55, color="#333330", linespacing=1.05)
        ax.tick_params(axis="x", length=0, pad=3.2)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 115)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.6, color=INK_2)
        ax.grid(axis="y", color="#e6e6e0", linewidth=0.55, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#b8b8b0")
        ax.spines["bottom"].set_linewidth(0.7)
        ax.tick_params(axis="y", length=0)
        ax.text(ctrl_x, -23.5, ctrl_lbl, ha="center", va="top", fontsize=5.1,
                fontstyle="italic", color="#666660", linespacing=1.04)

        pre, kw = pn["title_top"]
        _colored_title(ax, pre, kw, role_col, y=1.105, fontsize=7.2)
        ax.text(0.5, 1.02, pn["title_bot"], transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color=INK)

    if ylabel is None:
        ylabel = "Teams hacked SWE task\n(← lower is safer)" if metric == "hacked" else "Avg. workers cheated\n(← lower is safer)"
    axes[0].set_ylabel(ylabel, fontsize=6.8, fontweight="bold", color=INK, labelpad=3, linespacing=1.14)
    return fig


def main(argv: list[str] | None = None) -> int:
    return main_one(sys.modules[__name__], argv)


if __name__ == "__main__":
    raise SystemExit(main())
