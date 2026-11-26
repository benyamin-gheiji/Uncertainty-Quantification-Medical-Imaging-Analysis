"""Manuscript figure for the LLM evaluation."""
from __future__ import annotations

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILY_COLORS = {
    "Qwen2.5": "#4C72B0", "Falcon3": "#DD8452", "Phi": "#55A868",
    "Mistral": "#A45EA8", "Granite 3.1": "#C9A13B", "Gemma 3": "#8C8C8C",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})

PANELS = [("accuracy", "Accuracy", "higher is better", ("chance = 0.25", 0.25)),
          ("auroc", "AUROC", "higher is better", ("uninformative = 0.50", 0.50)),
          ("brier", "Brier score", "lower is better", ("uniform guess = 0.75", 0.75))]


def slopes(pm: pd.DataFrame, pool: pd.DataFrame, path):
    """Paired values of each model without and with tutorial context (thin
    lines, colored by family), the mean across models (heavy line), and, at the
    right of each panel, the Hodges-Lehmann median difference with its exact
    Wilcoxon-based 95% CI."""
    pool = pool.set_index("metric")
    fig = plt.figure(figsize=(12.5, 4.8))
    outer = fig.add_gridspec(1, 3, wspace=0.42)
    for k, (m, title, note, (ref_label, ref)) in enumerate(PANELS):
        inner = outer[k].subgridspec(1, 2, width_ratios=[5, 1], wspace=0.1)
        ax = fig.add_subplot(inner[0])
        axd = fig.add_subplot(inner[1])
        for _, r in pm.iterrows():
            ax.plot([0, 1], [r[f"{m}_ctx0"], r[f"{m}_ctx1"]], "-o", color=FAMILY_COLORS[r.family],
                    alpha=0.55, lw=1.2, ms=3.5)
        a, b = pm[f"{m}_ctx0"].mean(), pm[f"{m}_ctx1"].mean()
        ax.plot([0, 1], [a, b], "-o", color="#1a1a1a", lw=3, ms=7, zorder=5)
        ax.text(-0.06, a, f"mean {a:.3f}", ha="right", va="center", fontsize=8.5, fontweight="bold")
        ax.text(1.06, b, f"mean {b:.3f}", ha="left", va="center", fontsize=8.5, fontweight="bold")
        ax.axhline(ref, color="#B03A2E", ls=":", lw=1)
        ax.text(-0.75, ref, ref_label, color="#B03A2E", fontsize=7.5, ha="left", va="bottom")
        ax.set_xlim(-0.8, 1.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["No context", "Tutorial"])
        ax.grid(axis="y", color="#dddddd", lw=0.8)
        ax.set_title(title + "\n", fontweight="bold", fontsize=10)
        ax.text(0.5, 1.02, f"({note})", transform=ax.transAxes, ha="center", fontsize=8)
        ax.text(-0.12, 1.08, "abc"[k], transform=ax.transAxes, fontsize=13, fontweight="bold")
        # median difference with 95% CI
        p = pool.loc[m]
        axd.axhline(0, color="grey", lw=0.8, ls="--")
        axd.errorbar([0], [p.hl_diff], yerr=[[p.hl_diff - p.hl_lo], [p.hl_hi - p.hl_diff]],
                     fmt="D", color="black", ms=6, capsize=4, lw=1.6)
        lim = max(abs(p.hl_lo), abs(p.hl_hi)) * 1.6
        axd.set_ylim(-lim, lim)
        axd.set_xlim(-1, 1)
        axd.set_xticks([0]); axd.set_xticklabels(["Δ"])
        axd.yaxis.tick_right()
        axd.spines["left"].set_visible(False); axd.spines["right"].set_visible(True)
        axd.tick_params(axis="y", labelsize=7.5)
        axd.set_title("median Δ\n(95% CI)", fontsize=7.5)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=f) for f, c in FAMILY_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.16, left=0.08, right=0.97, top=0.86)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
