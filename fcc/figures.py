"""Matplotlib figures (300 dpi)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import LABELS

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
DPI = 300
BLUE, ORANGE, GREY, GREEN, RED = "#2a6fb0", "#e07b39", "#9a9a9a", "#3a9a5b", "#c0392b"


def architecture(path):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=color, ec="black",
                                    lw=1.2, alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
        return (x, y, w, h)

    def arrow(a, b, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, lw=1.3, ls=ls,
                                     color="black", shrinkA=2, shrinkB=2))

    lb, lo, lg, lp = "#d6e6f5", "#fbe1cf", "#e6e6e6", "#dbefe0"
    box(0.1, 3.6, 1.9, 1.0, "Statement\n+ subject + venue", lg)
    box(0.1, 0.6, 1.9, 1.0, "Speaker metadata\n+ corrected history", lg)
    box(2.5, 3.6, 1.8, 1.0, "Claim\nAnalyzer", lb)
    box(4.8, 4.2, 1.8, 0.85, "Prosecutor\n(+ honest p_true)", lo)
    box(4.8, 2.9, 1.8, 0.85, "Defender\n(+ honest p_true)", lo)
    box(4.8, 0.6, 1.8, 1.0, "Context\nAnalyst (prior)", lp)
    box(7.0, 2.9, 1.7, 2.15, "Rebuttal round\n(1 reply each)\n\nskipped if both\nagree & 'high'", "#f3e9f7")
    box(9.1, 3.6, 1.8, 1.0, "Judge (post)\n→ F_full", "#f7f2c4")
    box(9.1, 1.9, 1.8, 1.0, "Judge (pre)\n→ A2 ablation", "#f7f2c4")
    arrow((2.0, 4.1), (2.5, 4.1))
    arrow((4.3, 4.1), (4.8, 4.6))
    arrow((4.3, 4.1), (4.8, 3.3))
    arrow((2.0, 1.1), (4.8, 1.1))
    arrow((6.6, 4.6), (7.0, 4.4))
    arrow((6.6, 3.3), (7.0, 3.4))
    arrow((6.6, 1.1), (7.6, 2.9))
    arrow((8.7, 4.0), (9.1, 4.1))
    arrow((6.6, 3.3), (9.1, 2.4), ls="--")
    arrow((6.6, 1.1), (9.1, 2.1), ls="--")
    ax.text(8.0, 2.05, "P, D, context\n(no rebuttal)", ha="center", fontsize=8.5, style="italic")
    ax.text(5.5, 0.15, "A1 ablation: Context Analyst removed (no metadata anywhere)", ha="center",
            fontsize=9.5, style="italic")
    ax.set_title("Fact-Check Courtroom pipeline")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main_results(path, names, f6, f6ci, f2, f2ci):
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    err = lambda v, c: np.array([[v_ - lo for v_, (lo, _) in zip(v, c)], [hi - v_ for v_, (_, hi) in zip(v, c)]])
    ax.bar(x - w / 2, f6, w, yerr=err(f6, f6ci), capsize=3, color=BLUE, label="6-way macro-F1")
    ax.bar(x + w / 2, f2, w, yerr=err(f2, f2ci), capsize=3, color=ORANGE, label="Binary macro-F1")
    ax.axhline(1 / 6, color=BLUE, ls=":", lw=1, label="6-way chance (≈0.167)")
    ax.axhline(0.5, color=ORANGE, ls=":", lw=1, label="Binary chance (0.5)")
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Macro-F1 (95% bootstrap CI)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def cost_vs_perf(path, names, cost, f6):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(cost, f6, s=60, color=BLUE, zorder=3)
    for n, c, f in zip(names, cost, f6):
        ax.annotate(n, (c, f), textcoords="offset points", xytext=(6, 4), fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlabel("$ per statement (log scale)")
    ax.set_ylabel("6-way macro-F1")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def confusion(path, cm, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks(range(6), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(6), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalized")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def rebuttal_flips(path, counts6, counts2):
    """counts: dict with keys unchanged, wrong->right, right->wrong, wrong->wrong."""
    keys = ["wrong->right", "right->wrong", "wrong->wrong", "unchanged"]
    colors = [GREEN, RED, ORANGE, GREY]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for xi, c in enumerate([counts6, counts2]):
        bottom = 0
        for k, col in zip(keys, colors):
            v = c.get(k, 0)
            ax.bar(xi, v, 0.55, bottom=bottom, color=col, label=k if xi == 0 else None)
            if v:
                ax.text(xi, bottom + v / 2, str(v), ha="center", va="center", fontsize=10)
            bottom += v
    ax.set_xticks([0, 1], ["6-way label", "Binary label"])
    ax.set_ylabel("Statements")
    ax.set_title("Judge decision before → after rebuttal")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
