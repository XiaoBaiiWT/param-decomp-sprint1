import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

D = json.loads(Path("jack/outputs/phase2_branch/g1_landscape_slice.json").read_text())
INK, SLATE, TEAL = "#3d4452", "#334155", "#1f7a8c"
plt.rcParams["font.family"] = "DejaVu Sans"
alphas = np.array(D["alphas"])
curve = {
    arm: np.array(D["arms"][arm]["curves"]["unseen"]["origin_to_sparse"])
    for arm in ("B_T1", "B_Pool4")
}
COLOR = {"B_T1": SLATE, "B_Pool4": TEAL}


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#b8bec8")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=8.5, length=3, color="#b8bec8")


fig, ax = plt.subplots(figsize=(6.2, 3.8))
style(ax)
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, color=INK)
ax.set_axisbelow(True)
ax.axvspan(0.8, 1.0, color="#94a3b8", alpha=0.12, linewidth=0)
ax.axhline(0, linestyle="--", linewidth=0.9, color="#94a3b8", alpha=0.4, zorder=1)
for arm, y in curve.items():
    ax.plot(
        alphas,
        y,
        color=COLOR[arm],
        linewidth=2.2,
        marker="o",
        markersize=5,
        markevery=5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label=arm,
        zorder=3,
    )
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-1.5, 34)
ax.set_xlabel("Interpolation α", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("Excess Harm (nats)", fontsize=9.5, color=INK, labelpad=8)
ax.set_title(
    "1D Landscape Slice from r = 0 to Worst Corner r*", fontsize=11, color=INK, loc="left", pad=10
)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=2,
    frameon=False,
    fontsize=8.5,
    labelcolor=INK,
    handlelength=1.8,
    columnspacing=2.0,
)
inset = ax.inset_axes([0.09, 0.52, 0.36, 0.38])
style(inset)
mask = alphas <= 0.7
for arm, y in curve.items():
    inset.plot(alphas[mask], y[mask], color=COLOR[arm], linewidth=1.6)
inset.axhline(0, linestyle="--", linewidth=0.7, color="#94a3b8", alpha=0.5)
inset.set_xlim(0, 0.7)
inset.set_ylim(-0.2, 0.05)
inset.set_xticks([0, 0.35, 0.7])
inset.set_yticks([-0.15, -0.05])
inset.tick_params(labelsize=7)
inset.set_facecolor("white")
inset.set_zorder(10)
fig.tight_layout(pad=1.4)
fig.savefig("jack/plots/fig4a_moat_slice.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("jack/plots/fig4a_moat_slice.svg", bbox_inches="tight", facecolor="white")

cross = D["cross"]
M = np.array(
    [
        [curve["B_T1"][-1], cross["B_Pool4_mask_on_B_T1"]["unseen"]],
        [cross["B_T1_mask_on_B_Pool4"]["unseen"], curve["B_Pool4"][-1]],
    ]
)
assert np.allclose(M, [[24.20, -0.06], [0.60, 31.31]], atol=0.006), M
fig, ax = plt.subplots(figsize=(4.4, 3.8))
cmap = plt.get_cmap("GnBu")
ax.imshow(M, cmap=cmap, vmin=0, vmax=35)
for i in range(2):
    for j in range(2):
        r, g, b = cmap(np.clip(M[i, j] / 35, 0, 1))[:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        ax.text(
            j,
            i,
            f"{M[i, j]:.2f}".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white" if lum < 0.55 else INK,
        )
ax.set_xticks([0.5], minor=True)
ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="minor", length=0)
ax.set_xticks([0, 1], ["B_T1", "B_Pool4"])
ax.set_yticks([0, 1], ["B_T1", "B_Pool4"])
ax.tick_params(which="major", length=0, labelsize=9, colors=INK)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Source of Worst Corner r*", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("Evaluated Checkpoint", fontsize=9.5, color=INK, labelpad=8)
ax.set_title("Worst-Corner Cross-Transfer (nats)", fontsize=11, color=INK, loc="left", pad=10)
fig.tight_layout(pad=1.4)
fig.savefig("jack/plots/fig4b_cross_transfer.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("jack/plots/fig4b_cross_transfer.svg", bbox_inches="tight", facecolor="white")
