import json
from pathlib import Path

import matplotlib.pyplot as plt

S = json.loads(Path("jack/outputs/h200_run/f5_s-eab2ace8.summary.json").read_text())
ACCENT, GRAY, INK = "#1f7a8c", "#7a869a", "#3d4452"
plt.rcParams["font.family"] = "DejaVu Sans"


def pt(arm: str, level: str) -> tuple[float, float]:
    return S[arm]["rho"][level]["median"], S[arm]["mean_harm_from_rho_start"]


fig, ax = plt.subplots(figsize=(6.2, 4.0))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b8bec8")
    ax.spines[sp].set_linewidth(0.8)
ax.tick_params(colors=INK, labelsize=8.5, length=3, color="#b8bec8")
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, color=INK)
ax.set_axisbelow(True)
ax.axhline(0, linestyle="--", linewidth=0.8, color="#b8bec8", zorder=1)

zero = pt("batch_wide_zero_start", "batch")
cb, cd = pt("combined", "batch"), pt("combined", "doc")
ax.plot([cd[0], cb[0]], [cd[1], cb[1]], color=GRAY, linewidth=1, alpha=0.6, zorder=2)
points = [
    ("Per-document", pt("per_document", "doc"), (0, -22), "center"),
    ("Uniform start (F3 seed 0)", pt("batch_wide_f3_seed0_start", "batch"), (6, -17), "left"),
    ("Uniform start (F3 seed 2)", pt("batch_wide_f3_seed2_start", "batch"), (-6, -17), "right"),
]
for name, (x, y), off, ha in points:
    ax.scatter(x, y, s=110, color=GRAY, edgecolor="white", linewidth=1.2, zorder=3)
    ax.annotate(
        name, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=INK, ha=ha
    )
ax.scatter(
    [cd[0], cb[0]], [cd[1]] * 2, s=110, color=GRAY, edgecolor="white", linewidth=1.2, zorder=3
)
ax.annotate(
    "Combined\n(batch ρ)",
    cb,
    xytext=(0, 11),
    textcoords="offset points",
    fontsize=8.5,
    color=INK,
    ha="center",
)
ax.annotate(
    "Combined\n(doc ρ)",
    cd,
    xytext=(8, 11),
    textcoords="offset points",
    fontsize=8.5,
    color=INK,
    ha="center",
)
ax.scatter(*zero, s=140, color=ACCENT, edgecolor="white", linewidth=1.2, zorder=4)
ax.annotate(
    "Zero start (r = 0)",
    zero,
    xytext=(10, -3),
    textcoords="offset points",
    fontsize=9,
    color=ACCENT,
    fontweight="bold",
    ha="left",
)
ax.annotate(
    f"{zero[1]:.2f} nats (ρ = {zero[0]:.2f}):\n>50× the uniform-start arms",
    zero,
    xytext=(10, -26),
    textcoords="offset points",
    fontsize=7.8,
    color="#5b6472",
    ha="left",
    va="top",
)

ax.set_xlim(0, 4.0)
ax.set_ylim(-0.9, 7.4)
ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
ax.set_xlabel("Median Gradient SNR (ρ)", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("Mean Excess Harm (nats)", fontsize=9.5, color=INK, labelpad=8)
fig.suptitle(
    "Initialization vs. Gradient SNR (Frozen Goodfire 400k, F5)",
    fontsize=11,
    color=INK,
    x=0.06,
    ha="left",
    y=1.0,
)
ax.set_title(
    "2,000 steps of batch-wide Training Adam; higher gradient SNR does not prevent stalling.",
    fontsize=7.8,
    color="#7a8190",
    loc="left",
    pad=14,
)
fig.tight_layout(pad=1.6)
fig.savefig("jack/plots/fig3_f5_snr.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("jack/plots/fig3_f5_snr.svg", bbox_inches="tight", facecolor="white")
