import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ACCENT, GRAY, INK = "#1f7a8c", "#64748b", "#3d4452"
BRANCH_START = 60_000
plt.rcParams["font.family"] = "DejaVu Sans"

m = pd.DataFrame(
    [
        json.loads(line)
        for line in Path("jack/outputs/phase2_branch/runs/B_Pool4_Burst/metrics.jsonl")
        .read_text()
        .splitlines()
    ]
)
g = m[m["train/pool4/n_bursts"] >= 1].groupby("train/pool4/n_bursts")
peak = g["train/pool4/last_burst_kl_after"].first().to_numpy()
before = g["train/pool4/last_burst_kl_before"].first().to_numpy()
assert len(peak) == 39
step = BRANCH_START + 1000 * np.arange(1, 40)
ols = stats.linregress(step, peak)

fig, ax = plt.subplots(figsize=(6.8, 3.8))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b8bec8")
    ax.spines[sp].set_linewidth(0.8)
ax.tick_params(colors=INK, labelsize=8.5, length=3, color="#b8bec8")
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, color=INK)
ax.set_axisbelow(True)
ax.scatter(
    step, before, s=30, color="#d97706", alpha=0.35, linewidths=0, zorder=3, label="Before burst"
)
ax.scatter(step, peak, s=30, color=ACCENT, alpha=0.35, linewidths=0, zorder=3, label="After burst")
ax.plot(
    step,
    ols.intercept + ols.slope * step,
    color=ACCENT,
    linestyle="-",
    linewidth=2.2,
    alpha=1.0,
    zorder=4,
    label="Linear trend",
)
ax.set_ylim(-2.0, 46)
ax.set_xlim(BRANCH_START - 600, BRANCH_START + 40_600)
ax.set_xticks(range(60_000, 100_001, 10_000))
ax.set_xticklabels([f"{x // 1000}k" for x in range(60_000, 100_001, 10_000)])
ax.set_xlabel("Training Step", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("Raw Adversary KL (nats)", fontsize=9.5, color=INK, labelpad=8)
ax.set_title("Pre- vs. Post-Burst Adversary KL", fontsize=11, color=INK, loc="left", pad=10)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=3,
    frameon=False,
    fontsize=8.5,
    labelcolor=INK,
    handlelength=1.8,
    columnspacing=2.0,
)
fig.tight_layout(pad=1.4)
fig.savefig(
    "jack/plots/fig5a_burst_trajectory.png", dpi=300, bbox_inches="tight", facecolor="white"
)
fig.savefig("jack/plots/fig5a_burst_trajectory.svg", bbox_inches="tight", facecolor="white")
