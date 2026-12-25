import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PHASE2 = "jack/outputs/phase2_branch/"
INK = "#3d4452"
plt.rcParams["font.family"] = "DejaVu Sans"
STYLE = {
    "B_T1": ("#334155", (12, 0), "left", "center"),
    "B_Pool4": ("#94a3b8", (12, 0), "left", "center"),
    "B_Pool4_Burst": ("#1f7a8c", (-12, -3), "right", "center"),
}

fig, ax = plt.subplots(figsize=(5.2, 3.8))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b8bec8")
    ax.spines[sp].set_linewidth(0.8)
ax.tick_params(colors=INK, labelsize=8.5, length=3, color="#b8bec8")
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, color=INK)
ax.set_axisbelow(True)
for arm, (color, off, ha, va) in STYLE.items():
    m = pd.DataFrame(
        [
            json.loads(line)
            for line in Path(f"{PHASE2}runs/{arm}/metrics.jsonl").read_text().splitlines()
        ]
    )
    x = m[m["ce_kl/kl_ci_masked"].notna()].iloc[-1]["ce_kl/kl_ci_masked"]
    y = json.loads(Path(f"{PHASE2}h3_h8_{arm}.summary.json").read_text())["sparse"][
        "median_median_harm"
    ]
    ax.scatter(x, y, s=120, color=color, edgecolor="white", linewidth=1.5, zorder=4)
    ax.annotate(
        arm, (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=INK, ha=ha, va=va
    )
ax.set_xlim(0.45, 0.66)
ax.set_ylim(18, 26.5)
ax.set_xlabel("Clean CI-KL (nats)", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("4-Sparse Median Harm (nats)", fontsize=9.5, color=INK, labelpad=8)
ax.set_title("Clean CI-KL vs. 4-Sparse Median Harm", fontsize=11, color=INK, loc="left", pad=10)
fig.tight_layout(pad=1.4)
fig.savefig("jack/plots/fig5b_pareto_tradeoff.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig("jack/plots/fig5b_pareto_tradeoff.svg", bbox_inches="tight", facecolor="white")
