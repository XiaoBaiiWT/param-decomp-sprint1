import json
from pathlib import Path

import matplotlib.pyplot as plt

ROWS = [
    json.loads(line)
    for line in Path("jack/outputs/h200_run/f5_s-eab2ace8.jsonl").read_text().splitlines()
]
S = json.loads(Path("jack/outputs/h200_run/f5_s-eab2ace8.summary.json").read_text())
ACCENT, GRAY, INK = "#1f7a8c", "#7a869a", "#3d4452"
plt.rcParams["font.family"] = "DejaVu Sans"
ARMS = [
    ("batch_wide_zero_start", "Zero start (r = 0)", "batch", ACCENT),
    ("per_document", "Per-document", "doc", "#d97706"),
    ("batch_wide_f3_seed0_start", "Uniform start (F3 seed 0)", "batch", "#8a5fa8"),
    ("batch_wide_f3_seed2_start", "Uniform start (F3 seed 2)", "batch", "#3b8f5b"),
    ("combined", "Combined", None, "#c2415d"),
]
YMAX = max(r["harm"] for r in ROWS) * 1.05

fig, ax = plt.subplots(figsize=(6.4, 3.9))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b8bec8")
    ax.spines[sp].set_linewidth(0.8)
ax.tick_params(colors=INK, labelsize=8.5, length=3, color="#b8bec8")
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, color=INK)
ax.set_axisbelow(True)
for arm, name, level, color in ARMS:
    v = [r for r in ROWS if r["arm"] == arm]
    rho = (
        f"{S[arm]['rho'][level]['median']:.2f}"
        if level
        else f"doc {S[arm]['rho']['doc']['median']:.2f} | batch {S[arm]['rho']['batch']['median']:.2f}"
    )
    zero = arm == "batch_wide_zero_start"
    ax.plot(
        [r["step"] for r in v],
        [r["harm"] for r in v],
        color=color,
        linewidth=2.2 if zero else 1.4,
        zorder=4 if zero else 3,
        label=f"{name} (ρ = {rho})",
    )
pk = max((r for r in ROWS if r["arm"] == "batch_wide_zero_start"), key=lambda r: r["harm"])
ax.scatter(pk["step"], pk["harm"], s=22, color=ACCENT, zorder=5)
ax.annotate(
    f"peak {pk['harm']:.1f} nats, step {pk['step']:,}",
    (pk["step"], pk["harm"]),
    xytext=(-7, -1),
    textcoords="offset points",
    fontsize=7.5,
    color=ACCENT,
    ha="right",
    va="center",
)
ax.axvline(
    230, color="#b8bec8", linestyle=":", linewidth=0.9, label="step 230: ρ measured from here"
)
ax.set_xlim(0, 2000)
ax.set_ylim(-0.8, YMAX)
ax.set_xlabel("Training Adam Step (0–2,000)", fontsize=9.5, color=INK, labelpad=8)
ax.set_ylabel("Excess Harm (nats)", fontsize=9.5, color=INK, labelpad=8)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.2),
    ncol=2,
    frameon=False,
    columnspacing=1.6,
    fontsize=7.8,
    labelcolor=INK,
    handlelength=1.6,
)
fig.suptitle(
    "Excess Harm over Training Adam Steps (F5, frozen Goodfire 400k)",
    fontsize=11,
    color=INK,
    x=0.06,
    ha="left",
    y=1.0,
)
fig.tight_layout(pad=1.4)
fig.savefig("jack/plots/fig3_f5_progression.png", dpi=300, bbox_inches="tight", facecolor="white")
