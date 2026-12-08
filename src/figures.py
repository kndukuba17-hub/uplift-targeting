"""Charts: Qini curves with split variance, the calibration failure, and the mechanism."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"; IMG.mkdir(exist_ok=True)
PINK, BLUE, AMBER, DIM, INK, BG = "#FF2E88", "#5BC8F5", "#F5B942", "#8B8B96", "#F3F3F6", "#0B0B11"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM,
                     "ytick.color": DIM, "axes.edgecolor": "#2A2A33", "grid.color": "#1C1C24",
                     "font.size": 11})
LEG = dict(facecolor=BG, edgecolor="#2A2A33", labelcolor=INK)

r = json.loads((ROOT / "docs" / "results.json").read_text())
z = np.load(ROOT / "docs" / "_curves.npz")
xs = z["xs"]

# 1 ── Qini curves, every split drawn ----------------------------------------
# The point of drawing all 40 is that the spread between splits is wider than the
# gap between two of the three strategies. One split proves nothing here.
fig, ax = plt.subplots(figsize=(8.2, 5.2))
for name, col in [("random", DIM), ("t_learner", PINK), ("propensity", BLUE)]:
    C = z[name]
    for row in C:
        ax.plot(xs, row, color=col, lw=.6, alpha=.13)
    ax.plot(xs, C.mean(0), color=col, lw=2.6,
            label=f"{name.replace('_',' ')}  (Qini {r['strategies'][name]['qini_coefficient']})")
tot = z["random"].mean(0)[-1]
ax.plot([0, 1], [0, tot], color="#4A4A57", ls="--", lw=1.2, label="mail everyone (diagonal)")
ax.set_xlabel("share of the list mailed"); ax.set_ylabel("cumulative incremental visits")
ax.set_title("Targeting by plain propensity beats targeting by predicted uplift",
             color=INK, pad=14, fontsize=12.5)
ax.legend(loc="upper left", fontsize=9.5, **LEG); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(IMG / "qini_curves.png", dpi=150); plt.close(fig)

# 2 ── Qini coefficient with CIs ---------------------------------------------
fig, ax = plt.subplots(figsize=(7.8, 4.3))
names = ["propensity", "s_learner", "t_learner", "random"]
vals = [r["strategies"][n]["qini_coefficient"] for n in names]
cis = np.array([r["strategies"][n]["qini_ci95"] for n in names])
err = np.abs(cis.T - np.array(vals))
cols = [BLUE, PINK, PINK, DIM]
y = np.arange(len(names))[::-1]
ax.barh(y, vals, .55, color=cols, xerr=err, error_kw=dict(ecolor=INK, lw=1.3, capsize=5))
for yy, v, n, ci in zip(y, vals, names, cis):
    w = r["strategies"][n].get("qini_vs_random")
    if w:
        ax.text(ci[1] + 1.4, yy, f"beat random on {w['splits_won']}/{w['of_splits']} splits",
                va="center", color=DIM, fontsize=9)
ax.axvline(0, color="#4A4A57", lw=1.2)
ax.set_xlim(cis.min() - 3, cis.max() + 17)
ax.set_yticks(y); ax.set_yticklabels([n.replace("_", " ") for n in names])
ax.set_xlabel("Qini coefficient (incremental visits above random) — 95% CI over 40 splits")
ax.set_title("The 'correct' tool for the job finishes 5x behind the naive one",
             color=INK, pad=14, fontsize=12.5)
ax.grid(alpha=.25, axis="x"); fig.tight_layout()
fig.savefig(IMG / "qini_coefficient.png", dpi=150); plt.close(fig)

# 3 ── the calibration failure ------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 5.0))
d = r["deciles"]
dx = [x["decile"] for x in d]
pred = [x["predicted_uplift"] * 100 for x in d]
act = [x["actual_uplift"] * 100 for x in d]
se = [x["actual_se"] * 100 for x in d]
ax.plot(dx, pred, "o-", color=PINK, lw=2.4, ms=7, label="predicted uplift (T-learner)")
ax.errorbar(dx, act, yerr=np.array(se) * 1.96, fmt="s-", color=BLUE, lw=2.4, ms=6,
            capsize=4, label="actual uplift measured in the experiment (95% CI)")
ax.axhline(r["ate"]["absolute_uplift"] * 100, color=AMBER, ls="--", lw=1.5,
           label=f"overall ATE {r['ate']['absolute_uplift']*100:.1f}pp")
ax.annotate(f"model claims {pred[-1]:.1f}pp\ndelivers {act[-1]:.1f}pp",
            xy=(10, pred[-1]), xytext=(6.3, pred[-1] - 3.4), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color=DIM, lw=1.1))
ax.annotate(f"model says 'do not mail'\nthey still return {act[0]:.1f}pp",
            xy=(1, act[0]), xytext=(1.5, act[0] + 4.2), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="->", color=DIM, lw=1.1))
ax.set_xticks(dx); ax.set_xlabel("decile of predicted uplift (10 = model's best prospects)")
ax.set_ylabel("uplift, percentage points")
ax.set_title("A 23x predicted spread that delivers 1.1x — the ranking is mostly imaginary",
             color=INK, pad=14, fontsize=12.5)
ax.legend(loc="upper left", fontsize=9.5, **LEG); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(IMG / "calibration.png", dpi=150); plt.close(fig)

# 4 ── the mechanism: why propensity works -----------------------------------
m = r["mechanism"]["by_baseline_decile"]
base = [x["baseline_rate"] * 100 for x in m]
absu = [x["absolute_uplift"] * 100 for x in m]
relu = [x["relative_uplift_pct"] for x in m]
ase = [x["absolute_se"] * 100 * 1.96 for x in m]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
a1.errorbar(base, absu, yerr=ase, fmt="o", color=PINK, ms=8, capsize=4)
k, b = np.polyfit(base, absu, 1)
a1.plot(base, k * np.array(base) + b, color=DIM, ls="--", lw=1.4)
a1.set_xlabel("untreated visit rate, % (fit on the control arm)")
a1.set_ylabel("absolute uplift, pp")
a1.set_title(f"Absolute uplift tracks baseline (r = {r['mechanism']['corr_baseline_vs_absolute_uplift']})",
             color=INK, fontsize=11.5, pad=10)
a1.grid(alpha=.25)
a2.plot(range(1, 11), relu, "o-", color=BLUE, lw=2.4, ms=7)
a2.set_xticks(range(1, 11))
a2.set_xlabel("decile of untreated visit rate")
a2.set_ylabel("relative uplift, %")
a2.set_title(f"Relative uplift inverts it (r = {r['mechanism']['corr_baseline_vs_relative_uplift']})",
             color=INK, fontsize=11.5, pad=10)
a2.grid(alpha=.25)
fig.suptitle("The email multiplies rather than adds — which is why a propensity score ranks uplift well",
             color=INK, fontsize=12.5, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(IMG / "mechanism.png", dpi=150); plt.close(fig)

# 5 ── the budget question ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.8, 4.4))
depths = [10, 20, 40, 60]
w = .26
for i, (n, col) in enumerate([("propensity", BLUE), ("t_learner", PINK), ("random", DIM)]):
    v = [r["strategies"][n][f"incremental_visits_at_{d}pct"]["mean"] for d in depths]
    lo = [r["strategies"][n][f"incremental_visits_at_{d}pct"]["ci95"][0] for d in depths]
    hi = [r["strategies"][n][f"incremental_visits_at_{d}pct"]["ci95"][1] for d in depths]
    x = np.arange(len(depths)) + (i - 1) * w
    ax.bar(x, v, w, color=col, label=n.replace("_", " "),
           yerr=[np.array(v) - lo, np.array(hi) - np.array(v)],
           error_kw=dict(ecolor=INK, lw=1, capsize=3))
    if n == "propensity":
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 9, f"{vv:.0f}", ha="center", color=INK, fontsize=9)
ax.set_xticks(np.arange(len(depths))); ax.set_xticklabels([f"top {d}%" for d in depths])
ax.set_xlabel("mailing budget"); ax.set_ylabel("incremental visits (14,915-customer test set)")
ax.set_ylim(0, 420)
ax.set_title("At a 10% budget, propensity targeting buys 50% more\nincremental visits than mailing at random",
             color=INK, pad=12, fontsize=12)
ax.legend(fontsize=9.5, **LEG); ax.grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig(IMG / "budget.png", dpi=150); plt.close(fig)

print("wrote", *(p.name for p in sorted(IMG.glob("*.png"))))
