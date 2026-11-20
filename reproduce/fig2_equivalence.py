"""reproduce/fig2_equivalence.py -- validation figure: F2 against the reference solver on tasks T1 to T4.

Input: reproduce/data/fig2_equivalence_curves.npz, keys <task>_z_um, <task>_floor_in_l2, <task>_floor_step_l2,
<task>_floor_plan_l2 and <task>_test_l2 for task T1 to T4. Each curve is the relative L2 difference ||X - R|| / ||R||
of the physical field against the reference solver R at each save point. The floors are runs of the reference
arithmetic: F_in with a start field changed in the last digit, F_step with every number moved by one unit in the last
place after each step, F_plan with the FFT plans of F2. The test curve X is F2. docs/VALIDATION.md describes the
measurement. The dashed line is the pass limit 10 max(F_in, F_step, F_plan).

Run: python reproduce/fig2_equivalence.py. Writes reproduce/figures/fig2_equivalence.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fig2_equivalence_curves.npz")
OUT = os.path.join(HERE, "figures", "fig2_equivalence.png")
LABELS = {"T1": "T1 null, nt 256", "T2": "T2 CW, nt 2048", "T3": "T3 pulse 35 kW, nt 10240",
          "T4": "T4 pulse 70 kW, nt 10240"}

d = np.load(DATA)
fig, axes = plt.subplots(1, 4, figsize=(4.6 * 4, 4.2), squeeze=False)
for ax, task in zip(axes[0], LABELS):
    z_mm = d[f"{task}_z_um"] / 1e3
    floors = [d[f"{task}_floor_in_l2"], d[f"{task}_floor_step_l2"], d[f"{task}_floor_plan_l2"]]
    ax.semilogy(z_mm, floors[0], marker="o", ms=2.5, lw=1.3, label=r"$F_{\mathrm{in}}$")
    ax.semilogy(z_mm, floors[1], marker="s", ms=2.5, lw=1.3, label=r"$F_{\mathrm{step}}$")
    ax.semilogy(z_mm, floors[2], marker="D", ms=2.5, lw=1.3, label=r"$F_{\mathrm{plan}}$")
    limit = 10.0 * np.max(floors, axis=0)
    ax.semilogy(z_mm, limit, ls="--", lw=1.0, color="0.4", label=r"E2 limit $10\,\max\,F$")
    test = d[f"{task}_test_l2"]
    ax.semilogy(z_mm, np.where(test > 0, test, np.nan), marker="^", ms=2.5, lw=1.3, color="k", label="test")
    vals = np.concatenate(floors + [limit, test[test > 0]])
    vals = vals[vals > 0]
    ax.set_ylim(10.0 ** np.floor(np.log10(vals.min())), 10.0 ** np.ceil(np.log10(vals.max())))
    ax.set_xlabel(r"$z$ (mm)")
    ax.set_ylabel(r"$\|X - R\|_2 \, / \, \|R\|_2$ (dimensionless)")
    ax.set_title(LABELS[task], fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="lower right", ncol=2)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print(OUT)
