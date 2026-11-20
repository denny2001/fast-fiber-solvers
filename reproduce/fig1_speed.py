"""reproduce/fig1_speed.py -- Figure 1 of README.md: GPU time per meter of fiber on one H200.

The numbers are H200 measurements (docs/VALIDATION.md, sections "Speed"):
2+1D: time_step_2d.py on task T1 at B = 50 (reference 1.0078 ms, solver 0.6766 ms per 5 um step).
3+1D: time_step_3d.py on task T3 at nt 10240 (reference 150.2 ms, F1 90.5 ms, F2 69.8 ms per 5 um step, solver
105.2 ms per 25 um step). Step times exclude save costs. Time per meter = time per step x steps per meter.

Run: python reproduce/fig1_speed.py. Writes reproduce/figures/fig1_speed.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig1_speed.png")

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [2, 4]})

# (a) 2+1D, seconds per meter of fiber for 50 trajectories at once
lab2 = ["reference\n" r"5 $\mu$m step", "fast\nnew kernels,\nsame output"]
ms2 = [1.0078, 0.6766]
dz2 = [5, 5]
s2 = [m * 1e-3 * (1e6 / d) for m, d in zip(ms2, dz2)]
b = ax[0].bar(lab2, s2, color=["#888888", "#1f77b4"], width=0.6)
for r, v in zip(b, s2):
    ax[0].text(r.get_x() + r.get_width() / 2, v + 3, f"{v:.0f} s", ha="center", va="bottom")
ax[0].text(1, s2[1] / 2, rf"{s2[0] / s2[1]:.1f}$\times$", ha="center", color="white", fontweight="bold")
ax[0].set_ylabel("H200 time per meter of fiber (s)")
ax[0].set_title("(a) 2+1D beam, $512^2$ grid,\n50 trajectories at once", pad=10)
ax[0].set_ylim(0, 245)

# (b) 3+1D, GPU hours per meter of fiber at nt = 10240
lab3 = [
    "reference\n" r"5 $\mu$m step",
    "F1\nnew kernels,\nsame output",
    "F2\nF1 + fast FFT\nlayout, equal\nup to round-off",
    "F2 + B1-FG\nnew step method,\n" r"25 $\mu$m step",
]
ms = [150.2, 90.5, 69.8, 105.2]
dz = [5, 5, 5, 25]
h = [m * (1e6 / d) / 3.6e6 for m, d in zip(ms, dz)]
b = ax[1].bar(lab3, h, color=["#888888", "#1f77b4", "#2ca02c", "#d62728"])
for r, v in zip(b, h):
    ax[1].text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.1f} h", ha="center", va="bottom")
for i in range(1, 4):
    ax[1].text(i, h[i] / 2, rf"{h[0] / h[i]:.1f}$\times$", ha="center", color="white", fontweight="bold")
ax[1].set_ylabel("H200 time per meter of fiber (h)")
ax[1].set_title(r"(b) 3+1D pulse, $256^2 \times 10240$ grid, 35 kW", pad=10)
ax[1].set_ylim(0, 9.8)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print([round(x, 1) for x in s2], [round(x, 2) for x in h], [round(h[0] / x, 2) for x in h])
