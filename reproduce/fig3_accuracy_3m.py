"""reproduce/fig3_accuracy_3m.py -- validation figure: step methods on the 35 kW pulse (task T3) over 3 m.

Input: reproduce/data/fig3_accuracy_3m.npz from a 3 m lock-step run of four step methods (the method of
accuracy_3d.py): runs (B1-FG@5 = psi_ref, B1-FG@25, B1-FG@50, B1-H@25), z_m (save points every 0.1 m), I and rel_l2
(against psi_ref, [run, z]), rel_H and rel_N (relative differences of the Hamiltonian H and the energy N), cons_N and
cons_absorbed (N and the energy removed by the spatial absorber, W ps), prod_I_modal (the production Strang step at
5 um in the guided-mode basis) and prod_I_full (its full field at 2 m and 3 m). n_save_done is the last save index.

Run: python reproduce/fig3_accuracy_3m.py. Writes reproduce/figures/fig3_accuracy_3m.png and prints the table of I.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fig3_accuracy_3m.npz")
OUT = os.path.join(HERE, "figures", "fig3_accuracy_3m.png")
I_PASS = 1e-3

D = dict(np.load(DATA, allow_pickle=True))
kd = int(D["n_save_done"])
z = D["z_m"][:kd + 1]
runs = [str(r) for r in D["runs"]]
col = {"B1-FG@25": "#d62728", "B1-FG@50": "#ff7f0e", "B1-H@25": "#2ca02c"}
N = D["cons_N"][0, :kd + 1]


def lab(r):
    return r.replace("@", ", dz ") + r" $\mu$m"


fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
for a in range(1, len(runs)):
    ax[0].semilogy(z[1:], D["I"][a, 1:kd + 1], "o-", ms=4, color=col[runs[a]], label=lab(runs[a]))
    ax[1].semilogy(z[1:], D["rel_H"][a, 1:kd + 1], "o-", ms=4, color=col[runs[a]], label=lab(runs[a]) + ", rel H")
    ax[1].semilogy(z[1:], np.maximum(D["rel_N"][a, 1:kd + 1], 1e-16), "s--", ms=3, color=col[runs[a]],
                   label=lab(runs[a]) + ", rel N")
for a in range(len(runs)):
    ax[2].semilogy(z[1:], D["cons_absorbed"][a, 1:kd + 1] / N[1:], "o-", ms=4, color=col.get(runs[a], "k"),
                   label=lab(runs[a]) + (r" ($\psi_{\mathrm{ref}}$)" if a == 0 else ""))
zp = ~np.isnan(D["prod_I_modal"][:kd + 1])
ax[0].semilogy(z[zp & (z > 0)], D["prod_I_modal"][:kd + 1][zp & (z > 0)], "s:", color="#7f7f7f", ms=4,
               label=r"production S2, dz 5 $\mu$m (guided modes)")
zf = ~np.isnan(D["prod_I_full"][:kd + 1])
ax[0].semilogy(z[zf], D["prod_I_full"][:kd + 1][zf], "*", color="k", ms=12, label="production S2 (full field)")
ax[0].axhline(I_PASS, color="k", lw=0.8, alpha=0.5)
ax[0].set_title(r"(a) $I$ against $\psi_{\mathrm{ref}}$ (B1-FG, 5 $\mu$m)")
ax[0].set_ylabel(r"infidelity $I$ (dimensionless)")
ax[1].set_title(r"(b) rel $H$ and rel $N$ against $\psi_{\mathrm{ref}}$")
ax[1].set_ylabel("relative difference (dimensionless)")
ax[2].set_title("(c) energy removed by the spatial absorber")
ax[2].set_ylabel(r"absorbed energy / $N$ (dimensionless)")
for a in ax:
    a.set_xlabel(r"$z$ (m)")
    a.legend(fontsize=8.5)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=130)
print(f"wrote {OUT}")
print("| z (m) | " + " | ".join(f"I {r}" for r in runs[1:]) + " | I production (modal) | I production (full) |")
print("|---" * (len(runs) + 2) + "|")
for k in range(kd + 1):
    print(f"| {z[k]:.1f} | " + " | ".join(f"{D['I'][a, k]:.2e}" for a in range(1, len(runs)))
          + f" | {D['prod_I_modal'][k]:.2e} | {D['prod_I_full'][k]:.2e} |")
