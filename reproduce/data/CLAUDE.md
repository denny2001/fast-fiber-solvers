# reproduce/data: plot data of figures 2 and 3

This folder holds the small data files that the figure scripts plot, and the published values that `accuracy_2d.py` compares with. They come from the original test runs on one H200 or one H100.

## Files

| File | What it does | How to use |
|---|---|---|
| `fig2_equivalence_curves.npz` | Keys `<task>_z_um`, `<task>_floor_in_l2`, `<task>_floor_step_l2`, `<task>_floor_plan_l2`, `<task>_test_l2` for T1 to T4: relative L2 difference of F2 and of the round-off floors against the reference. | `python reproduce/fig2_equivalence.py` |
| `accuracy_2d_published.npz` | Keys `fg10_I_0p1m`, `fg5_I_0p1m` (infidelity per trajectory), `fg10_rl2_0p1m`, `fg5_rl2_0p1m`, `ref_gp_0p1m`, `fg10_gp_0p1m`, `fg5_gp_0p1m` (power of the 16 mode groups per trajectory), `groups`, job and GPU keys: the 2+1D 10 kW test at z = 0.1 m (B1-FG at 10 and 5 µm against 1.25 µm, H100). | `python reproduce/accuracy_2d.py` |
| `fig3_accuracy_3m.npz` | Keys `z_m`, `runs`, `I`, `rel_l2`, `rel_H`, `rel_N`, `cons_N`, `cons_absorbed`, `prod_I_modal`, `prod_I_full`, `n_save_done`: the 3 m lock-step run on T3. | `python reproduce/fig3_accuracy_3m.py` |

## Checks

`../../docs/REPRODUCE.md` (section 4) gives the commands that make these data again.
