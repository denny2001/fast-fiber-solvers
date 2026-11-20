# nlse3d/data: the 3+1D mode file

This folder holds the mode file of the 3+1D solver. The driver reads `modes256_<fiber>.npz` from here when the task key `modes_file` is empty.

## Files

| File | What it does | How to use |
|---|---|---|
| `modes256_wu-grin-squeezed.npz` | Not shipped (97 MB). Guided modes `F_L_t`, grids `x`, `y`, index `nr`, constants `lam00`, `dk1`, `k_ref`, `k1_ref`, `betas15`, `S15`, `gamma_eff`. | Make it with `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu`. |
| `modes256_wu-grin-squeezed_summary.npz` | Every key of the mode file of the tests except the mode arrays. | Reference values for a check of a new mode file. |

## Checks

`../../docs/REPRODUCE.md` (section 2) gives the md5 value of the mode file of the tests and the result of a regeneration.
