# reproduce/tasks2d: 2+1D benchmark tasks

This folder holds the four task files T1 to T4 of the 2+1D tests, with their test lengths already set.

## Files

| File | What it does | How to use |
|---|---|---|
| `params_T1_shell_1.5e5.yaml` | Shell launch at 150 kW, no disorder, 0.1 m. | `--tasks T1` in the 2+1D scripts |
| `params_T2_disorder_off_1.5e5.yaml` | Band-limited disorder switched off at 0.1 m, 150 kW, 0.2 m. | `--tasks T2` |
| `params_T3_shell_3e5.yaml` | Shell launch at 300 kW, no disorder, 0.1 m. | `--tasks T3` |
| `params_T4_3e5.yaml` | Gaussian launch at 300 kW, random disorder, 20 beams, 0.1 m. | `--tasks T4` |

## Inputs and outputs

The keys and units are those of `../../nlse2d/params_template.yaml` (µm, W).

## Checks

`../../docs/VALIDATION.md` section 2 gives the results on these tasks.
