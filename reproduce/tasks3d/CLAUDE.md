# reproduce/tasks3d: 3+1D benchmark tasks

This folder holds the four task files T1 to T4 of the 3+1D tests. They use the reference step dz = 5 µm. For `nlse3d/run.py`, set `dz: 25.0` and `disorder_update_steps: 10` in a copy.

## Files

| File | What it does | How to use |
|---|---|---|
| `T1_null_nt256.yaml` | 15 ps pulse at 35 kW, no coupling of the time bins, nt 256. | `--task T1` in the 3+1D scripts |
| `T2_cw_nt2048.yaml` | Continuous wave (CW) at 35 kW, nt 2048, 0.2 m. | `--task T2` |
| `T3_pulse_35kW_nt10240.yaml` | 15 ps pulse at 35 kW peak, nt 10240, spectral absorber. | `--task T3` |
| `T4_pulse_70kW_nt10240.yaml` | As T3 at 70 kW guided peak power. | `--task T4` |

## Inputs and outputs

The keys and units are those of `../../nlse3d/params_template.yaml` (µm, ps, W). The scripts change only the length, nt and the step.

## Checks

`../../docs/VALIDATION.md` sections 3 and 4 give the results on these tasks.
