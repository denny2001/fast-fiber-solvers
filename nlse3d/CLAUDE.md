# nlse3d: the 3+1D solver

This folder holds THE (x, y, t) solver of the nonlinear Schrodinger equation (NLSE) and its run script. The run script uses the fourth-order force-gradient (FG) step B1-FG at dz = 25 µm on Triton kernels. `../docs/METHOD_3D.md` gives the model and the algorithm.

We tested the accuracy of B1-FG at 25 µm for a 35 kW pulse to 3 m, and from 17.5 kW to 140 kW to 10 cm. B1-FG was the cheapest method at every power. At higher power the runs amplify small differences more, so B1-FG needs a shorter step: 10 µm at 70 to 140 kW. For a long run above 35 kW, first compare one full-length run with a shorter B1-FG step. `../README.md`, section "Which solver should you use?", gives the numbers.

## Files

| File | What it does | How to run or use |
|---|---|---|
| `run.py` | Production run script: the driver `lib/driver.py` with the solver of `solver.py`, scheme B1-FG, dz 25 µm. Checks dz, writes the results and the checkpoint. | `python nlse3d/run.py --params <yaml> --out <dir> [--resume] [--L <um>]` |
| `solver.py` | THE solver: class `ComposedSolver3D` (alias `NLSESolver3D`) and `make_composed` (alias `make_solver`). | `make_solver("B1-FG", p, md, device, dz=25.0)`, see `../reproduce/common3d.py` |
| `example_cw_nt2048.yaml` | Quick-start task: continuous wave (CW) at 35 kW, nt 2048, 1 cm. | `python nlse3d/run.py --params nlse3d/example_cw_nt2048.yaml --out runs3d` |
| `params_template.yaml` | Every task key with its unit and default. | Copy and edit. Set `dz: 25.0` and `disorder_update_steps: 10`. |
| `lib/` | Helper modules (model, driver, Triton passes, 2D model, fiber profiles). | Imported by `run.py` and `solver.py`. |
| `modes/` | Generator of the mode file. | `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu` |
| `data/` | The mode file (made by `modes/`) and its summary. | Read by the driver. |

## Inputs

- Task file in YAML format (keys of `params_template.yaml`). Lengths in µm, time in ps, power in W.
- Mode file `data/modes256_<fiber>.npz`, or the path in the task key `modes_file`.

## Outputs

- `<out>/run_<tag>.npz`: keys `z` (µm), `c_guided`, `energy`, `energy_absorbed`, `energy_absorbed_spectral`, `H`, `spectrum`, `xy_maps`, `t`, `Omega`, `freq_THz`, `launch_c`, `params`, `seeds_json`, `status`, `z_end`, `meta` and more. `../docs/METHOD_3D.md` lists them all.
- `<out>/ckpt_<tag>.pt`: torch checkpoint with the carried field under `phi_composed`, the step and the disorder state.
- `<out>/run_<tag>.solver.json`: scheme, step, coefficient table, md5 values of the solver files.
- Exit status 0 when done, 3 when the edge rule stops the run.

## Checks

- `../reproduce/accuracy_3d.py`: infidelity of B1-FG at 25 µm against B1-FG at 5 µm.
- `../reproduce/roundoff_3d.py`: the passes F1 (bitwise) and F2 (round-off) against the reference step.
- `../reproduce/time_step_3d.py`: time per step.
- `../docs/VALIDATION.md` sections 1, 3, 4 and 5 give the results.
