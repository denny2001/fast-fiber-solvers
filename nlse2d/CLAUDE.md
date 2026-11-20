# nlse2d: the 2+1D solver

This folder holds THE (x, y) + z solver of the nonlinear Schrodinger equation (NLSE) and its run script. The solver propagates a batch of beams at a step of 5 µm. Its output is bitwise equal to that of the reference solver D in `lib/model2d.py`, and it is 1.4 to 1.5 times faster. `../docs/METHOD_2D.md` gives the model and the algorithm.

## Step method B1-FG (opt-in)

The run script has a second step method: the fourth-order force-gradient (FG) step B1-FG in `solver_fg.py`. The default stays the Strang step of `solver.py` at 5 µm. To use B1-FG, add `step_method: B1-FG` and `step_um: <h>` to the task file. Also set the tested absorbing layer `absorber_width_um: 40` and `absorber_strength: 5.0e-3`. `params_example_fg_10kW.yaml` is an example. The run script refuses each input that B1-FG does not support (`params_template.yaml`, section "the step method").

- Choose the step from the power and the quantity that you need. For single trajectories at 10 to 75 kW, use 10 µm. At 90 to 300 kW, use 2.5 µm. For the mode-group statistics, use 5 µm. `../README.md`, section "Which solver should you use?", gives the numbers.
- At 25 µm, B1-FG changes the mean power of the highest guided mode group by 33 % to 41 %. Do not use steps above 10 µm without a new accuracy test (`../reproduce/accuracy_2d.py`).
- One B1-FG step costs about 2 Strang steps. Thus B1-FG at 10 µm and the Strang step at 5 µm cost about the same per meter. The single fields of B1-FG are much more accurate.
- B1-FG has no one-pixel zero at the grid edge. Only the absorbing layer removes power there. Thus a B1-FG run and a Strang run differ also in the boundary.
- `solver_fg.py` is bitwise equal to the original code of the accuracy tests (`../reproduce/bitwise_fg_2d.py`). `../docs/METHOD_2D.md` gives the algorithm and the tests. `../docs/VALIDATION.md` section 7 gives the results of the release checks.

## Files

| File | What it does | How to run or use |
|---|---|---|
| `run.py` | Run script: builds the launch and the disorder, calls the solver, writes one round file. | `python nlse2d/run.py --params <yaml> --out <dir> --round <R> --seed <S>` |
| `solver.py` | THE solver: function `split_step` (same arguments as the reference function `split_step_pert_to_mode_torch`). | Imported by `run.py` and `../reproduce/harness2d.py`. |
| `solver_fg.py` | The opt-in step method B1-FG: class `FGSolver2D`, Triton middle pass, absorbing layer, disorder guard. | Imported by `run.py` with `step_method: B1-FG`, and by the B1-FG checks in `../reproduce/`. |
| `params_example_shell_3e5.yaml` | Quick-start task: 8 beams at 300 kW, 1 cm. | `python nlse2d/run.py --params nlse2d/params_example_shell_3e5.yaml --out runs2d --round 1 --seed 260601` |
| `params_example_fg_10kW.yaml` | Quick-start task for B1-FG: 8 beams at 10 kW, 1 cm, step 10 µm. | `python nlse2d/run.py --params nlse2d/params_example_fg_10kW.yaml --out runs2d --round 1 --seed 260601` |
| `params_template.yaml` | Every task key with its unit and default. | Copy and edit. Keep `solver: fused_compile`. |
| `make_modes.py` | Generator of the 200 eigenmodes of the 512 x 512 grid. | `cd nlse2d/fibers/wu-grin-squeezed && python ../../make_modes.py` |
| `lib/` | The reference solver D (`model2d.py`) and the fiber profiles (`fibers.py`). | Imported by `solver.py`, `solver_fg.py` and `run.py`. |
| `fibers/` | Fiber bundles (shipped) and the folder for the mode files. | Read by `run.py`. |

## Inputs

- Task file in YAML format (keys of `params_template.yaml`). Lengths in µm, power in W.
- Mode files `fibers/<fiber>/eigenmodes1064_200_res512.npy` and `eigenvalues1064_200_res512.npy`.
- Fiber bundle `fibers/fiber_<fiber>_M<M>.npz`.

## Outputs

- `<out>/round<RR>_<tag>_seed<S>_P<power>.npz` with the keys `evolution` (complex64 [B, nz, n_modes_save], projections on the eigenmodes), `z_coords` (µm), `P_field` (W, [B, nz]), `seed`, `fiber`, `launch_*`, `params` and `meta`. `../docs/METHOD_2D.md` lists them all. A B1-FG round file has the same keys. Its `z_coords` are exactly 0, every `output_every_um` and L, and its `meta` has `step_method`, `step_um` and `solver_fg`.

## Checks

- `../reproduce/bitwise_2d.py`: bitwise comparison with the reference solver D.
- `../reproduce/time_step_2d.py`: time per step.
- `../reproduce/bitwise_fg_2d.py`: bitwise comparison of `solver_fg.py` with the original B1-FG code (needs the original project folder).
- `../reproduce/accuracy_2d.py`: accuracy of B1-FG at a candidate step against B1-FG at 1.25 µm.
- `../reproduce/time_step_fg_2d.py`: time per step of B1-FG.
- `../docs/VALIDATION.md` sections 1, 2 and 7 give the results.
