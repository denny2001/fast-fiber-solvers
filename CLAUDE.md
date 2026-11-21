# final_result: fast fiber solvers

This release holds two graphics processing unit (GPU) solvers of the nonlinear Schrodinger equation (NLSE) in a multimode graded-index (GRIN) fiber. The 3+1D solver propagates one pulse in (x, y, t), and the 2+1D solver propagates a batch of beams in (x, y). `README.md` is the entry point for a human reader.

## Layout

| Folder | Content |
|---|---|
| `nlse3d/` | THE 3+1D solver, its run script, helper modules, mode generator, example task. |
| `nlse2d/` | THE 2+1D solver, its run script, helper modules, fiber data, mode generator, example task. |
| `docs/` | Method, validation and reproduction documents. |
| `reproduce/` | Scripts for the checks, the timings and the figures, with small data files and task files. |
| `blog/` | Local only, not in git: the blog post and its figures. |

## THE solvers

- 3+1D: `nlse3d/solver.py` (class `ComposedSolver3D`, alias `NLSESolver3D`). Run it only through `nlse3d/run.py`, which fixes the scheme B1-FG (fourth-order force-gradient (FG) step) and the step 25 µm.
- 2+1D: `nlse2d/solver.py` (function `split_step`). Run it through `nlse2d/run.py`.
- 2+1D, opt-in: `nlse2d/solver_fg.py` (class `FGSolver2D`, step method B1-FG). Select it in the task file with `step_method: B1-FG` and `step_um`. `nlse2d/run.py` calls it.

## Environment

- Linux, Python 3.12, PyTorch 2.10.0 with CUDA 12.8, Triton 3.6.0, NumPy, SciPy, PyYAML, tqdm, Matplotlib.
- An NVIDIA GPU with fast float64 arithmetic (H100, H200 or B200). The solvers use complex128 only.
- GPU memory: 3+1D at nt 10240 needs 54 GB to 70 GB. 3+1D at nt 2048 needs 14 GB. 2+1D at 50 beams needs less than 4 GB.

## Quick start

Run from this folder after the mode files exist (section "Large inputs"):

```bash
python nlse3d/run.py --params nlse3d/example_cw_nt2048.yaml --out runs3d
python nlse2d/run.py --params nlse2d/params_example_shell_3e5.yaml --out runs2d --round 1 --seed 260601
python nlse2d/run.py --params nlse2d/params_example_fg_10kW.yaml --out runs2d --round 1 --seed 260601   # B1-FG
```

## Rules for an AI coding assistant

- Do not change the numerical code of `nlse3d/solver.py`, `nlse3d/lib/*.py`, `nlse2d/solver.py`, `nlse2d/solver_fg.py` or `nlse2d/lib/*.py`. If a change is necessary, run the checks of `docs/VALIDATION.md` and `docs/REPRODUCE.md` again before any production run.
- Do not change the step of the 3+1D run script. Its accuracy is measured only at 25 µm.
- Before a new set of runs, ask for the power and the needed accuracy. The advantage of B1-FG over the Strang step is measured at low power (3+1D, 35 kW to 3 m and 70 kW to 10 cm). In 2+1D from 10 to 300 kW, it disappears for the mode-group statistics but stays large for single trajectories. For a power outside the tested range, compare both methods against a converged reference first. `README.md`, section "Which settings should you use?", gives the numbers.
- Keep `solver: fused_compile` and `dtype: complex128` in 2+1D task files. The 2+1D solver refuses other values.
- 2+1D B1-FG accepts only the tested absorbing layer (`absorber_width_um: 40`, `absorber_strength: 5.0e-3`). Do not use a B1-FG step above 10 µm without `reproduce/accuracy_2d.py`.
- Write new code outside `nlse3d/` and `nlse2d/`, and import the solvers from there.
- Do not ship the large mode files. Make them with the generators.

## Units and conventions

- Lengths in µm in all task files and arrays: the step dz, the fiber length L, the save spacing and the output positions `z` and `z_coords`. Divide by 1e6 for m.
- 3+1D: time in ps, power in W (`peak_power`, 35 kW = 3.5e4), energy in W ps, field in sqrt(W)/µm, grid 256 x 256 over 150 µm with nt time bins of dt ps.
- 2+1D: power in W (`input_power`, 300 kW = 3e5), field in sqrt(W)/µm, grid 512 x 512 over 300 µm.
- Carrier wavelength 1.064 µm, n0 = 1.472, n2 = 3.2e-20 m^2/W.

## Large inputs

| File | Generator |
|---|---|
| `nlse3d/data/modes256_wu-grin-squeezed.npz` (97 MB) | `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu` |
| `nlse2d/fibers/wu-grin-squeezed/eigenmodes1064_200_res512.npy` (839 MB) and `eigenvalues1064_200_res512.npy` | `cd nlse2d/fibers/wu-grin-squeezed && python ../../make_modes.py` |

## Docs

| Doc | Purpose |
|---|---|
| `README.md` | Entry point for users: what the solvers do, install, first run, choice of settings, cost. |
| `docs/METHOD_3D.md` | 3+1D model, units, step B1-FG, disorder, absorbers, output and checkpoint formats. |
| `docs/METHOD_2D.md` | 2+1D model, units, reference step, the two changes of the solver, round-file format, the opt-in step B1-FG. |
| `docs/VALIDATION.md` | Every accuracy and speed number with its method, and the md5 values of the tested files. |
| `docs/REPRODUCE.md` | Commands for each figure and table, mode files and their md5 values, GPU hours. |
| `blog/2026-11-09-faster-fiber-solvers.md` | Local only, not in git: the blog post on both solvers. |
| `nlse3d/CLAUDE.md` | Files, inputs, outputs and checks of the 3+1D solver folder. |
| `nlse3d/lib/CLAUDE.md` | The helper modules of the 3+1D solver. |
| `nlse3d/modes/CLAUDE.md` | The 3+1D mode generator. |
| `nlse3d/data/CLAUDE.md` | The mode file of the 3+1D solver. |
| `nlse2d/CLAUDE.md` | Files, inputs, outputs and checks of the 2+1D solver folder, and how to use the opt-in step method B1-FG. |
| `nlse2d/lib/CLAUDE.md` | The helper modules of the 2+1D solver. |
| `nlse2d/fibers/CLAUDE.md` | Fiber bundles and mode files of the 2+1D solver. |
| `nlse2d/fibers/wu-grin-squeezed/CLAUDE.md` | Place of the 2+1D mode files. |
| `docs/CLAUDE.md` | The documents folder. |
| `reproduce/CLAUDE.md` | The check, timing and figure scripts. |
| `reproduce/tasks3d/CLAUDE.md` | The 3+1D benchmark task files. |
| `reproduce/tasks2d/CLAUDE.md` | The 2+1D benchmark task files. |
| `reproduce/data/CLAUDE.md` | The plot data of figures 2 and 3. |
| `reproduce/figures/CLAUDE.md` | The output folder of the figure scripts. |
| `blog/CLAUDE.md` | Local only, not in git: the blog post files. |
| `blog/figures/CLAUDE.md` | Local only, not in git: the figures of the blog post. |
