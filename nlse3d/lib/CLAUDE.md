# nlse3d/lib: helper modules of the 3+1D solver

This folder holds the modules that `../solver.py` and `../run.py` import. Do not run them directly. Do not change their numerical code without the checks of `../../docs/VALIDATION.md`.

## Files

| File | What it does | How to use |
|---|---|---|
| `model3d.py` | The (x, y, t) model: grids, operators, disorder class `Disorder3D`, reference Strang solver `Solver3D`, recorder `Recorder3D`, provenance record. | `import model3d as g3` |
| `driver.py` | Driver of one propagation: task file, launch, noise, saves, checkpoints, resume. `../run.py` wraps it. | `import driver` |
| `kernels.py` | Triton passes and the solver F1 (`FastSolver3D`), bitwise equal to `Solver3D`. | Imported by `passes.py` and `../solver.py`. |
| `passes.py` | Solver F2 (`FastSolver3DTL`): the passes of `kernels.py` with the time-last memory layout. | Parent class of `../solver.py`. |
| `model2d.py` | The 2D solver D. It gives the disorder field and the absorber profile. | Imported by `model3d.py`. |
| `fibers.py` | Index profiles and grids of the fibers. | Imported by `model3d.py`. |

## Inputs and outputs

- `driver.py` reads the task file and the mode file `../data/modes256_<fiber>.npz`. It writes `run_<tag>.npz` and `ckpt_<tag>.pt` (`../../docs/METHOD_3D.md`).

## Checks

`../../reproduce/roundoff_3d.py` compares `Solver3D`, F1 and F2. `../../reproduce/accuracy_3d.py` tests THE solver, which uses these modules.
