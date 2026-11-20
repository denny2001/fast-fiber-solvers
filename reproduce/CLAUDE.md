# reproduce: checks, timings and figures

This folder holds the scripts that repeat the tests of `../docs/VALIDATION.md` and redraw the speed figure of `../README.md` and the validation figures. Run every script from the folder `final_result/`. `../docs/REPRODUCE.md` gives the commands and the graphics processing unit (GPU) hours.

## Files

| File | What it does | How to run |
|---|---|---|
| `bitwise_2d.py` | Bit comparison of the 2+1D solver with the reference solver D on tasks T1 to T4. | `python reproduce/bitwise_2d.py [--steps 2000]` (GPU) |
| `time_step_2d.py` | Time per step of solver D and of the 2+1D solver. | `python reproduce/time_step_2d.py [--tasks T1]` (GPU) |
| `bitwise_fg_2d.py` | Bit comparison of the 2+1D step method B1-FG (fourth-order force-gradient (FG) step, `nlse2d/solver_fg.py`) with the original code of its accuracy tests. Needs the original project folder, else SKIP. | `python reproduce/bitwise_fg_2d.py [--orig <folder>]` (GPU) |
| `accuracy_2d.py` | Infidelity and mode-group power change of B1-FG at candidate steps against B1-FG at 1.25 µm. With the defaults, also the comparison with the published 10 kW values at 0.1 m. | `python reproduce/accuracy_2d.py [--power 1e4 --steps 10 5 --L 1e5]` (GPU) |
| `time_step_fg_2d.py` | Time per step of B1-FG and of the 2+1D Strang solver. | `python reproduce/time_step_fg_2d.py [--steps_um 10]` (GPU) |
| `harness2d.py` | Shared code of the 2+1D scripts: task builder and bit comparison. | Imported. |
| `roundoff_3d.py` | F1 and F2 against the reference 3+1D step: differing bits and relative L2 difference. | `python reproduce/roundoff_3d.py [--task T2 --steps 400]` (GPU) |
| `accuracy_3d.py` | Infidelity of B1-FG at 25 µm against B1-FG at 5 µm. | `python reproduce/accuracy_3d.py [--task T3 --L 1.0e4]` (GPU) |
| `time_step_3d.py` | Time per step and GPU hours per meter of the four 3+1D solvers. | `python reproduce/time_step_3d.py [--task T3]` (GPU) |
| `common3d.py` | Shared code of the 3+1D scripts: solver builder, lock-step runs with separate random generators, infidelity. | Imported. |
| `fig1_speed.py` | Figure 1 of `../README.md` (speed per meter). | `python reproduce/fig1_speed.py` (CPU) |
| `fig2_equivalence.py` | Validation figure: F2 against the reference, from `data/`. | `python reproduce/fig2_equivalence.py` (CPU) |
| `fig3_accuracy_3m.py` | Validation figure: step methods over 3 m, from `data/`. | `python reproduce/fig3_accuracy_3m.py` (CPU) |
| `tasks3d/`, `tasks2d/` | Benchmark task files. | Read by the scripts. |
| `data/`, `figures/` | Plot data in and figures out. | Read and written by the figure scripts. |

## Inputs and outputs

- Inputs: the mode files (`../docs/REPRODUCE.md`, section 2), the task files, the data files.
- Outputs: tables and PASS or FAIL lines on the terminal. The figure scripts write PNG files to `figures/`.

## Checks

The expected values are in `../docs/VALIDATION.md`. `bitwise_2d.py` prints PASS when every value is equal. `roundoff_3d.py` prints PASS when F1 has 0 differing values.
