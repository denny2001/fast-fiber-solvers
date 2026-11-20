# How to reproduce the results

This document gives the commands that reproduce each figure and table of `README.md` and of `docs/VALIDATION.md`. Run every command from the folder `final_result/`. The GPU hours are for one NVIDIA H200 graphics processing unit (GPU).

## 1. Environment

- Python 3.12, PyTorch (torch) 2.10.0 with CUDA 12.8, Triton 3.6.0, NumPy, SciPy, PyYAML, tqdm and Matplotlib.
- A GPU with fast float64 arithmetic: H100, H200 or B200. The 3+1D tasks at nt 10240 need at least 80 GB of GPU memory. The 2+1D tasks need less than 4 GB at 50 trajectories.
- The figure scripts and the mode generators also run on a central processing unit (CPU).

## 2. Large inputs (not shipped)

Make the mode files first. Each solver reads them at the start of a run.

| File | Size | How to make it | md5 of the file of the tests |
|---|---|---|---|
| `nlse3d/data/modes256_wu-grin-squeezed.npz` | 97 MB | `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu` (5 to 25 minutes on a CPU, or `--device cuda`) | 8af261f62b27c012f72e1d0ffab5a554 |
| `nlse2d/fibers/wu-grin-squeezed/eigenmodes1064_200_res512.npy` | 839 MB | `cd nlse2d/fibers/wu-grin-squeezed && python ../../make_modes.py` (SciPy `eigsh` on a CPU, can take hours) | dcb6cf91fef7a8042777a24d1031585d |
| `nlse2d/fibers/wu-grin-squeezed/eigenvalues1064_200_res512.npy` | 1.7 kB | the same command | d403a0256a07a507997fd9aa01b28fe0 |

Notes:

- The 3+1D file holds a JSON record with the date and the host, so a new file has another md5. Compare the arrays instead. `nlse3d/data/modes256_wu-grin-squeezed_summary.npz` holds every array except the modes. A regeneration with `--device cpu` (torch 2.5.1 on an Apple M-series CPU, 24 minutes) gave all 38 numeric arrays of the file of the tests bitwise equal, the mode arrays included.
- `eigsh` starts from a random vector. A new 2+1D mode file can differ in the sign or phase of each mode and by a rotation inside each group of degenerate modes. A launch is a sum of modes with random phases, so a run with a new mode file is a valid run, but not bitwise equal to a run with the file of the tests.
- The fiber bundles `nlse2d/fibers/fiber_<fiber>_M<M>.npz` are shipped.

## 3. Quick checks (about 0.35 GPU hours in total)

| Command | What it shows | GPU time |
|---|---|---|
| `python reproduce/bitwise_2d.py --steps 2000` | The 2+1D solver is bitwise equal to solver D on tasks T1 to T4. | 3 min |
| `python reproduce/roundoff_3d.py --task T2 --steps 400` | F1 is bitwise equal to the reference 3+1D solver. F2 differs by round-off only. | 2 min |
| `python reproduce/accuracy_3d.py --task T3 --L 1.0e4` | B1-FG at 25 µm against B1-FG at 5 µm on the 35 kW pulse, first 1 cm. | 5 min |
| `python reproduce/time_step_2d.py --tasks T1` | Time per step of solver D and of the 2+1D solver. | 2 min |
| `python reproduce/time_step_3d.py --task T3` | Time per step of the reference, F1, F2 and B1-FG at nt 10240. | 5 min |
| `python reproduce/bitwise_fg_2d.py` | The 2+1D step method B1-FG of the release is bitwise equal to the code of its accuracy tests (needs the original project folder, else SKIP). | 2 min |
| `python reproduce/accuracy_2d.py` | B1-FG at 10 and 5 µm against 1.25 µm on the 10 kW task, first 0.1 m. It repeats the published values. | 4 min |
| `python reproduce/time_step_fg_2d.py --steps_um 10 5` | Time per step of the 2+1D B1-FG and Strang solvers. | 1 min |

## 4. Speed figure and validation figures

The speed figure of `README.md` (Figure 1) and two validation figures come from scripts in `reproduce/`. The figure scripts read small data files in `reproduce/data/` and write PNG files to `reproduce/figures/`. Each runs in seconds on a CPU.

| Figure | Plot command | Data file | How to make the data again | GPU hours |
|---|---|---|---|---|
| 1, speed per meter | `python reproduce/fig1_speed.py` | numbers in the script | `reproduce/time_step_2d.py --tasks T1` and `reproduce/time_step_3d.py --task T3` | 0.2 |
| Validation, F2 against the reference | `python reproduce/fig2_equivalence.py` | `fig2_equivalence_curves.npz` | Test curve: `reproduce/roundoff_3d.py --kinds F2` on each task (T1 and T2: 4000 steps, T3 and T4: 1000 steps). The floor curves F_in, F_step and F_plan came from a test harness that is not in this release. | 0.5 |
| Validation, step methods over 3 m | `python reproduce/fig3_accuracy_3m.py` | `fig3_accuracy_3m.npz` | `reproduce/accuracy_3d.py --task T3 --L 3.0e6 --save_um 1.0e5 --with_strang`. Add `--dz 50` for the B1-FG 50 µm curve. | 33 (21 without the Strang curve) |

Notes on the step-method validation figure:

- The original run computed B1-FG at 5, 25 and 50 µm and B1-H at 25 µm in lock-step. `accuracy_3d.py` computes one candidate per run. B1-H is not exposed in the command line, but `nlse3d/solver.py` has it (scheme `B1-H`).
- The gray curve of the original figure compared the stored 3 m production run (Strang step, 5 µm) with psi_ref. `--with_strang` computes the same Strang step again with the F2 passes. It agrees with the production step to round-off.
- A 3 m run takes more than the usual job limit. Split it into pieces and keep the fields on a large disk. The script has no resume option. A full run needs one GPU with at least 141 GB of memory for the three lock-step solvers at nt 10240, for example an H200.

## 5. Tables

| Table | Source | Command |
|---|---|---|
| 2+1D time per step (`docs/VALIDATION.md` section 2) | Reference and solver at B = 50 | `python reproduce/time_step_2d.py --tasks T1 T2 T3` |
| 3+1D time per step and GPU hours per meter (section 3) | All four 3+1D solvers on T3 | `python reproduce/time_step_3d.py --task T3` |
| 2+1D bitwise tests (section 2) | Trajectories on T1 to T4 | `python reproduce/bitwise_2d.py --steps 0` (full lengths, about 0.3 GPU hours) |
| 3+1D accuracy (section 4) | Lock-step runs | `python reproduce/accuracy_3d.py --task T3 --L 3.0e6 --save_um 1.0e5` and `--task T4 --L 1.0e5 --save_um 1.0e4` (T4: about 1 GPU hour) |
| Time per operation of the step | A profile of the reference solver with the PyTorch profiler | Not in this release. |
| Other GPU types (section 6) | `reproduce/time_step_2d.py` and `reproduce/time_step_3d.py` on each GPU type | 0.1 GPU hours per type |

## 6. Production runs

- 3+1D: copy a task file of `reproduce/tasks3d/`, set `dz: 25.0` and `disorder_update_steps: 10`, then run `python nlse3d/run.py --params <yaml> --out <dir>`. Continue with `--resume`. Extend with `--resume --L <um>`.
- 2+1D: copy `nlse2d/params_template.yaml` (keep `solver: fused_compile`) and run `python nlse2d/run.py --params <yaml> --out <dir> --round <R> --seed <S>`.
- Example Slurm file (adapt the partition and the environment to your cluster):

```bash
#!/bin/bash
#SBATCH --job-name=nlse3d
#SBATCH --partition=<gpu partition>
#SBATCH --gpus=1 --cpus-per-task=4 --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=out.nlse3d
source ~/.bashrc
conda activate <environment with torch 2.10 and triton 3.6>
cd <path>/final_result
python -u nlse3d/run.py --params <path>/task_dz25.yaml --out <path>/runs
```

The option `--resume` needs a checkpoint. Thus run the first piece without `--resume`, and add `--resume` to each later piece.
