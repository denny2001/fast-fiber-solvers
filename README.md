# GPU solvers for multimode fiber simulations

> **Disclaimer:** Claude Code (Anthropic) wrote the code and the documents of this repository. Although the code has gone through comprehensive testing and benchmarking using Claude Code, Haoyu Wei reviewed them only lightly, so please use with caution.

This repository holds two graphics processing unit (GPU) solvers for light in a multimode graded-index (GRIN) fiber with random disorder. Both solve the nonlinear Schrodinger equation (NLSE) with the split-step Fourier method in double precision.

- **3+1D solver:** pulses on an (x, y, t) grid.
- **2+1D solver:** continuous beams on an (x, y) grid, many beams at once.

You give a task file with the fiber, the launch and the power. The solver writes the mode coefficients and the spectrum along the fiber to a `.npz` file. We compare both solvers with a baseline split-step solver that uses the Strang step at 5 µm (labeled "reference" in the figure and the documents). The solvers use the same physics and the same format of task files as the baseline.

## What to expect

On one H200 GPU, a 3 m run of the 3+1D solver (256 x 256 x 10240 grid, 35 kW pulse) takes about 3.5 hours. The baseline solver takes about 25 hours for the same run. The 3+1D solver is also closer to a converged reference (error 6.6e-6 against 0.26, see "Which settings should you use?").

The 2+1D solver runs 1.4 to 1.5 times faster than the baseline solver and gives the same output numbers, bit for bit.

![GPU time per meter of fiber for the baseline and new solvers](reproduce/figures/fig1_speed.png)

*GPU time per meter of fiber on one H200, baseline (reference) and new solvers. The numbers in the bars give the ratio to the reference. (a) 2+1D, 50 beams on a 512 x 512 grid. (b) 3+1D, one 35 kW pulse on a 256 x 256 x 10240 grid.*

The solvers have limits. They need a Linux machine with an H100, H200 or B200 GPU. We tested them for one fiber model only. At high power, the step method B1-FG needs a shorter step and costs more. The sections "Which settings should you use?" and "Limits" give the details.

## How the solvers differ from the baseline

- **GPU code.** Each pass over the field does its work in one read and one write of the GPU memory. This change alone makes the 2+1D solver 1.4 to 1.5 times faster and the 3+1D solver 2.15 times faster. It does not change the physics.
- **Step method in 3+1D.** The step method B1-FG (a fourth-order force-gradient (FG) step) is accurate at a step of 25 µm. The Strang step of the baseline uses 5 µm and is less accurate. Thus a 3+1D run needs 5 times fewer steps. In 2+1D, B1-FG is an option (see "Which settings should you use?").

## Get started

### 1. Check your hardware

- Linux with an NVIDIA GPU that has fast double-precision (float64) arithmetic: H100, H200 or B200.
- GPU memory: 3+1D at 10240 time points needs 54 GB to 70 GB. 3+1D at 2048 time points needs 14 GB. 2+1D at 50 beams needs less than 4 GB.
- Do not use the L40S, A40 or RTX 5000 Ada cards. Their float64 arithmetic makes them 6 to 19 times slower.

### 2. Install

```bash
conda create -n fastfiber python=3.12 -y
conda activate fastfiber
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. Make the mode files (one time)

The mode files are too large to ship, so make them on your machine. Run these commands from the repository root:

```bash
python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu       # 3+1D, 97 MB, 5 to 25 min on a CPU
cd nlse2d/fibers/wu-grin-squeezed && python ../../make_modes.py && cd -        # 2+1D, 839 MB
```

### 4. Run an example

Run these commands from the repository root:

```bash
# 3+1D: a continuous wave at 35 kW over 1 cm (400 steps of 25 µm, 2048 time points)
python nlse3d/run.py --params nlse3d/example_cw_nt2048.yaml --out runs3d

# 2+1D: 8 beams at 300 kW over 1 cm, Strang step at 5 µm (bit for bit equal to the baseline solver)
python nlse2d/run.py --params nlse2d/params_example_shell_3e5.yaml --out runs2d --round 1 --seed 260601

# 2+1D: 8 beams at 10 kW over 1 cm, step method B1-FG at 10 µm
python nlse2d/run.py --params nlse2d/params_example_fg_10kW.yaml --out runs2d --round 1 --seed 260601
```

Each example takes less than two minutes on one H200. Most of this time is the build of the GPU code and the load of the mode file.

### 5. Read the result

```python
import numpy as np

r3 = np.load("runs3d/run_example_cw_nt2048.npz")
print(r3["z"])                  # save positions along the fiber (µm)
print(r3["c_guided"].shape)     # guided-mode coefficients [z, t, mode]
print(r3["spectrum"].shape)     # power spectrum summed over x and y [z, t]

r2 = np.load("runs2d/round01_example_shell_3e5_seed260601_P3e+05.npz")
print(r2["z_coords"])           # output positions (µm)
print(r2["evolution"].shape)    # mode coefficients [beam, z, mode]
```

`docs/METHOD_3D.md` and `docs/METHOD_2D.md` list every key of the output files.

### 6. Set up your own run

- Copy a task file and change the physical values: power, launch, disorder, fiber length. The templates `nlse3d/params_template.yaml` and `nlse2d/params_template.yaml` list every key with its unit.
- Units in the task files: µm for lengths, W for power, ps for time. For example, `peak_power: 35000.0` is 35 kW, and `L: 3000000.0` is 3 m.
- 3+1D: keep `dz: 25.0` and `disorder_update_steps: 10`. The run script refuses other values.
- 2+1D: keep `solver: fused_compile` and `dtype: complex128`. To use B1-FG, add `step_method: B1-FG` and `step_um` (see the next section).
- 3+1D: continue a stopped run with `--resume`. Extend a finished run with `--resume --L <new length in µm>`.

## Which settings should you use?

In short: use B1-FG, and choose its step from the table. The infidelity I measures how different two fields are in shape: 0 means the same shape. Each value of I in the table is against a converged reference.

| Your simulation | Step of B1-FG | GPU cost per meter | Evidence |
|---|---|---|---|
| 3+1D pulse, up to 35 kW peak power, up to 3 m | 25 µm (`nlse3d/run.py` as shipped) | 0.14 of the baseline solver | I = 6.6e-6 at 3 m. The baseline solver reaches I = 0.26. |
| 3+1D pulse, 35 to 70 kW | 25 µm. Before production, compare one full-length run with B1-FG at 5 µm. | 0.14 of the baseline solver | I = 7.0e-8 at 10 cm at 70 kW. Not measured beyond 10 cm. |
| 3+1D pulse, 70 to 140 kW | 10 µm. Before production, compare one full-length run with B1-FG at 2.5 µm. The run script refuses a peak power above 100 kW. | 0.35 of the baseline solver | At 140 kW and 10 cm: I = 1.9e-8 at 10 µm. Not measured beyond 10 cm. |
| 2+1D beam, 10 to 75 kW, single beams | 10 µm (`step_method: B1-FG`, `step_um: 10`) | same as the 2+1D solver at 5 µm | I <= 2.1e-4 up to 3 m. No tested Strang step passes. |
| 2+1D beam, 90 to 300 kW, single beams | 2.5 µm (5 µm is enough at 150 kW). Beyond about 1 m, do not use single beams as results. | 4 times the 2+1D solver at 5 µm | Small differences grow 220 to 490 times from 2 m to 3 m. |
| 2+1D beam, 10 to 300 kW, mode-group statistics over many beams | 5 µm. The Strang step at 2.5 µm is equally good. | 2 times the 2+1D solver at 5 µm | Error of the mean power of the highest guided mode group: 1.2 % (B1-FG, 5 µm), 0.5 % (Strang step, 2.5 µm), about 7 % (Strang step, 5 µm). |

- B1-FG helps most for results that depend on the phase of the field: single fields, interference, coherence, or the comparison of two runs. For these results, it costs 5.6 to 27 times less than the Strang step at the same accuracy.
- For results that do not depend on the phase, such as the mean power in each mode group over many beams, the two step methods cost about the same.
- At high power, B1-FG needs a shorter step.
- If your case is not in the table, make a reference for a few beams with B1-FG at 2.5 µm and 1.25 µm. These two runs must agree. Then compare a few B1-FG steps with the reference, and use the longest step that passes.

## GPU time and cost

| GPU | 2+1D, ms per step (50 beams) | 3+1D B1-FG, ms per step (10240 time points) | 3+1D hours per 3 m | 3+1D cost per 3 m (USD) |
|---|---|---|---|---|
| H100 (80 GB) | 0.970 | 126.3 | 4.2 | 3.09 |
| H200 | 0.740 | 105.5 | 3.5 | 4.14 |
| B200 | 0.492 | 77.2 | 2.6 | 3.78 |

The costs use the priority-tier prices of one university cluster in United States dollars (USD). Your prices can differ.

## Limits

- We tested the solvers for one fiber model (`wu-grin-squeezed`), 3+1D pulses at 17.5 to 140 kW peak power, 2+1D beams at 10 to 300 kW continuous-wave (CW) power, and runs up to 3 m. Outside this range, compare against a reference first (see the previous section).
- The bit equality of the 2+1D solver holds on an H200 with torch 2.10.0 and Triton 3.6.0. On other hardware or versions, run `python reproduce/bitwise_2d.py` first.
- On the slow float64 cards, a given seed gives another 3+1D disorder realization (`docs/VALIDATION.md`, section 6).

## Repository layout

| Path | Content |
|---|---|
| `nlse3d/` | The 3+1D solver (`solver.py`), its run script (`run.py`), example and template task files, mode generator. |
| `nlse2d/` | The 2+1D solvers (`solver.py`, and `solver_fg.py` for B1-FG), run script, example and template task files, fiber data, mode generator. |
| `docs/` | Method, validation and reproduction documents. |
| `reproduce/` | Scripts that check the accuracy, measure the speed and redraw the figures. |

Run only the two run scripts for production. The files in `lib/` are helper modules of the solvers.

## Documents

| Doc | Purpose |
|---|---|
| `README.md` | This file: what the solvers do, install, first run, choice of settings, cost. |
| `docs/METHOD_3D.md` | 3+1D model, units, step method B1-FG, disorder, absorbers, output and checkpoint formats. |
| `docs/METHOD_2D.md` | 2+1D model, units, the two step methods, disorder, launch, output format. |
| `docs/VALIDATION.md` | Every accuracy and speed number with its method, and the md5 values of the tested files. |
| `docs/REPRODUCE.md` | Commands that reproduce each figure and table, with the GPU hours. |
| `CLAUDE.md` and the `CLAUDE.md` of each folder | Short guides for an AI coding assistant: folder content, inputs, outputs, rules. |

## Reproduce our results

`docs/REPRODUCE.md` gives the command for each figure and table. The quick checks:

- `python reproduce/fig1_speed.py` redraws the figure above from a small data file.
- `python reproduce/bitwise_2d.py` shows that the 2+1D solver gives the same bits as the baseline solver.
- `python reproduce/accuracy_3d.py` and `python reproduce/accuracy_2d.py` check the accuracy against a reference.
- `python reproduce/time_step_3d.py` and `python reproduce/time_step_2d.py` measure the time per step on your GPU.
