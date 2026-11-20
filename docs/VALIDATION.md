# Validation of the two solvers

This document lists every accuracy and speed number of this release and the method that measured it. All runs used one NVIDIA H200 graphics processing unit (GPU) with driver 580.178.04, PyTorch (torch) 2.10.0+cu128 (CUDA 12.8) and Triton 3.6.0, unless a row says otherwise. "Job" is the job number of the Slurm scheduler on the cluster that ran the test. The original test scripts are not in this release. `reproduce/` holds the scripts that repeat each test on the release code (`docs/REPRODUCE.md`).

## Terms

- Bitwise equal: every float64 number has the same bits. The comparison uses int64 views, so -0 and +0 count as different.
- Relative L2 difference (rel L2): ||X - R|| / ||R|| of two fields X and R.
- Infidelity: I = 1 - |<a, b>| / (|a| |b|). I is 0 for two fields of the same shape. It ignores a common phase and a common scale.
- psi_ref: the converged reference field, B1-FG (fourth-order force-gradient (FG) step) at dz = 5 µm.
- Tasks of the 3+1D solver (`reproduce/tasks3d/`): T1 null run (nt 256), T2 continuous wave (CW) at 35 kW (nt 2048), T3 15 ps pulse at 35 kW (nt 10240), T4 pulse at 70 kW (nt 10240).
- Tasks of the 2+1D solver (`reproduce/tasks2d/`): T1 shell launch at 150 kW, T2 band-limited disorder switched off at 0.1 m, T3 shell launch at 300 kW, T4 Gaussian launch with random disorder.

## 1. The release code against the original code (this release, 2026-11-10)

The release copies change only import paths, file names, pin checks, user-visible names and comments. A comparison of the abstract syntax trees (comments and docstrings removed) shows no other change. Job 32801901 ran both versions on the same tasks on one H200 (11 minutes in total).

| Check | Method | Result |
|---|---|---|
| (a) 3+1D: `nlse3d/run.py` against the original runner of B1-FG | Task T3 with dz 25 µm, 100 steps (2.5 mm), saves every 0.5 mm, same task file. Compare every array of `run_<tag>.npz` except `meta`, and every entry of the checkpoint except `runner`. | Pass: 8 715 612 values of the result file and 1 342 832 666 values of the checkpoint, 0 differ. |
| (b) 2+1D: `nlse2d/run.py` against the original driver of the bitwise solver | 2000 steps of 5 µm, 50 trajectories, band-limited disorder, seed 260601. Compare every array of the round file except `meta`. The same check against the reference driver of solver D. | Pass: 151 138 values, 0 differ, against both drivers. |
| (d) Scripts of `reproduce/` on the release code | `bitwise_2d.py --steps 2000` on T1 to T4. `roundoff_3d.py --task T2 --steps 400`. `time_step_2d.py --tasks T1`. `time_step_3d.py --task T3`. `accuracy_3d.py --task T3 --L 1.0e4`. | 2+1D: T1 to T4 bitwise equal (PASS). 3+1D: F1 0 differing values (PASS), F2 rel L2 5.5e-15 at 2 mm. Time per step: 2+1D 0.9967 ms (reference) and 0.6877 ms (solver) at B = 50. 3+1D at nt 10240: 150.38, 91.58, 69.71 and 105.55 ms. B1-FG at 25 µm against 5 µm: I = 3.3e-9 at 1 cm. The Strang step at 5 µm against the same reference: I = 3.2e-6 at 1 cm (`accuracy_3d.py --with_strang`, job 33204485, H200). |
| (c) Quick start of `README.md` | The two commands as written, from the folder `final_result/`. | Pass: both commands end with exit status 0 and write the files that `README.md` names (3+1D: 26 s for 400 steps, 2+1D: 6.6 s for 2000 steps). |

## 2. The 2+1D solver (`nlse2d/solver.py`): bitwise equal to solver D

Jobs 31802799, 31802800 and 31802801 (2026-11-03) tested the original file of `nlse2d/solver.py`.

| Test | What it checks | Result |
|---|---|---|
| Triton tail | The tail kernel against the compiled reference tail: B = 1 to 100, both potential shapes, three Kerr coefficients, real fields | 0 of 716 177 408 values differ |
| Scale fold | The fold of 1/n into the diffraction factor | 0 values differ. The same two cuFFT kernels run, with no scale kernel. |
| One step | One full step, 12 cases | 0 values differ |
| Trajectories | Tasks T1 to T4 at full length (20 000 to 40 000 steps), T1 with B = 1, 13 production task files over 2000 steps, five variants (disorder ramp, Kerr scale 0, linear disorder, disorder log) | 23 of 23 cases bitwise equal, with equal generator states |
| Production rounds | Two full 3 m rounds (600 000 steps each) through the reference driver and the fast driver | 0 of 29 262 000 values differ in each round. The arrays equal the stored production files. |
| Repeat runs | Two runs of T2 | Bitwise equal to each other and to the reference |
| Self-tests | The self-tests of the reference module with the new function | Pass |

Time per step (job 31802800). Method: (t(3000 steps) - t(1000 steps)) / 2000, with outputs only at the first and the last step.

| Case | Reference (ms) | Solver (ms) | Speedup |
|---|---|---|---|
| T1, B = 20 | 0.4294 | 0.2977 | 1.44 |
| T1, B = 50 | 1.0078 | 0.6766 | 1.49 |
| T1, B = 100 | 1.9770 | 1.3059 | 1.51 |
| T2, B = 50 | 1.0503 | 0.7347 | 1.43 |
| T3, B = 50 | 1.0091 | 0.6777 | 1.49 |

At B = 1, kernel launches limit the step, and the reference time changed by 20 % between jobs. Thus no speedup is given for B = 1. One 3 m round with 50 trajectories took 405 s to 417 s with the solver, against 605 s to 613 s with the reference. The peak memory is that of the reference within 0.01 GB.

## 3. The 3+1D solvers F1 and F2

- F1 (`nlse3d/lib/kernels.py`): the equivalence test gives a difference of exactly 0 on T1 to T4, on a 0.2 m CW run and on a restart from a 3 m checkpoint. Five frozen tests of the reference module and a resume test pass. The production runner of F1 wrote files that are bitwise equal to those of the reference runner (jobs 32451769 and 32451770).
- F2 (`nlse3d/lib/passes.py`): F2 uses other FFT plans, so the test compares it with three round-off floors of the reference arithmetic: F_in (start field changed in the last digit), F_step (each number moved by one unit in the last place after each step) and F_plan (the FFT plans of F2). F2 lies on F_plan on T1 to T4 (jobs 32165674, 32165675 and 32165676). `reproduce/fig2_equivalence.py` draws the curves.
- F2 runner test: rel L2 2.8e-11 against the reference at 0.1 m. The difference grows as z^2, because the plans change the energy by about 2.5e-16 per step and the Kerr phase turns this into a phase difference. The estimate at 3 m is 3e-8 in rel L2 and below 1e-15 in I.

Time per step at nt 10240 on task T3 (bare step, no saves; reference profile job 31536121):

| Solver | dz (µm) | ms per step | H200 hours per m | Speedup |
|---|---|---|---|---|
| Reference (Strang, compiled kernels) | 5 | 150.2 | 8.34 | 1.00 |
| F1 | 5 | 90.5 | 5.03 | 1.66 |
| F2 | 5 | 69.8 | 3.88 | 2.15 |
| B1-FG (THE solver) | 25 | 105.2 | 1.17 | 7.14 |

## 4. THE 3+1D solver (`nlse3d/solver.py`, B1-FG at 25 µm): accuracy

Method: lock-step runs from the same launch, noise and disorder seed. The candidates are compared with psi_ref every 10 cm. The pass rule is I <= 1e-3 at full length.

| Check | Result |
|---|---|
| Is psi_ref converged? | Two fine references of two scheme families (B1-FG and B1-HY at 2.5 µm) agree to I = 1.6e-11 to 3.3e-11. The estimated I of psi_ref is 3e-12 to 6e-11. |
| Same problem? | The production run and psi_ref have bitwise equal launch coefficients and disorder maps (12 000 maps to 3 m). |
| Chaos | A change of 1e-8 at 2 m grows by a factor of 14.5 to 3 m, linear in z, not exponential. |

Task T3 (35 kW), 0 to 3 m (jobs 32476382 to 32476398, 2026-11-08 and 2026-11-09):

| Method, step | I at 3 m | Result | Cost per meter against the Strang step at 5 µm |
|---|---|---|---|
| B1-FG, 25 µm (THE solver) | 6.6e-6 | Pass, 150 times below the limit | 0.30 |
| B1-H, 25 µm | 8.2e-4 | Pass, small margin | 0.20 |
| B1-FG, 50 µm | 1.9e-3 | Fail from 2.4 m | 0.15 |
| Strang (production), 5 µm | 0.26 | Fail from about 0.2 m | 1 |

For B1-FG at 25 µm, I grows as z^1.9. The largest relative difference of the energy N is 1.6e-5 and that of the Hamiltonian H is 3.6e-4. `reproduce/fig3_accuracy_3m.py` draws the curves.

Task T4 (70 kW), 0 to 10 cm (jobs 32738133 and 32738134): psi_ref has an estimated I of 4e-12 to 6e-11. At 10 cm, B1-FG at 25 µm gives I = 7.0e-8, B1-H at 25 µm 2.8e-6, B1-FG at 50 µm 5.1e-6 and the Strang step at 5 µm 3.5e-4. Extrapolations to 3 m give I between 3e-6 and 6e-5 for B1-FG at 25 µm. No 3 m run at 70 kW exists.

Convergence of the original production step: the Strang step at dz = 5 µm against dz = 2.5 µm gives I = 7.2e-4 on T2 at 0.2 m.

## 5. The production runner `nlse3d/run.py`

Test of the original runner (jobs 32733050 and 32733052, 2026-11-09):

| Test | Result |
|---|---|
| Runner against the stage code, nt 2048, 0.1 m | 136 649 855 values, 0 differ |
| Runner against the stage code, nt 10240, 4 cm | 676 081 228 values, 0 differ |
| Disorder maps against a new disorder object with the same seed | 400 maps (nt 2048) and 160 maps (nt 10240), 0 differ |
| Split at 4 cm and resume, against the run without a split | 136 658 294 values, 0 differ |
| Checkpoint of the Strang driver given to the runner, and the reverse | ValueError and KeyError, no file changed |
| `FAST3D_ALLOW_FALLBACK=1`, or a task file with dz = 5 µm | Exit status 1 before the run |

Time per step with saves and checkpoints:

| Task | Run | dz (µm) | ms per step | H200 hours per m | Peak memory (GB) |
|---|---|---|---|---|---|
| nt 2048, 0.1 m | Reference driver | 5 | 27.24 | 1.51 | 14.1 |
| nt 2048, 0.1 m | `nlse3d/run.py` | 25 | 21.19 | 0.24 | 14.1 |
| nt 10240, 4 cm | F2 runner | 5 | 71.58 | 3.98 | 70.0 |
| nt 10240, 4 cm | `nlse3d/run.py` | 25 | 113.59 | 1.26 | 70.0 |

A 3 m run at nt 10240 thus takes about 3.8 H200 hours, against about 25 hours with the reference.

## 6. Other GPU types (2026-11-10)

One job for each GPU type timed the bare steps (2+1D: B = 50, task T2 with disorder; 3+1D: task T3). Cost uses the priority-tier rates of the cluster in United States dollars (USD) per GPU hour.

| GPU | 2+1D solver, ms per step | 3+1D B1-FG nt 10240, ms per step | 3+1D: hours per 3 m | 3+1D: USD per 3 m |
|---|---|---|---|---|
| H100 (80 GB) | 0.970 | 126.29 | 4.2 | 3.09 |
| H200 | 0.740 | 105.51 | 3.5 | 4.14 |
| B200 | 0.492 | 77.17 | 2.6 | 3.78 |
| L40S | 4.636 | out of memory | - | - |
| RTX 5000 Ada | 6.137 | not enough memory | - | - |
| A40 | 10.623 | out of memory | - | - |

- The 3+1D step at nt 10240 needs 53.9 GB without saves. Only the H100, H200 and B200 hold it.
- The H100 gives bitwise the same fields as the H200. The B200 agrees to round-off.
- On the RTX 5000 Ada, A40 and L40S, a seeded draw of 262 144 random values differs from the H200 draw. Thus a given seed gives another 3+1D disorder realization there. The solver arithmetic itself agrees to round-off.
- These cards compute float64 at 1/38 to 1/47 of their float32 rate. Thus they are 6 to 19 times slower than the H200.

## 7. The 2+1D step method B1-FG (`nlse2d/solver_fg.py`, 2026-11-18)

Job 33861488 ran the checks (a) to (e) on one H100 (80 GB, driver 580.178.04) in 5 minutes. Job 33862940 repeated check (b) at 10 µm with a printout of the group-power differences (3 minutes). The H100 gives bitwise the same fields as the H200 (section 6). All runs use the absorbing layer w = 40 µm, a_max = 5e-3 per µm, without the one-pixel zero.

| Check | Method | Result |
|---|---|---|
| (a) `solver_fg.py` against the original B1-FG code (`reproduce/bitwise_fg_2d.py`) | The original code is `bfast2d/composed2d.py` (md5 a1e3c75a59bcf4f3e15c8b77e431ece5) of the project folder. It produced the published 2+1D B1-FG numbers. Task T3 (300 kW, no disorder, 1 mm) and task T2 (150 kW, band-limited disorder, 2 mm, four disorder blocks, switch-off at 1 mm), B = 50, steps 10 µm and 5 µm. Compare the field at every 250 µm and at the end, the z values of the disorder calls and the generator states. | Pass: 4 of 4 cases, 838 860 800 values, 0 differ. Equal disorder calls (0, 250, 500 and 750 µm) and equal generator states. |
| (b) Accuracy and a published value (`reproduce/accuracy_2d.py`) | The 10 kW task of the low-power test (T3 launch with input_power 1e4, seed 260601, B = 50), B1-FG at 10 µm and 5 µm against B1-FG at 1.25 µm, to 0.1 m. | At 0.1 m: max I = 4.998e-7 (10 µm) and 4.334e-8 (5 µm). The 50 values of I of each step are bitwise equal to the published values (job 33019247, H100). The group powers agree to a relative difference of at most 6.5e-16. They are not bitwise equal, because the GPU sum of `index_add_` has no fixed order. Highest guided group at 0.1 m: -0.42 % (10 µm) and -0.049 % (5 µm). |
| (c) Run script, default path | The quick-start task `params_example_shell_3e5.yaml` with the previous `nlse2d/run.py` (md5 a75d71a684e49e31d056b85b5e5fa0da) and with the new one. Compare every array of the round file except `meta`. | Pass: 13 arrays (56 506 numbers, and the text arrays `params`, `fiber` and `launch_kind`) bitwise equal. `meta` has the same keys. |
| (c) Run script, B1-FG path | `params_example_fg_10kW.yaml` (8 beams, 10 kW, 1 cm, 10 µm). Then 13 task files with unsupported inputs and 3 valid ones through `load_params`. | Pass: exit status 0, a round file with `evolution` complex64 [8, 6, 200], `z_coords` 0 to 10 000 µm in steps of 2000 µm, `P_field` loss 3.5e-6 to 5.4e-6 over 1 cm, `step_method` and `step_um` in `params` and `meta`. Each of the 13 unsupported inputs gives a `ValueError`. The 3 valid ones pass. |
| (d) `reproduce/bitwise_2d.py --steps 2000` | The Strang solver against solver D on T1 to T4, after the change of `nlse2d/run.py`. | Pass: T1 to T4 bitwise equal, with equal generator states. |
| (e) Time per step (`reproduce/time_step_fg_2d.py`) | B = 50, 512 x 512, T3 launch at 75 kW with the layer, (t(520 steps) - t(20 steps)) / 500. | H100: B1-FG 1.7606 ms per step at 10 µm and at 5 µm. The Strang solver needs 0.8815 ms per step at 5 µm. Thus B1-FG at 10 µm costs 1.00 times the Strang solver per meter. The published H200 value is 1.331 ms per step (ratio 1.97 against the Strang step). |

GPU time of these checks: 0.14 H100 hours.

## 8. md5 values of the tested files

Original files (tested in sections 2 to 6):

| Original file | md5 | Release file |
|---|---|---|
| 3+1D `composed_v1.py` | 6ebd4b5f3835533b665e28cf9e8f9288 | `nlse3d/solver.py` |
| 3+1D `run3d_bfg.py` | ed41a3f68136783a93e8e2751f446dcf | `nlse3d/run.py` |
| 3+1D `fast_solver_tl_v1.py` | ee4abd33e602713c5fb7a5620d767eae | `nlse3d/lib/passes.py` |
| 3+1D `fast_solver_v1.py` | 878829185ba844384f00b30c93f68df2 | `nlse3d/lib/kernels.py` |
| 3+1D `gp3d_solver.py` | d8892cea62aea9c76a2e125b901163c1 | `nlse3d/lib/model3d.py` |
| 3+1D `run3d.py` | db48daf2c61f66831490cd7e358db643 | `nlse3d/lib/driver.py` |
| 2+1D `gp_solver_fast_v2.py` | c429e0d86321d3421d44415ac833fcc0 | `nlse2d/solver.py` |
| 2+1D solver D `gp_solver.py` | 8c8c1a9b5203fbdd1c574e94e4836df4 | `nlse2d/lib/model2d.py`, `nlse3d/lib/model2d.py` (no change) |
| `fibers.py` | 86f4ace5fa7a56825001bd6895e56ce6 | `nlse2d/lib/fibers.py`, `nlse3d/lib/fibers.py` (no change) |

Release files (tested in sections 1 and 7). If a file has another md5, run the checks of `docs/REPRODUCE.md` before production runs.

| Release file | md5 |
|---|---|
| `nlse3d/solver.py` | 6097ad3c84a1da1e873f1fc15e6583c3 |
| `nlse3d/run.py` | 3580faf881d06c62ad79904767a817b8 |
| `nlse3d/lib/passes.py` | d6116449d1380238b577f5ebfc57311d |
| `nlse3d/lib/kernels.py` | bc01ad01015b2d7dc41c6539f3453554 |
| `nlse3d/lib/model3d.py` | 1746c377876d4586e55c6e74caf704a1 |
| `nlse3d/lib/driver.py` | 8783505a75b94a9c61b290f124c7a053 |
| `nlse3d/lib/model2d.py`, `nlse2d/lib/model2d.py` | 8c8c1a9b5203fbdd1c574e94e4836df4 |
| `nlse3d/lib/fibers.py`, `nlse2d/lib/fibers.py` | 86f4ace5fa7a56825001bd6895e56ce6 |
| `nlse2d/solver.py` | 0ab05015cca3ba047d29e4a3a3d90984 |
| `nlse2d/run.py` (before 2026-11-18, without B1-FG) | a75d71a684e49e31d056b85b5e5fa0da |
| `nlse2d/run.py` (with the key `step_method`, section 7) | 94dda726c80802f626464d73cef6172c |
| `nlse2d/solver_fg.py` (section 7) | ba7aee747010c8fbe4cd6da227b65d7f |

## 9. Limits

- The bit equality of the 2+1D solver and of F1 holds in the tested environment (H200, torch 2.10.0+cu128, Triton 3.6.0). On other GPUs or versions, the FFT plans or the compiled reference kernels can change.
- The accuracy of B1-FG at 25 µm is measured on T3 to 3 m and on T4 to 10 cm only.
- The 2+1D step method B1-FG is accurate for single fields at 10 µm up to 75 kW. At 25 µm it changes the mean power of the highest guided mode group by 33 % to 41 % (`docs/METHOD_2D.md`, section "Step method B1-FG"). Its accuracy is measured only with the absorbing layer w = 40 µm, a_max = 5e-3 per µm.
- Single precision (complex64) failed: no variant passed I <= 1e-3 at 2 m.
