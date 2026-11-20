# Method of the 2+1D solver

This document describes the model and the step algorithm of the (x, y) + z solver in `nlse2d/`. The solver integrates the nonlinear Schrodinger equation (NLSE) of a continuous beam in a multimode graded-index (GRIN) fiber. It propagates a batch of B independent trajectories at once. The code docstrings of `nlse2d/lib/model2d.py`, `nlse2d/solver.py` and `nlse2d/solver_fg.py` give the same content with more detail. The section "Step method B1-FG" describes the opt-in step method.

## Units and grid

- Length: µm. Power: W.
- The field psi[b, x, y] has the unit sqrt(W)/µm, so dx dy Σ_xy |psi|^2 is the power of trajectory b.
- The grid has `xy_res` x `xy_res` = 512 x 512 points over `Lxy` = 300 µm (x = linspace(-150, 150, 512), dx = 300/511 µm).
- The wavelength is 1.064 µm, k0 = 2π/1.064 per µm, n0 = 1.472 and n2 = 3.2e-20 m^2/W.
- The fiber profiles are in `nlse2d/lib/fibers.py`. The production fiber is `wu-grin-squeezed`.

## Model and reference step (solver D)

The reference solver D is the function `split_step_pert_to_mode_torch` of `nlse2d/lib/model2d.py`. One step of length dz is

psi_(i+1) = M K(|chi|^2) U_i chi, with chi = D U_i psi_i,

- U_i = exp(-i (V + k0 dn_i) dz/2), the half step of the GRIN potential V = k0 (n0^2 - n^2) / (2 n0) and of the disorder dn_i.
- D = F^-1 exp(-i k_perp^2 dz / (2 k0 n0)) F, the diffraction step with the 2D fast Fourier transform (FFT) F.
- K(a) = exp(+i k0 n2 a dz), the Kerr phase.
- M, the boundary mask: 0 on the one-pixel frame at the edge of the grid, 1 elsewhere. An optional absorbing layer (keys `absorber_width_um`, `absorber_strength`) multiplies M by exp(-dz a(x, y)).

The variant `fused_compile` carries the field phi_i = U_i psi_i. Then one step is chi = ifft2(D fft2(phi)) and phi ← chi U_i^2 M K(|chi|^2), with one compiled elementwise "tail" after the FFTs. At a new disorder block the loop multiplies once by U_i conj(U_(i-1)). At each output point it removes the half step. The production runs used this variant at dz = 5 µm and complex128.

## THE solver (`nlse2d/solver.py`)

The function `split_step_pert_to_mode_torch_fast` (alias `split_step`) takes the arguments of the reference function. It changes two parts of the step and keeps all other code of the reference:

1. Scale fold. The grid has n = 512 x 512 = 2^18 points. The solver multiplies the diffraction factor by 2^-18 once and calls the inverse FFT without its 1/n scale. A multiplication by a power of two causes no rounding, so the result does not change. This holds if no value becomes subnormal. The solver checks the FFT input at the output steps (a sampled check).
2. Triton tail. A Triton kernel replaces the compiled tail. It computes one complex element per thread and writes the field in place. It writes each fused multiply-add (FMA) explicitly in the form that the compiled reference kernel uses, and it negates with a sign-bit flip. Thus the output is bitwise equal to the reference.

The solver accepts only the variant `fused_compile`, complex128, a CUDA device and a grid with a power-of-two point count. Other inputs raise a `ValueError`. There is no fallback path.

## Disorder

- `disorder_type`: `none`, `random` (the 2025 model: filtered uniform noise of amplitude `max_delta_n`, new every `L_pert`), `linear` (a random transverse tilt) or `bandlimited` (a random field with |k_perp| <= 2π / `disorder_lperp_um` and rms `disorder_rms` over the core, with maps every `disorder_lz_um`/2, linear in z between maps).
- The potential is rebuilt every `disorder_update_steps` steps.
- `disorder_off_um` switches the disorder off from that z. `disorder_ramp_um` [z1, z2] ramps it down linearly.
- The draws use the seeded torch generators (`numpy.random.seed(seed)` and `torch.manual_seed(seed)` before the launch).

## Launch

`launch` sets the start field of each trajectory: `gaussian` (a Gaussian of width `sigma` at `off_axis`, projected on 200 eigenmodes with random phases), `shell` (a uniform draw on the linear (P, H) shell of the guided modes, H = `launch_H_over_beta0P` β0 P), `rj` (Rayleigh-Jeans spectrum), `mode` (one eigenmode) or `gaussian_guided`. `input_power` is the power of each trajectory (W).

## Command line and seed

`python nlse2d/run.py --params <yaml> --out <dir> --round <R> [--seed S]` writes one round file. `--seed` sets the seed. Without it, the driver uses a seed rule from the folder name and the power, or else the `seed` key of the task file. The driver refuses to overwrite a round file.

## Output file (round file)

The name is `round<RR>_<tag>_seed<S>_P<power>.npz`, with the tag from the task file name without `params_` and `.yaml`.

| Key | Content |
|---|---|
| `evolution` | complex64 [B, nz, n_modes_save]: projections of the field on the first `n_modes_save` eigenmodes at each output point. |
| `z_coords` | Output positions (µm): z = 0, every `output_every_um`, and L. With B1-FG, exactly these values. |
| `P_field` | float64 [B, nz]: the power on the grid at each output point (W). |
| `seed`, `fiber` | The seed and the fiber name. |
| `launch_*` | Launch record (kind, guided indices, Löwdin coefficients and matrix, raw coefficients, fundamental fraction). |
| `disorder_sigma_core`, `disorder_annulus_max`, `disorder_knot_z_um` | Disorder log, only for a fiber with an `Rc` key. |
| `params` | The task parameters (JSON). |
| `meta` | JSON with versions, the source text and sha256 of each module (keys `source_<module>`, `sha256_<module>`), the command line and the key `solver_impl`. |
| `psi_final` | complex64 final field, only with `save_psi_final: true`. |

The module names in `meta` are `run_3m` (the driver), `solver`, `model2d` and `fibers`, and `solver_fg` for a B1-FG run. The original project used the names `gp_solver_fast_v2` and `gp_solver` for the two solver modules. The arrays do not depend on these names.

## Inputs

- The mode files `nlse2d/fibers/wu-grin-squeezed/eigenmodes1064_200_res512.npy` (839 MB, complex128 [200, 512, 512]) and `eigenvalues1064_200_res512.npy` (not shipped). `nlse2d/make_modes.py` computes them with `scipy.sparse.linalg.eigsh`. `docs/REPRODUCE.md` gives the md5 values and the limits of a regeneration.
- The fiber bundles `nlse2d/fibers/fiber_<fiber>_M<M>.npz` (shipped): Löwdin matrix, propagation constants and overlap tensor of the first 15 guided modes. The `shell` launch with `launch_M: 15` and the launch diagnostics read them.
- The task file. `nlse2d/params_template.yaml` lists every key with its unit.

## Step method B1-FG (opt-in, `nlse2d/solver_fg.py`)

The release has a second step method: the fourth-order force-gradient (FG) step B1-FG. It is scheme 4A of Chin, the step of the 3+1D solver. The default stays the Strang step of `nlse2d/solver.py` at dz = 5 µm. A task file selects B1-FG with the key `step_method: B1-FG` and the step h with `step_um`.

### Algorithm

With P(s) = exp(-i V s), D(s) = F^-1 exp(-i k_perp^2 s / (2 k0 n0)) F and K(s) = exp(+i k0 n2 |psi|^2 s), one step of length h is

psi_(i+1) = K(h/2) P(h/6) D(h/2) P~(2h/3) D(h/2) P(h/6) K(h/2) psi_i.

- V = k0 (n0^2 - n^2) / (2 n0) + k0 dn is the full potential, with the disorder dn of the current block.
- P~ has the phase (2h/3) V + u G, with u = -(h^3/72) / (k0 n0) and G = |grad V|^2. G comes from second-order central differences of V on the grid.
- The Kerr factors are outside the linear part. The linear part has an error of fourth order in h.
- The solver carries phi = P(h/6) K(h/2) psi. Then one step has two FFT pairs, one elementwise pass between them (a Triton kernel) and the Triton tail of `nlse2d/solver.py` at the end. The tail multiplies by exp(-i (h/3) V) M_abs and by the Kerr phase of length h.
- At the start of a new disorder block, the solver rebuilds V, G and all phase maps and corrects phi once. At an output z, it removes the carry phase and returns the physical field at exactly that z.

### Boundary: the absorbing layer

B1-FG has no one-pixel zero at the grid edge. An absorbing layer acts once per step instead. It multiplies the field by exp(-h a(x, y)), with a(x, y) = a_max max((d_x / w)^2, (d_y / w)^2). d_x and d_y are the depths into the layer. The only accepted values are the tested ones, w = 40 µm and a_max = 5e-3 per µm. The layer removes the power fraction 1 - exp(-2 h a) per step, so its loss per µm does not depend on h. The run script writes the absorbed power into `P_field`, as for the Strang step.

The reason for the layer: the power that the one-pixel zero removes depends on the step length. Thus a comparison of two steps would measure the boundary and not the step. The layer removes less than 1e-8 of any guided mode over 3 m. On four production tasks, the mode-group powers with and without the layer agree within the statistical error.

### Disorder and steps

- dz and `disorder_update_steps` of the task file set the disorder block, of length `disorder_update_steps` dz (250 µm in the tests). h must divide this block. The solver evaluates the disorder only at the block starts.
- The solver builds the disorder object of solver D at the same point of the run as the Strang solver. Thus the same seed gives the same disorder maps for both methods.
- h must also divide L and `output_every_um`. `disorder_off_um` must be a multiple of h. At that z the solver switches the disorder off.
- `L_pert` is not used. `disorder_type` must be `none` or `bandlimited`.
- The run script raises a `ValueError` for these inputs: another absorbing layer, `disorder_ramp_um`, the disorder types `random` and `linear`, and complex64. It also refuses a variant other than `fused_compile`, the disorder log of a fiber with an `Rc` key, and a device that is not CUDA. A step that does not divide the lengths above also gives a `ValueError`.

### How to run it

Add these keys to a task file (example: `nlse2d/params_example_fg_10kW.yaml`):

```yaml
step_method: B1-FG
step_um: 10.0
absorber_width_um: 40.0
absorber_strength: 5.0e-3
```

Then run `python nlse2d/run.py --params <yaml> --out <dir> --round <R> --seed <S>` as before. The round file has the same keys as a Strang round file. Its `z_coords` are exactly 0, every `output_every_um` and L. The key `params` holds `step_method` and `step_um`. The key `meta` holds `step_method`, `step_um`, the record `solver_fg` (step, block, switch-off step, number of disorder maps) and the source and sha256 of `solver_fg.py`.

Choose the step from the power and the quantity that you need (`README.md`, section "Which solver should you use?"):

- Single trajectories at 10 to 75 kW: 10 µm. B1-FG at 10 µm held I <= 2.1e-4 to 3 m on three tasks without disorder. No Strang step that we tested held I <= 1e-3 to 3 m.
- Single trajectories at 90 to 300 kW: 2.5 µm (5 µm is enough at 150 kW). At these powers, a change of 1e-8 grows by a factor of 220 to 490 from 2 m to 3 m. Thus single trajectories beyond about 1 m are not reliable results.
- Mode-group statistics at 10 to 300 kW: 5 µm. It changes the mean power of the highest guided group by 1.2 % from 2 m to 3 m. B1-FG at 10 µm changes it by 9.8 %, which is more than the 6.8 % of the Strang step at 5 µm.
- One B1-FG step takes about 1.97 times as long as one Strang step. Thus B1-FG at 10 µm costs about the same per meter as the Strang step at 5 µm.
- For another power, length or disorder, run `reproduce/accuracy_2d.py` with your step against B1-FG at 1.25 µm first.

### Tests

- Convergence: with the layer, B1-FG at 1.25 µm converged on four production tasks with 50 trajectories each, up to 1.1 to 3 m. The measured order against 2.5 µm is 2.0 to 2.1. These fields are the reference psi_ref of the accuracy numbers.
- Accuracy at 90 to 300 kW: B1-FG at 2.5 µm held I <= 1e-3 for each trajectory up to 3 m on three of the four tasks. B1-FG at 5 µm held this limit to 3 m on the 150 kW task. The Strang step at 2.5 µm failed there after 0.3 m.
- Accuracy at 10, 30 and 75 kW: these tasks use the launch of the 300 kW task and no disorder. B1-FG at 10 µm held I <= 2.1e-4 to 3 m, and B1-FG at 25 µm held to 1.4 m. The Strang step at 1.25 µm held to 1.2 m.
- Statistics: B1-FG at 25 µm lowers the mean power of the highest guided group by 33 % to 41 %. This is 7 to 31 standard errors of the mean (SEM). Thus 25 µm is too long for statistics.
- Release checks: `reproduce/bitwise_fg_2d.py` shows that `solver_fg.py` is bitwise equal to the original code of these tests. `reproduce/accuracy_2d.py` repeats the published values of the 10 kW test at 0.1 m. `docs/VALIDATION.md` section 7 gives the results.

## Limits

- The bit equality holds on an NVIDIA H200 with driver 580.178.04, torch 2.10.0+cu128 and Triton 3.6.0. The solver prints a warning at import in another environment. On another GPU type, run `reproduce/bitwise_2d.py` before production runs.
- The solver has the step error of the reference step at dz = 5 µm. It does not make the physics more accurate.
