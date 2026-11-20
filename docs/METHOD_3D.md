# Method of the 3+1D solver

This document describes the model and the step algorithm of the (x, y, t) solver in `nlse3d/`. The solver integrates the nonlinear Schrodinger equation (NLSE) of a multimode graded-index (GRIN) fiber with full chromatic dispersion. The code docstrings of `nlse3d/lib/model3d.py` and `nlse3d/solver.py` give the same content with more detail.

## Units and grid

- Length: µm. Time: ps. Power: W. Energy: W ps. Angular frequency: rad/ps.
- The field psi[t, x, y] has the unit sqrt(W)/µm. Thus dx dy Σ_xy |psi|^2 is the power P(t) of one time bin, and N = dt dx dy Σ |psi|^2 is the energy.
- The transverse grid has 256 x 256 points. It is the central crop [128:384] of a 512 x 512 grid over 300 µm, so dx = dy = 300/511 µm.
- The time grid is t_j = (j - nt/2) dt. The task file sets nt and dt (for example nt 10240 and dt 8 fs).
- The carrier wavelength is λ0 = 1.064 µm. The fiber profile `wu-grin-squeezed` is in `nlse3d/lib/fibers.py`.

## Model

The fast Fourier transform (FFT) along t gives the offset Ω_k. The optical frequency of bin k is ω_k = ω0 - Ω_k. Each function of ω is evaluated at ω_k:

- kw_k = ω_k / c, the vacuum wavenumber.
- n_mat(ω) = n0 + n_SiO2(ω) - n_SiO2(ω0), with the Sellmeier index of fused silica (Malitson 1965) and n0 = 1.472.
- k(ω) = n_mat(ω) ω / c.
- V(x, y) = (n0^2 - n(x, y)^2) / (2 n0), the dimensionless GRIN potential.
- b_k = k(ω_k) - k_ref - k1_ref (ω_k - ω0), the dispersion term in the frame of the fundamental mode.

Bin k of the linear part obeys dψ/dz = -i H_k ψ with H_k = k_perp^2 / (2 k(ω_k)) + kw_k (V + dn) - b_k. The Kerr term adds the phase k0 n2 |ψ|^2 per µm in the time domain, with n2 = 3.2e-20 m^2/W. The disorder dn(x, y, z) is a random index map (section "Disorder").

The mode file `modes256_<fiber>.npz` holds the guided modes of the 256 x 256 grid, their propagation constants, k_ref, k1_ref and the overlap tensor of the first 15 modes. `nlse3d/modes/make_modes.py` makes it (section "Inputs").

## Reference step (Strang, solver of `lib/model3d.py`)

One step of length dz acts on the carried field φ = K(dz/2) ψ, the field advanced by half a Kerr step:

1. FFT along t.
2. Potential half step: multiply by exp(-i kw_k (V + dn) dz/2). The spectral absorber acts in the same pass.
3. 2D FFT in (x, y). Linear step: multiply by exp(+i [b_k - k_perp^2 / (2 k(ω_k))] dz). Inverse 2D FFT.
4. Potential half step as in item 2.
5. Inverse FFT along t.
6. Kerr phase and boundary mask: φ ← M exp(+i k0 n2 |φ|^2 dz) φ.

The physical field at a save point is ψ = exp(-i k0 n2 |φ|^2 dz/2) φ. The original production runs used this step at dz = 5 µm.

## Fast passes (solvers F1 and F2)

- F1 (`lib/kernels.py`, class `FastSolver3D`) keeps the step above. Triton kernels do each elementwise pass in one read and one write of the field. The FFT scale 1/n goes into the next pass as its first multiplication. F1 gives the same bits as the reference step.
- F2 (`lib/passes.py`, class `FastSolver3DTL`) also changes the memory layout of the field inside the two potential passes. Each FFT then gets its fastest layout. The FFT plans differ from those of the reference, so F2 agrees with the reference to round-off only.

## Step of THE solver: B1-FG

`nlse3d/solver.py` (class `ComposedSolver3D`, alias `NLSESolver3D`) uses the F2 passes with a different splitting of one step of length h. K is the Kerr phase, P the potential phase and D the diffraction (linear) phase. The scheme B1-FG is scheme 4A of S. A. Chin, Phys. Lett. A 226, 344 (1997), with the Kerr phase outside:

K(h/2) P(h/6) D(h/2) P~(2h/3) D(h/2) P(h/6) K(h/2)

- P~ is the force-gradient (FG) pass. Its phase is kw_k (2h/3) (V + dn) + u_k G with u_k = -(h^3/72) kw_k^2 / k(ω_k) and G = |∇(V + dn)|^2.
- G uses second-order central differences on the 256 x 256 grid. The solver computes G again at each new disorder map.
- Adjacent Kerr factors of two steps merge into one pass. A step has 6 FFTs, against 4 for the Strang step.
- `nlse3d/run.py` uses h = 25 µm. The method costs 1.5 Strang steps per step and needs 5 times fewer steps, so it costs 0.30 of the Strang step at 5 µm per meter.
- The solver also has the schemes S2 (Strang), B1-Y (Yoshida triple jump), B1-H (harmonic-oscillator-exact Strang step) and B1-HY (the Yoshida triple jump of B1-H). These schemes are for tests only.

Why B1-FG: inside the core, V is a parabola, and the light behaves as a harmonic oscillator (HO). The Strang step makes the spacing of the mode groups wrong by the relative amount (Ω dz)^2 / 24, with Ω = 5.65e-3 per µm. Over 3 m this gives a phase error of about 0.56 rad per mode order at dz = 5 µm. The fourth-order step removes most of this error.

## Disorder

- The disorder is the band-limited random field of the 2D solver D (`lib/model2d.py`, class `_DisorderField`) on the 512 x 512 grid, cropped to 256 x 256. The same map acts on every time bin.
- Task keys: `disorder_type` (bandlimited), `disorder_rms`, `disorder_lperp_um`, `disorder_lz_um`.
- The solver makes a new map at each block start z_b = j x 250 µm. With dz = 25 µm, set `disorder_update_steps: 10`. `nlse3d/run.py` refuses other values.
- The draws use the global torch generator of the GPU with `torch.manual_seed(seed)` before the first draw. A checkpoint stores the generator state and the two map knots, so a resume continues bit for bit.
- The seeded draw of 262 144 values differs between GPU types. On an RTX 5000 Ada, A40 or L40S, a given seed gives another disorder realization than on an H200. The H100 and the B200 give the H200 maps.

## Absorbers

- Spatial absorber: the quadratic ramp a(x, y) = strength (d/w)^2 in the outer `absorber_width_um` of the window, times a one-pixel zero ring at the edge. B1-FG applies exp(-h a) once per step of 25 µm, in the boundary Kerr pass.
- Spectral absorber (keys `spectral_absorber_THz` f_a and `spectral_absorber_strength`): a_k = strength ((|Δf_k| - f_a)/(f_edge - f_a))^2 for |Δf_k| > f_a, with f_edge = 1/(2 dt). B1-FG applies exp(-h a_k) once per step, in the first potential pass.
- The energy that each absorber removes is summed. Thus N + `energy_absorbed` + `energy_absorbed_spectral` = N0.
- With h = 25 µm, the absorbers act 5 times less often than at 5 µm. On task T3 to 3 m, the spatial absorber of B1-FG at 25 µm removed 2.1e-5 of N, against 5.1e-6 at 5 µm.

## Launch, noise and seeds

- Launch: a Gaussian of width `sigma` at `off_axis`, projected on the Löwdin guided modes, with random phases (numpy `RandomState(seed)`) for the modes above the fundamental. The coefficients are scaled to `peak_power`. The temporal envelope is exp(-2 ln 2 t^2 / τ^2) (intensity full width at half maximum (FWHM) τ = `tau_fwhm_ps`), or 1 for `pulse: cw`.
- Noise: `seed_noise_photons` photons per guided mode and frequency bin, from numpy `default_rng([seed, 7])`.
- One task key `seed` sets the launch phases, the disorder and the noise.

## Output file `<out>/run_<tag>.npz`

The tag is the task file name without `.yaml` and without the prefix `params3d_` or `params_`. The driver writes the file at each checkpoint and at the end.

| Key | Content |
|---|---|
| `z` | Save positions (µm): z = 0, every `output_every_um`, and the last step. |
| `c_guided` | Guided-mode coefficients for each time bin, [nz, nt, M_g]. |
| `energy`, `energy_guided`, `energy_15` | N of the field, of the guided modes and of the first 15 modes (W ps). |
| `energy_absorbed`, `energy_absorbed_spectral` | Energy removed by the spatial and the spectral absorber (W ps). |
| `H`, `H_kin`, `H_pot`, `H_disp`, `U`, `M`, `M_scale` | Hamiltonian and its parts, and the frequency moment. |
| `P15_t`, `Hl15_t`, `U15_t`, `cw15_power` | Power, linear energy and Kerr energy of the first 15 modes against t, and their power spectra. |
| `spectrum` | Σ_xy of the power spectrum of the field, [nz, nt]. |
| `side_x`, `side_y` | Time-integrated intensity on the two lines through the center. |
| `edge_t`, `edge_w`, `edgepsd_t`, `edgepsd_w` | Energy fractions in the outer 10 % of the time and frequency windows (edge rule). |
| `xy_maps`, `xy_maps_z` | Σ_t |ψ|^2 maps at `xy_maps_at_um`. |
| `t`, `Omega`, `freq_THz`, `lambda_um` | Time and frequency grids. |
| `launch_c`, `launch_modal_fraction` | Launch coefficients. |
| `params`, `seeds_json`, `status`, `z_end` | Task parameters (JSON), seeds, run status, last z. |
| `meta` | JSON with versions, source code hashes and texts, GPU, and the key `bfast` (scheme, dz, coefficient table, md5 of the solver files). |

`<out>/run_<tag>.solver.json` repeats the key `bfast` of `meta`.

## Checkpoint format `<out>/ckpt_<tag>.pt`

A torch file with the carried field under the key `phi_composed` (complex128 [nt, nx, ny]), the step, the disorder state (map knots, knot index, generator state), the absorbed-energy sums, the task parameters, `scheme`, `composed_dz`, `table_sha` and `runner`. The key `phi` is absent on purpose: a Strang driver cannot load a B1-FG field. `--resume` continues bit for bit. `--resume --L <um>` extends a finished run.

## Edge rule

At each save point the driver computes the energy fraction in the outer 10 % of the time window and of the frequency window. If one fraction exceeds `edge_stop_fraction`, the run writes its checkpoint and stops with exit status 3.

## Inputs

- The mode file `nlse3d/data/modes256_wu-grin-squeezed.npz` (97 MB, not shipped). Make it with `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed` (5 to 25 minutes on a central processing unit (CPU) with `--device cpu`). `nlse3d/data/modes256_wu-grin-squeezed_summary.npz` holds all keys except the mode arrays, for a check.
- The task file. `nlse3d/params_template.yaml` lists every key with its unit.

## Limits

- The accuracy of B1-FG at 25 µm is measured for the 35 kW task to 3 m and for the 70 kW task to 10 cm (`docs/VALIDATION.md`). For another power, length or grid, check against B1-FG at 5 µm first (`reproduce/accuracy_3d.py`). At high power B1-FG can lose its advantage over the Strang step, as in the 2+1D tests at 150 and 300 kW (`README.md`, section "Which solver should you use?").
- The driver accepts only xy_res 256, λ0 = 1.064 µm, a guided launch and a peak power up to 100 kW.
- complex128 only. A float64-capable GPU is necessary. At nt 10240 the step needs 54 GB to 70 GB of GPU memory.
