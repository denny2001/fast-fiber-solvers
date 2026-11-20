"""[common/gp_solver.py = 0.1bench_solver/gp_solver_fast.py (Phase 1, exact fused step) plus output_step_indices / output_z_coords from Phase 3; merged 2026-09-16]
Accelerated split-step solver for the 3 m thermalization runs (Phase 1 of 2026-09-16-try-3m).

Same public function name and positional signature as ``common/gp_solver_2025_baseline.py``:

    split_step_pert_to_mode_torch(psi, x, y, dz, nr, k0, n0, n2, L, output_every, eps,
                                  index_point_every_steps, skip_first=0, device=None,
                                  eigenmodes=None, disorder_type=None, max_delta_n=1e-3,
                                  dtype=torch.cdouble, variant="fused", return_power=False,
                                  progress=True)

with three extra keyword arguments: ``dtype`` (torch.cdouble or torch.cfloat; the real dtype
follows), ``variant`` ("baseline" | "fused" | "fused_compile") and ``return_power`` (when True a
third return value ``P_field`` [B, nz] = dx dy sum_xy |psi|^2 at every output point is returned).

------------------------------------------------------------------------------------------------
Why the fused step is algebraically identical to the baseline step
------------------------------------------------------------------------------------------------

Write one baseline step as a product of operators acting on the field on the transverse grid.  For
step i let

    U_i = exp(-i (V + dn_i) dz / 2)      the half potential step (GRIN potential V plus the disorder
                                        index map dn_i of the current disorder block); a pure phase,
                                        so |U_i psi| = |psi| pixel by pixel,
    D   = F^-1 exp(-i k_perp^2 dz / (2 k0 n0)) F     the full diffraction step,
    K(a) = exp(+i k0 n2 a dz)            the Kerr phase, a function of the pixel intensity a only,
    M   = the absorbing boundary, a diagonal operator that is 0 on the boundary pixels and 1 elsewhere.

The baseline step is

    psi_{i+1} = M K(|psi|^2) U_i D U_i psi_i ,

where the intensity fed to K is the intensity after the second half potential step.  Put
chi = D U_i psi_i.  Because U_i is a pure phase, |U_i chi| = |chi| pixel by pixel, so K takes the
same argument whether it is evaluated before or after U_i; and K, M and U_i are all diagonal in the
pixel basis, so they commute with one another.  Therefore

    psi_{i+1} = M K(|chi|^2) U_i chi = U_i M K(|chi|^2) chi .

Now carry the shifted state phi_i = U_i psi_i, i.e. the field advanced by half a potential step.
Then chi = D phi_i, and

    U_i psi_{i+1} = U_i^2 M K(|chi|^2) chi = (U_i^2 M) K(|D phi_i|^2) D phi_i .

If step i+1 belongs to the same disorder block, U_{i+1} = U_i and the left-hand side is exactly
phi_{i+1}.  One fused step is therefore

    chi  = ifft2(diffraction_exp * fft2(phi))
    phi <- chi * (potential_exp_full * mask) * exp(i k0 n2 |chi|^2 dz)

with potential_exp_full = potential_exp^2, one elementwise pass over the field instead of the
baseline's four (two half potential steps, the Kerr multiply and the boundary assignment).

Two bookkeeping rules make this exact rather than approximate.

1. Disorder redraw.  The baseline redraws the disorder at the START of a step, at every i with
   i % index_point_every_steps == 0.  At such a step (i > 0) the carried state is U_{i-1} psi_i but
   the step needs U_i psi_i, so the fused loop multiplies once by U_i conj(U_{i-1}) before the
   diffraction.  This costs one extra pass every index_point_every_steps steps (200 in production).
2. Output and final state.  The carried state after step i is U_i psi_{i+1}, not psi_{i+1}.  At every
   output point and at the end of the propagation a copy is multiplied by conj(U_i), the inverse of
   the half step currently folded in, including the current disorder phase.  The projected
   coefficients and psi_final are therefore the baseline's, up to floating-point rounding.

The mask is applied as a multiplication by a 0/1 tensor instead of the baseline's boolean masked
assignment ``psi[boundary] = 0``; the result is bit-identical (0.0 times a finite number is 0.0) and
it avoids a boolean index tensor of the size of the field.  Because the mask is idempotent
(mask^2 = mask), folding it into potential_exp_full is equivalent to applying it after the Kerr step.
The initial half step before the loop uses the unmasked potential_exp, exactly as the baseline, which
applies no mask before the first diffraction.

------------------------------------------------------------------------------------------------
Deliberate deviations from the baseline (both are no-ops at dtype=torch.cdouble)
------------------------------------------------------------------------------------------------

* The disorder index map is always drawn in float64 (the baseline drew it with
  ``torch.rand_like(psi.real)``, whose dtype follows the field).  At complex128 this is the identical
  random stream; at complex64 it keeps the disorder realization identical to the double-precision run
  with the same seed, which is what makes the single-precision accuracy comparison meaningful.
* All constant phase factors (diffraction, GRIN potential, disorder filter) are built in float64 and
  cast to the working dtype afterwards, so reduced precision costs precision in the field, not in the
  operator.

Variant "baseline" reproduces the 2025 code path operation by operation and exists only as the
reference for the accuracy test.  Variant "fused_compile" keeps the two FFTs eager and wraps the
elementwise tail of the fused step in torch.compile; the tail is written on the real view of the
field because torch.inductor emits no code for complex operators, so a complex-valued compiled
region would fall back to eager kernels.  If the compiled call raises, a warning is printed and the
eager fused tail is used for the rest of the propagation.

Checked on CPU against ``common/gp_solver_2025_baseline.py`` over 613 steps with the disorder on and
off: every variant at complex128 reproduces the modal coefficients to 1.1e-15 relative and the final
field to 7.4e-15 relative.  Run ``python gp_solver_fast.py`` for the built-in self-test.

------------------------------------------------------------------------------------------------
Disorder models (stage 2, 2026-09-17; PLAN_LEVEL_0 section 7)
------------------------------------------------------------------------------------------------

The disorder is an index perturbation dn(x, y, z) added to the fiber's own index inside the
potential step.  In every model the half-step phase is the same function of dn as for the 2025
``random`` model,

    phase_half = -1j (dz / 2) k0 dn(x, y, z),

so one full step multiplies the field by exp(-i k0 dn dz).  Five values of ``disorder_type`` exist.

``None``            no disorder.
``'random'``        the 2025 model: uniform noise of amplitude ``max_delta_n``, low-pass filtered at
                    k0 sqrt(2 n0 max_delta_n), redrawn every ``index_point_every_steps`` steps and
                    piecewise constant in z.  Unchanged, bit for bit.
``'linear_bending'``, ``'quadratic_bending'``   the 2025 bending models, unchanged.
``'linear'``        a random transverse gradient, dn(x, y, z) = g_x(z) x + g_y(z) y.
``'bandlimited'``   a random field with limited transverse and longitudinal wavenumbers.

Both new models are parameterized by an rms amplitude ``disorder_rms``, a longitudinal correlation
length ``disorder_lz_um`` and (for ``bandlimited``) a transverse correlation length
``disorder_lperp_um``; the potential exponential is recomputed every ``disorder_update_steps`` steps
instead of every ``index_point_every_steps`` steps.  ``R0_um`` is the fiber's core radius, used for
the amplitude normalization of both models.

*linear.*  Per trajectory, (g_x, g_y) are independent zero-mean Gaussians of standard deviation
sigma_g.  On the circle r = R0 the perturbation is dn = R0 (g_x cos t + g_y sin t), whose mean square
over the angle t is R0^2 (g_x^2 + g_y^2) / 2, and whose expectation over the draw is therefore
R0^2 sigma_g^2.  Setting that equal to ``disorder_rms``^2 gives

    sigma_g = disorder_rms / R0            (the extra factor asked for by the specification is 1),

i.e. the rms of dn at r = R0, over the angle and over the ensemble of tilts, is exactly
``disorder_rms``.  A new pair (g_x, g_y) is drawn at every knot z_j = j ``disorder_lz_um``, and dn is
linear in z between consecutive knots, so the tilt is a piecewise-linear band-limited random walk.

*bandlimited.*  Per trajectory and per knot, complex white noise on the transverse grid is
transformed, multiplied by the sharp mask |k_perp| <= 2 pi / ``disorder_lperp_um``, transformed back,
and its real part is kept; the map is then scaled so that its rms over the core pixels (r < R0) is
exactly ``disorder_rms`` (each trajectory and each knot is normalized separately).  The mask depends
on |k| only and the transverse grid pairs every k with -k, so taking the real part does not add
power outside the cutoff.  Knots are spaced ``disorder_lz_um`` / 2 in z and dn is linear in z between
the two neighboring knots, which limits the longitudinal wavenumber content to about
2 pi / ``disorder_lz_um``.  ``disorder_lz_um = inf`` (or the string ``'static'``) means one map per
trajectory for the whole propagation.  Only the two maps that bracket the current z are held on the
device; the next one is drawn when a segment ends, so the memory does not grow with the fiber length.

*Interaction with the half-step-ahead state.*  The fused variant carries phi_i = U_i psi_i, the field
advanced by half a potential step, exactly as with the 2025 disorder.  The potential used for the
step from z_i to z_{i+1} is evaluated at z_i and held for ``disorder_update_steps`` steps, so dn is
piecewise constant in z within an update block and the model's z dependence enters through the value
of the interpolation at the first step of each block.  At an update the loop multiplies once by
U_new conj(U_old), and at every output point and at the end it multiplies a copy by conj(U_current),
which is the half step of the *current* (interpolated) disorder, so the recorded coefficients are the
baseline's for the same piecewise-constant potential sequence.  The ``baseline`` variant applies the
same sequence of potentials in the unfused order, so the two agree to rounding for every model.

``disorder_rms = 0`` is treated as no disorder at all, including the update cadence, so that such a run
is bit for bit the ``disorder_type=None`` run.

All disorder draws use the torch generator on the compute device, as the 2025 model does, and all
disorder arithmetic is float64 whatever the field's working dtype.

*Disorder log (2026-09-28).*  With ``disorder_log`` (a dict) and ``disorder_log_Rc_um`` the solver
records, for every knot of a 'linear' or 'bandlimited' field in the order the knots are drawn and for
every trajectory, sigma_core = the rms of dn over r < Rc after the mean over r < Rc is subtracted, and
the largest dn in the annulus Rc < r < Rc + ``disorder_log_annulus_um`` minus that mean.  The log only
reads the maps: no random number is drawn and no arithmetic of the propagation changes.

*Disorder switched off at z_off (2026-10-04; ../2026-10-04-coherence-agreement/PLAN_LEVEL_1.md section 1).*  With
``disorder_off_um`` = z_off (um, default None = never) every step whose start z_i = i dz satisfies z_i >= z_off uses the
disorder-free potential exponential, the tensor that ``disorder_type=None`` uses (exp of the GRIN phase plus the same
[1, 1, 1] zero phase), and no further disorder random number is drawn. Let i_off be the first such step
(``disorder_off_step``). Steps 0 .. i_off - 1 are exactly those of the run without the option, so every output at
z <= i_off dz is bit for bit the full-disorder one. At step i_off (> 0) the fused loop removes the current half step and
applies the disorder-free one as two separate multiplications, psi <- U_free (psi conj(U_old)), whatever the
``disorder_update_steps`` cadence: psi conj(U_old) is bit for bit the field psi_{i_off} that an output would record, and
U_free psi_{i_off} is the first operation of a disorder-free run launched with that field. From there on the potential
is rebuilt at the disorder-free cadence counted from i_off, i.e. at every i > i_off with (i - i_off) %
``index_point_every_steps`` == 0, so that the rest of the propagation is bit for bit a ``disorder_type=None`` run of
length L - i_off dz started from psi_{i_off}. With i_off = 0 the whole run is the ``disorder_type=None`` run (the
disorder object is not even built), and with i_off >= N_steps (z_off >= L) the code path is the one without the option.
The ``baseline`` variant switches at the same step (it carries no shifted state).

*Disorder ramped down between z1 and z2 (2026-10-06; ../2026-10-04-coherence-agreement/PLAN_LEVEL_0.md "Ramp test").*
With ``disorder_ramp_um`` = [z1, z2] (um, finite, 0 <= z1 <= z2; default None = no ramp; mutually exclusive with
``disorder_off_um``) let i1 and i2 be the first steps whose start z_i = i dz satisfies z_i >= z1 and z_i >= z2
(``disorder_ramp_steps``, the rule of ``disorder_off_step`` applied to each end). Steps 0 .. i1 - 1 are exactly those of
the run without the option. For i1 <= i < i2 the disorder of the step is a dn instead of dn, with

    a = (z2 - z_b) / (z2 - z1),

where dn is the disorder that the full-disorder run uses at step i and z_b = b dz is the start of the step b at which
the potential exponential in use was (re)built; the factor multiplies dn before the phase and the exponential are formed
(for the 2025 models, whose draw returns the phase -1j (dz/2) k0 dn directly, it multiplies that phase, which is the
same real scaling). The exponential is rebuilt on the model's own cadence (``disorder_update_steps`` or
``index_point_every_steps``), where dn is drawn exactly as in the full-disorder run, and additionally at step i1, where
the dn held for the current block is reused and only a changes; no random number is drawn there, so the random stream
of the ramped run is that of the full-disorder run step for step up to i2. From step i2 on, z2 plays the role of z_off:
the rest of the run is the disorder-free run started from psi_{i2}, with no further draw. With i1 = i2 (z1 = z2, or both
inside one step) no step is ramped and the run is bit for bit the ``disorder_off_um`` = z2 run.

------------------------------------------------------------------------------------------------
Absorbing layer (2026-09-28; 2026-09-27-few-mode-thermal/PLAN_LEVEL_1.md section 1.5)
------------------------------------------------------------------------------------------------

With ``absorber_width_um`` = w > 0 the boundary mask M of the fused step is replaced by

    M_abs(x, y) = M(x, y) exp(-dz a(x, y)),   a(x, y) = absorber_strength max((d_x/w)^2, (d_y/w)^2),

where d_x is the depth into the layer at the nearer x edge, d_x = max(0, w - (x - x_0), w - (x_end - x)),
and likewise d_y; a is zero outside the outer w of the window and equals ``absorber_strength`` (1/um,
a rate on the field amplitude) at the edge pixels.  The one-pixel zero of M stays.  M_abs is real and
diagonal, so it commutes with the other diagonal factors, and it is folded into pot_full once per step
exactly where M is; it is not folded into potential_exp, because the loop removes the half step with
potential_exp.conj(), which is the inverse of potential_exp only while that is a pure phase.  The
attenuation is therefore applied once per step and is not undone at the output points: the recorded
coefficients and P_field are those of a field that has passed the layer.  The ``baseline`` variant has
its own boundary assignment and raises an error when an absorber is requested.  With w = 0 (the default)
none of this code runs and the step is bit for bit the one without the option.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it


REAL_OF = {torch.complex128: torch.float64, torch.complex64: torch.float32}
# Test hook (2026-10-06, ../2026-10-04-coherence-agreement/0.4ramp_regression): when set to a callable, every rebuild of
# the potential exponential calls it with keywords step, redraw, held (the unscaled disorder of the block), factor (the
# ramp factor or None) and dphase (the disorder phase used). It reads only; None (the default) in every production run.
_DISORDER_PHASE_HOOK = None
VARIANTS = ("baseline", "fused", "fused_compile")
NEW_DISORDER = ("linear", "bandlimited")          # the stage-2 models, which use disorder_rms and disorder_update_steps
DISORDER_TYPES = (None, "random", "linear_bending", "quadratic_bending") + NEW_DISORDER


def absorber_profile(x, y, width_um, strength):
    """a(x, y) = strength max((d_x/w)^2, (d_y/w)^2) in float64 on the grid x (axis 0) by y (axis 1).

    d_x = max(0, w - (x - x[0]), w - (x[-1] - x)) is the depth into the layer at the nearer x edge (0 outside the
    outer w of the window, w at the edge pixel), likewise d_y. `strength` is the peak rate in 1/um on the field
    amplitude; one step of length dz multiplies the field by exp(-dz a).
    """
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    w = float(width_um)
    zero = torch.zeros((), dtype=torch.float64, device=x.device)
    dxl = torch.maximum(torch.maximum(w - (x - x[0]), w - (x[-1] - x)), zero)
    dyl = torch.maximum(torch.maximum(w - (y - y[0]), w - (y[-1] - y)), zero)
    ux = (dxl / w) ** 2
    uy = (dyl / w) ** 2
    return float(strength) * torch.maximum(ux[:, None], uy[None, :])


def potential_term(k0, n0, nr, dz):
    """Half-step GRIN potential phase, identical to the 2025 baseline (mod 2 pi for precision)."""
    V = k0 / (2 * n0) * (n0 ** 2 - nr ** 2)
    return -1j * ((V * dz / 2) % (2 * torch.pi))


def _disorder_phase(disorder_type, batch, ny, nx, xy_mesh, kx, ky, coef, k0, dz, max_delta_n,
                    disorder_filter, device):
    """Complex phase (already multiplied by -1j) of the disorder for one block, in complex128."""
    if disorder_type is None:
        return torch.zeros(1, 1, 1, dtype=torch.complex128, device=device)
    if disorder_type == 'random':
        dev = (torch.rand(batch, ny, nx, dtype=torch.float64, device=device) * 2 - 1) * max_delta_n
        dev = torch.fft.ifft2(torch.fft.fft2(dev, dim=(-2, -1)) * disorder_filter, dim=(-2, -1)).real
        return -1j * (dz / 2 * k0) * dev
    if disorder_type == 'linear_bending':
        return -1j * (coef * torch.sum(
            torch.rand(batch, 2, 1, 1, dtype=torch.float64, device=device) * xy_mesh, dim=1))
    if disorder_type == 'quadratic_bending':
        k_xx = torch.rand(batch, 1, 1, dtype=torch.float64, device=device)
        k_yy = torch.rand(batch, 1, 1, dtype=torch.float64, device=device)
        k_xy = torch.rand(batch, 1, 1, dtype=torch.float64, device=device)
        quad = coef * (k_xx * xy_mesh[0] ** 2 + k_yy * xy_mesh[1] ** 2
                       + 2 * k_xy * xy_mesh[0] * xy_mesh[1])
        return -1j * (coef * torch.sum(
            torch.rand(batch, 2, 1, 1, dtype=torch.float64, device=device) * xy_mesh, dim=1) + quad)
    raise ValueError(f"unknown disorder_type {disorder_type!r}")


def parse_lz(disorder_lz_um):
    """Longitudinal correlation length in um; None, 'static', 'inf' and non-positive values all mean infinite."""
    if disorder_lz_um is None:
        return math.inf
    if isinstance(disorder_lz_um, str):
        s = disorder_lz_um.strip().lower()
        if s in ("static", "inf", "infinity", "none", ""):
            return math.inf
        disorder_lz_um = float(s)
    v = float(disorder_lz_um)
    return v if (math.isfinite(v) and v > 0.0) else math.inf


class _DisorderField:
    """z-dependent index perturbation dn(x, y, z) in float64 for disorder_type 'linear' and 'bandlimited'.

    The field is piecewise linear in z between knots spaced `knot_dz` (disorder_lz_um for 'linear', half of it for
    'bandlimited', as specified in the module docstring); `dn(z)` returns the interpolation at z, and only the two
    knots bracketing the current z are kept on the device. Knots are drawn in increasing order, so the random stream
    is a deterministic function of the seed and of the sequence of z values at which the field is asked for.
    """

    def __init__(self, disorder_type, batch, x, y, kx, ky, disorder_rms, disorder_lperp_um, disorder_lz_um,
                 R0_um, device, log_Rc_um=None, log_annulus_um=10.0):
        if disorder_type not in NEW_DISORDER:
            raise ValueError(f"_DisorderField does not handle disorder_type {disorder_type!r}")
        if disorder_rms is None:
            raise ValueError(f"disorder_type {disorder_type!r} requires disorder_rms")
        self.kind = disorder_type
        self.batch = int(batch)
        self.device = device
        self.rms = float(disorder_rms)
        self.R0 = float(R0_um)
        lz = parse_lz(disorder_lz_um)
        self.static = not math.isfinite(lz)
        self.knot_dz = math.inf if self.static else (lz if disorder_type == "linear" else 0.5 * lz)
        self.x = x.to(device=device, dtype=torch.float64)
        self.y = y.to(device=device, dtype=torch.float64)
        self.ny, self.nx = self.x.numel(), self.y.numel()

        if disorder_type == "linear":
            self.X = self.x[:, None]
            self.Y = self.y[None, :]
            self.sigma_g = self.rms / self.R0        # see the module docstring for the derivation
        else:
            if disorder_lperp_um is None:
                raise ValueError("disorder_type 'bandlimited' requires disorder_lperp_um")
            self.lperp = float(disorder_lperp_um)
            k2 = kx ** 2 + ky ** 2
            self.mask_k = (k2 <= (2 * math.pi / self.lperp) ** 2).to(torch.float64)
            r2 = self.x[:, None] ** 2 + self.y[None, :] ** 2
            self.core = (r2 < self.R0 ** 2)
            self.n_core = int(self.core.sum().item())
            if self.n_core == 0:
                raise ValueError("no grid pixel inside r < R0_um; check R0_um and the grid")

        # optional log of every knot (read-only: no random numbers, no change to the maps)
        self.log = None
        if log_Rc_um is not None:
            rr = self.x[:, None] ** 2 + self.y[None, :] ** 2
            Rc = float(log_Rc_um)
            self.log_core = rr < Rc ** 2
            self.log_ann = (rr > Rc ** 2) & (rr < (Rc + float(log_annulus_um)) ** 2)
            self.log = {"sigma_core": [], "annulus_max": [], "knot_z_um": []}
            self.n_drawn = 0

        # disorder_rms = 0 is exactly "no disorder": the phase is then the same zero tensor that disorder_type None
        # produces, of the same shape, so that the propagation is bit for bit the disorder-free one.
        self.zero = (self.rms == 0.0)
        self.j = 0                                   # index of the knot held in _cur
        self._cur = None if self.zero else self._draw()
        self._next = None if (self.static or self.zero) else self._draw()

    # -------------------------------------------------------------------------------------- one knot
    def _draw(self):
        if self.kind == "linear":
            g = torch.randn(self.batch, 2, dtype=torch.float64, device=self.device) * self.sigma_g
            if self.log is not None:
                self._record(g)
            return g
        w = (torch.randn(self.batch, self.ny, self.nx, dtype=torch.float64, device=self.device)
             + 1j * torch.randn(self.batch, self.ny, self.nx, dtype=torch.float64, device=self.device))
        m = torch.fft.ifft2(torch.fft.fft2(w, dim=(-2, -1)) * self.mask_k, dim=(-2, -1)).real
        rms_core = m[:, self.core].square().mean(dim=-1).sqrt()
        out = m * (self.rms / rms_core)[:, None, None]
        if self.log is not None:
            self._record(out)
        return out

    def _record(self, knot):
        """Append sigma_core and the annulus maximum of this knot (per trajectory) to the log."""
        dn = self._field(knot)
        core = dn[:, self.log_core]
        mean_c = core.mean(dim=-1)
        self.log["sigma_core"].append((core - mean_c[:, None]).square().mean(dim=-1).sqrt().cpu().numpy())
        ann = dn[:, self.log_ann]
        self.log["annulus_max"].append((ann.amax(dim=-1) - mean_c).cpu().numpy() if ann.shape[-1] else
                                       np.full(self.batch, np.nan))
        self.log["knot_z_um"].append(0.0 if self.static else self.n_drawn * self.knot_dz)
        self.n_drawn += 1

    def _field(self, knot):
        if self.kind == "linear":
            return knot[:, 0, None, None] * self.X + knot[:, 1, None, None] * self.Y
        return knot

    # -------------------------------------------------------------------------------------- the field at z
    def dn(self, z):
        """Index perturbation [B, ny, nx] (float64) at propagation distance z (um); [1, 1, 1] zeros when rms = 0."""
        if self.zero:
            return torch.zeros(1, 1, 1, dtype=torch.float64, device=self.device)
        if self.static:
            return self._field(self._cur)
        u = float(z) / self.knot_dz
        j = int(math.floor(u))
        while self.j < j:                            # advance one knot at a time, so the draw order is fixed
            self._cur = self._next
            self._next = self._draw()
            self.j += 1
        frac = u - j
        if self.kind == "linear":
            return self._field(self._cur * (1.0 - frac) + self._next * frac)
        return self._cur * (1.0 - frac) + self._next * frac


def disorder_off_step(disorder_off_um, dz, N_steps):
    """First step i whose start z_i = i dz satisfies z_i >= disorder_off_um, capped at N_steps (= never switched off).

    None (the default) and any z_off >= N_steps dz give N_steps. The comparison is the floating-point one, i * dz >=
    z_off, so that a z_off on the step grid (1.0e6 um at dz = 5 um -> i = 200000) switches exactly at that step.
    """
    if disorder_off_um is None:
        return int(N_steps)
    z_off = float(disorder_off_um)
    if math.isnan(z_off) or z_off < 0.0:
        raise ValueError(f"disorder_off_um must be None or a number >= 0, got {disorder_off_um!r}")
    if not math.isfinite(z_off) or z_off >= N_steps * dz:
        return int(N_steps)
    i = max(0, int(math.ceil(z_off / dz)))
    while i > 0 and (i - 1) * dz >= z_off:      # guard the division's rounding in both directions
        i -= 1
    while i * dz < z_off:
        i += 1
    return min(i, int(N_steps))


def disorder_ramp_steps(disorder_ramp_um, dz, N_steps):
    """(i1, i2) = the first steps whose start z_i = i dz satisfies z_i >= z1 and z_i >= z2, for disorder_ramp_um = [z1, z2].

    Each end follows ``disorder_off_step`` (capped at N_steps). None (the default) gives (N_steps, N_steps), i.e. no
    ramp and no switch-off. Raises ValueError unless the value is a pair of finite numbers with 0 <= z1 <= z2.
    """
    if disorder_ramp_um is None:
        return int(N_steps), int(N_steps)
    try:
        z1, z2 = (float(v) for v in disorder_ramp_um)
    except (TypeError, ValueError):
        raise ValueError(f"disorder_ramp_um must be None or a pair [z1, z2] of numbers, got {disorder_ramp_um!r}")
    if not (0.0 <= z1 <= z2 < math.inf):                     # also rejects NaN and an infinite z2
        raise ValueError(f"disorder_ramp_um = [z1, z2] needs finite 0 <= z1 <= z2, got {disorder_ramp_um!r}")
    return disorder_off_step(z1, dz, N_steps), disorder_off_step(z2, dz, N_steps)


def _tail_eager(psi, pot_full, kerr_coef):
    """psi <- psi * pot_full * exp(i kerr_coef |psi|^2), in place, complex arithmetic (eager mode)."""
    ph = psi.real.square()
    ph.add_(psi.imag.square())
    ph.mul_(kerr_coef)
    psi.mul_(pot_full)
    psi.mul_(torch.exp(torch.mul(ph, 1j)))
    return psi


def _tail_real(psi, pot_full, kerr_coef):
    """Same operation written on the real view of the field.

    torch.inductor emits no code for complex operators ("Torchinductor does not support code
    generation for complex operators"), so the compiled variant expresses the elementwise tail with
    real tensors: one fused kernel that reads the field and the precomputed factor once each and
    writes the field once.
    """
    a = torch.view_as_real(psi)
    b = torch.view_as_real(pot_full)
    ar, ai = a[..., 0], a[..., 1]
    br, bi = b[..., 0], b[..., 1]
    ph = (ar * ar + ai * ai) * kerr_coef
    c, s = torch.cos(ph), torch.sin(ph)
    mr = br * c - bi * s          # pot_full * Kerr phase
    mi = br * s + bi * c
    return torch.view_as_complex(torch.stack((ar * mr - ai * mi, ar * mi + ai * mr), dim=-1))


def split_step_pert_to_mode_torch(psi, x, y, dz, nr, k0, n0, n2, L, output_every, eps,
                                  index_point_every_steps, skip_first=0, device=None,
                                  eigenmodes=None, disorder_type=None, max_delta_n=1e-3,
                                  dtype=torch.cdouble, variant="fused", return_power=False,
                                  progress=True, disorder_rms=None, disorder_lperp_um=None,
                                  disorder_lz_um=None, disorder_update_steps=10, R0_um=25.0,
                                  absorber_width_um=0.0, absorber_strength=None, disorder_log=None,
                                  disorder_log_Rc_um=None, disorder_log_annulus_um=10.0, disorder_off_um=None,
                                  disorder_ramp_um=None):
    """Propagate a batch of fields and project on ``eigenmodes`` at every output point.

    Returns ``(evolution [B, nz, M], psi_final [B, ny, nx])`` and, if ``return_power``,
    additionally ``P_field [B, nz]``.

    ``disorder_rms``, ``disorder_lperp_um``, ``disorder_lz_um``, ``disorder_update_steps`` and ``R0_um``
    are used only by the stage-2 disorder models ``'linear'`` and ``'bandlimited'`` (module docstring).
    ``disorder_off_um`` (um, None = never) switches any disorder model off from the first step that starts at
    z >= disorder_off_um on (module docstring, "Disorder switched off at z_off").
    ``disorder_ramp_um`` = [z1, z2] (um, finite, 0 <= z1 <= z2; None = no ramp) scales any disorder model by
    (z2 - z)/(z2 - z1) between z1 and z2 and switches it off from z2 on (module docstring, "Disorder ramped down between
    z1 and z2"); it cannot be combined with ``disorder_off_um``.

    ``absorber_width_um`` > 0 switches on the absorbing layer with peak rate ``absorber_strength`` (1/um),
    fused variants only (module docstring). ``disorder_log``, a dict, is filled with the per-knot arrays
    ``sigma_core`` and ``annulus_max`` [B, n_knots], ``knot_z_um`` [n_knots] and ``definition`` when
    ``disorder_log_Rc_um`` is given and the disorder is 'linear' or 'bandlimited'.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if disorder_type not in DISORDER_TYPES:
        raise ValueError(f"disorder_type must be one of {DISORDER_TYPES}, got {disorder_type!r}")
    if dtype not in REAL_OF:
        raise ValueError("dtype must be torch.cdouble (complex128) or torch.cfloat (complex64)")
    real_dtype = REAL_OF[dtype]
    use_absorber = absorber_width_um is not None and float(absorber_width_um) > 0.0
    if use_absorber:
        if variant == "baseline":
            raise ValueError("the absorbing layer is implemented in the fused variants only; the 'baseline' variant "
                             "keeps the 2025 boundary assignment psi[boundary] = 0")
        if absorber_strength is None or not float(absorber_strength) > 0.0:
            raise ValueError(f"absorber_width_um = {absorber_width_um} needs a positive absorber_strength, "
                             f"got {absorber_strength!r}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available() else "cpu")

    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    dx = (x[1] - x[0]).item()
    dy = (y[1] - y[0]).item()

    N_steps = int(L / dz)
    batch, ny, nx = psi.shape
    # 2026-10-04: first disorder-free step (N_steps = never); i_off = 0 is the disorder-free run from the start
    # 2026-10-06: with a ramp [z1, z2], i_ramp is its first step and z2 plays the role of z_off (i_ramp = i_off = no ramp)
    if disorder_ramp_um is not None and disorder_off_um is not None:
        raise ValueError("disorder_ramp_um and disorder_off_um are mutually exclusive; the ramp [z1, z2] already "
                         "switches the disorder off at z2")
    if disorder_ramp_um is not None:
        i_ramp, i_off = disorder_ramp_steps(disorder_ramp_um, dz, N_steps)
        ramp_z1, ramp_z2 = (float(v) for v in disorder_ramp_um)
    else:
        i_off = disorder_off_step(disorder_off_um, dz, N_steps)
        i_ramp = i_off
        ramp_z1 = ramp_z2 = None
    if i_off == 0:
        disorder_type = None

    # ---- constants, built in float64 and cast afterwards -------------------------------------
    kx = torch.fft.fftfreq(ny, d=dx, dtype=torch.float64) * 2 * np.pi
    ky = torch.fft.fftfreq(nx, d=dy, dtype=torch.float64) * 2 * np.pi
    kx, ky = torch.meshgrid(kx, ky, indexing='ij')
    kx, ky = kx.to(device), ky.to(device)
    k2 = kx ** 2 + ky ** 2

    diffraction_exp = torch.exp(-1j * (k2 * dz / (2 * k0 * n0))).to(dtype)
    coef = torch.tensor(dz / 2 * k0 * eps, device=device, dtype=torch.float64)
    potential_phase = potential_term(k0, n0, torch.as_tensor(nr, dtype=torch.float64), dz).to(device)
    xy_mesh = torch.stack(torch.meshgrid(x.to(device), y.to(device), indexing="ij"), 0)

    if disorder_type == 'random':
        cutoff = k0 * (2 * n0 * max_delta_n) ** 0.5
        disorder_filter = torch.exp(-k2 / cutoff ** 2)
    else:
        disorder_filter = None
    del k2

    # Stage-2 disorder: its own field object and its own update period; every other type keeps the 2025 behavior.
    if disorder_type in NEW_DISORDER:
        log_kw = {} if (disorder_log is None or disorder_log_Rc_um is None) else dict(
            log_Rc_um=float(disorder_log_Rc_um), log_annulus_um=float(disorder_log_annulus_um))
        dfield = _DisorderField(disorder_type, batch, x, y, kx, ky, disorder_rms, disorder_lperp_um,
                                disorder_lz_um, R0_um, device, **log_kw)
        update_every = int(disorder_update_steps)
        if update_every < 1:
            raise ValueError(f"disorder_update_steps must be >= 1, got {disorder_update_steps!r}")
        if dfield.zero:
            # disorder_rms = 0 is no disorder at all: keep the disorder-free update cadence as well as the zero
            # phase, so that the propagation is bit for bit the disorder_type=None one (the potential is rebuilt to
            # the same value at the same steps, and the fused loop's U_new conj(U_old) correction is applied at the
            # same steps, which is what makes the rounding identical).
            update_every = int(index_point_every_steps)
        disorder_coef = -1j * (dz / 2 * k0)
    else:
        dfield = None
        update_every = int(index_point_every_steps)

    edge = 0.5
    boundary = ((abs(xy_mesh[0] - x[0].item()) < edge) + (abs(xy_mesh[0] - x[-1].item()) < edge)
                + (abs(xy_mesh[1] - y[0].item()) < edge) + (abs(xy_mesh[1] - y[-1].item()) < edge))
    mask = (~boundary).to(real_dtype)
    if use_absorber:
        # the attenuation of the layer, once per step, folded into the same mask (module docstring)
        a_abs = absorber_profile(x.to(device), y.to(device), float(absorber_width_um), float(absorber_strength))
        mask = ((~boundary).to(torch.float64) * torch.exp(-dz * a_abs)).to(real_dtype)
        del a_abs

    def finish_log():
        """Fill the caller's disorder_log dict from the field object's per-knot lists."""
        if disorder_log is None:
            return
        lg = getattr(dfield, "log", None) if dfield is not None else None
        n = 0 if lg is None else len(lg["sigma_core"])
        disorder_log["sigma_core"] = (np.stack(lg["sigma_core"], axis=1) if n else np.zeros((batch, 0)))
        disorder_log["annulus_max"] = (np.stack(lg["annulus_max"], axis=1) if n else np.zeros((batch, 0)))
        disorder_log["knot_z_um"] = np.asarray(lg["knot_z_um"] if n else [], dtype=np.float64)
        disorder_log["definition"] = (
            "per trajectory and disorder knot (in draw order): sigma_core = rms of dn over r < Rc after subtracting "
            "its mean over r < Rc; annulus_max = max of dn over Rc < r < Rc + %g um minus that mean; Rc = %s um"
            % (float(disorder_log_annulus_um), disorder_log_Rc_um))

    if eigenmodes is None:
        raise ValueError("eigenmodes is required by split_step_pert_to_mode_torch")
    eigenmodes = eigenmodes.to(device, dtype=dtype)
    emodes_conj = eigenmodes.conj()
    sqrt_dxdy = (dx * dy) ** 0.5
    kerr_coef = float(k0 * n2 * dz)

    psi = psi.to(device=device, dtype=dtype)

    evolution_weight = [(sqrt_dxdy * torch.einsum('mxy,bxy->bm', emodes_conj, psi)).cpu()]
    power = [(dx * dy * psi.real.square().add_(psi.imag.square()).sum(dim=(-2, -1))).cpu()] \
        if return_power else None

    free_every = int(index_point_every_steps)      # the disorder-free rebuild cadence, used from i_off on

    def update_due(i):
        """True when the potential is rebuilt at the start of step i (i > 0 is checked by the caller).

        Before i_off the cadence of the disorder model; from i_off on that of a disorder-free run started at step i_off,
        so that with i_off = N_steps (the default) this is the pre-2026-10-04 test i % update_every == 0.
        """
        if i < i_off:
            return i % update_every == 0
        return (i - i_off) % free_every == 0

    held = [None]          # the unscaled disorder of the current block: dn (stage-2 models) or the phase (2025 models)

    def draw_potential_exp(step=0, redraw=True):
        """Full-grid half-step potential exponential for the block starting at step `step` (z = step dz).

        redraw=False (only at the first ramp step i_ramp when it is off the rebuild cadence) reuses the disorder held
        for the current block and draws no random number; i_ramp <= step < i_off scales it by the ramp factor.
        """
        factor = None
        if step >= i_off:
            # disorder switched off: the disorder_type=None tensor, and no random number is drawn
            dphase = _disorder_phase(None, batch, ny, nx, xy_mesh, kx, ky, coef, k0, dz, max_delta_n,
                                     disorder_filter, device)
        elif dfield is not None:
            if dfield.zero:
                dphase = torch.zeros(1, 1, 1, dtype=torch.complex128, device=device)
            else:
                if redraw:
                    held[0] = dfield.dn(step * dz)
                if step < i_ramp:
                    dphase = disorder_coef * held[0]
                else:
                    factor = (ramp_z2 - step * dz) / (ramp_z2 - ramp_z1)
                    dphase = disorder_coef * (factor * held[0])
        else:
            if redraw:
                held[0] = _disorder_phase(disorder_type, batch, ny, nx, xy_mesh, kx, ky, coef, k0, dz,
                                          max_delta_n, disorder_filter, device)
            if step < i_ramp:
                dphase = held[0]
            else:
                factor = (ramp_z2 - step * dz) / (ramp_z2 - ramp_z1)
                dphase = factor * held[0]
        if _DISORDER_PHASE_HOOK is not None:          # test hook (0.4ramp_regression); None in every run
            _DISORDER_PHASE_HOOK(step=step, redraw=redraw, held=held[0], factor=factor, dphase=dphase)
        return torch.exp(potential_phase + dphase).to(dtype)

    def record(field):
        evolution_weight.append((sqrt_dxdy * torch.einsum('mxy,bxy->bm', emodes_conj, field)).cpu())
        if return_power:
            power.append((dx * dy * field.real.square().add_(field.imag.square())
                          .sum(dim=(-2, -1))).cpu())

    desc = f"split-step [{variant}/{str(dtype).split('.')[-1]}] on {device}"
    iterator = tqdm(range(N_steps), desc=desc, mininterval=2.0) if progress else range(N_steps)

    # ---------------------------------------------------------------------------------------
    if variant == "baseline":
        boundary_b = boundary[None, :].expand(batch, -1, -1)
        potential_exp = None
        for i in iterator:
            if i == i_off or update_due(i):
                potential_exp = draw_potential_exp(i)
            elif i == i_ramp:
                # first ramp step off the cadence: the held disorder times the ramp factor, no random number drawn
                potential_exp = draw_potential_exp(i, redraw=False)
            psi = potential_exp * psi
            psi = torch.fft.ifft2(diffraction_exp * torch.fft.fft2(psi))
            psi = potential_exp * psi
            psi = torch.exp(1j * k0 * n2 * torch.abs(psi) ** 2 * dz) * psi
            psi[boundary_b] = 0
            if i >= skip_first and (i % output_every == 0 or i == N_steps - 1):
                record(psi)
        finish_log()
        out = (torch.stack(evolution_weight, dim=1), psi)
        return out + (torch.stack(power, dim=1),) if return_power else out

    # ---------------------------------------------------------------------------------------
    tail_fn = _tail_eager
    if variant == "fused_compile":
        try:
            tail_fn = torch.compile(_tail_real, dynamic=False)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"torch.compile unavailable ({exc}); falling back to the eager fused step")
            print(f"WARNING: torch.compile unavailable ({exc}); using the eager fused step",
                  flush=True)
            tail_fn = _tail_eager

    potential_exp = draw_potential_exp(0)
    pot_full = potential_exp * potential_exp * mask
    psi = potential_exp * psi                      # phi_0 = U_0 psi_0, unmasked as in the baseline
    tail_checked = variant != "fused_compile"

    for i in iterator:
        if i == i_off and i > 0:
            # disorder switched off (module docstring): psi_{i_off} = phi conj(U_old) exactly as an output records it,
            # then phi = U_free psi_{i_off} exactly as a disorder-free run launched with psi_{i_off} starts
            psi = psi * potential_exp.conj()
            potential_exp = draw_potential_exp(i)
            psi = potential_exp * psi
            pot_full = potential_exp * potential_exp * mask
        elif i > 0 and (update_due(i) or i == i_ramp):
            # a rebuild on the cadence (a new draw), or the first ramp step i_ramp off the cadence (the held disorder
            # times the ramp factor, no draw); i_ramp = i_off without a ramp, so the second test is then never true here
            old_conj = potential_exp.conj()
            potential_exp = draw_potential_exp(i, redraw=update_due(i))
            psi = psi * (potential_exp * old_conj)
            pot_full = potential_exp * potential_exp * mask
            del old_conj
        psi_k = torch.fft.fft2(psi)
        psi_k.mul_(diffraction_exp)
        psi = torch.fft.ifft2(psi_k)
        del psi_k
        if tail_checked:
            psi = tail_fn(psi, pot_full, kerr_coef)
        else:
            try:
                psi = tail_fn(psi, pot_full, kerr_coef)
            except Exception as exc:  # pragma: no cover
                print(f"WARNING: the torch.compile'd step failed ({type(exc).__name__}: {exc}); "
                      f"falling back to the eager fused step", flush=True)
                tail_fn = _tail_eager
                psi = tail_fn(psi, pot_full, kerr_coef)
            tail_checked = True
        if i >= skip_first and (i % output_every == 0 or i == N_steps - 1):
            record(psi * potential_exp.conj())

    psi = psi * potential_exp.conj()
    finish_log()
    out = (torch.stack(evolution_weight, dim=1), psi)
    return out + (torch.stack(power, dim=1),) if return_power else out


# =================================================================================================
def output_step_indices(L, dz, output_every, skip_first=0):
    """Step indices i at which the solver appends an output (the initial z = 0 point is not in this list)."""
    N_steps = int(L / dz)
    return [i for i in range(N_steps) if i >= skip_first and (i % output_every == 0 or i == N_steps - 1)]


def output_z_coords(L, dz, output_every, skip_first=0):
    """Saved positions in um matching `evolution`: 0 for the launch, then (i + 1) dz for every output step i."""
    idx = np.asarray(output_step_indices(L, dz, output_every, skip_first), dtype=np.int64)
    return np.concatenate([[0.0], (idx + 1) * float(dz)])


def _selftest():
    """Small CPU check that variant='fused' reproduces variant='baseline' step by step."""
    torch.manual_seed(0)
    ny = nx = 48
    Lxy = 60.0
    x = torch.linspace(-Lxy / 2, Lxy / 2, ny, dtype=torch.float64)
    y = torch.linspace(-Lxy / 2, Lxy / 2, nx, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    n0, k0, n2, dz = 1.472, 2 * np.pi / 1.064, 3.2e-8, 5.0
    nr = torch.sqrt(torch.clamp(n0 ** 2 - 2 * n0 * n0 * 0.0103 * (X ** 2 + Y ** 2) / 25.0 ** 2,
                                min=(n0 * (1 - 0.0103)) ** 2))
    M, B = 6, 3
    g = torch.exp(-(X ** 2 + Y ** 2) / 50.0)
    modes = torch.randn(M, ny, nx, dtype=torch.complex128) * g
    modes = modes / modes.reshape(M, -1).norm(dim=1)[:, None, None]
    psi0 = torch.randn(B, ny, nx, dtype=torch.complex128) * g * 30.0

    steps = 613           # not a multiple of the redraw period, so the redraw path is exercised
    kw = dict(eigenmodes=modes, disorder_type='random', max_delta_n=1e-4, device=torch.device('cpu'),
              progress=False, return_power=True)
    res = {}
    for variant in ("baseline", "fused"):
        torch.manual_seed(7)
        res[variant] = split_step_pert_to_mode_torch(
            psi0.clone(), x, y, dz, nr, k0, n0, n2, steps * dz, 100, 1e-7, 200,
            variant=variant, dtype=torch.cdouble, **kw)
    (eb, pb, wb), (ef, pf, wf) = res["baseline"], res["fused"]
    rel_c = (eb - ef).abs().max().item() / eb.abs().max().item()
    rel_p = (pb - pf).abs().max().item() / pb.abs().max().item()
    rel_w = (wb - wf).abs().max().item() / wb.abs().max().item()
    print(f"selftest ({steps} steps, {B}x{ny}x{nx}, complex128, disorder on)")
    print(f"  max rel |c_fused - c_baseline|     = {rel_c:.3e}")
    print(f"  max rel |psi_fused - psi_baseline| = {rel_p:.3e}")
    print(f"  max rel |P_fused - P_baseline|     = {rel_w:.3e}")
    ok = rel_c < 1e-11 and rel_p < 1e-11 and rel_w < 1e-11
    print("  VERDICT:", "PASS" if ok else "FAIL")
    return ok


def _small_problem(ny=48, nx=48, Lxy=60.0, M=6, B=3, width=50.0, seed=0):
    """Grid, index profile, modes and launch of the small CPU problem the self-tests use."""
    torch.manual_seed(seed)
    x = torch.linspace(-Lxy / 2, Lxy / 2, ny, dtype=torch.float64)
    y = torch.linspace(-Lxy / 2, Lxy / 2, nx, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    n0, k0, n2, dz = 1.472, 2 * np.pi / 1.064, 3.2e-8, 5.0
    nr = torch.sqrt(torch.clamp(n0 ** 2 - 2 * n0 * n0 * 0.0103 * (X ** 2 + Y ** 2) / 25.0 ** 2,
                                min=(n0 * (1 - 0.0103)) ** 2))
    g = torch.exp(-(X ** 2 + Y ** 2) / width)
    modes = torch.randn(M, ny, nx, dtype=torch.complex128) * g
    modes = modes / modes.reshape(M, -1).norm(dim=1)[:, None, None]
    psi0 = torch.randn(B, ny, nx, dtype=torch.complex128) * g * 30.0
    return dict(x=x, y=y, nr=nr, modes=modes, psi0=psi0, n0=n0, k0=k0, n2=n2, dz=dz, ny=ny, nx=nx, B=B)


def _selftest_disorder():
    """Unit checks (a) to (e) of the stage-2 disorder models, on the CPU, on a small grid."""
    p = _small_problem()
    x, y, dz, k0 = p["x"], p["y"], p["dz"], p["k0"]
    cpu = torch.device("cpu")
    kx = torch.fft.fftfreq(p["ny"], d=(x[1] - x[0]).item(), dtype=torch.float64) * 2 * np.pi
    ky = torch.fft.fftfreq(p["nx"], d=(y[1] - y[0]).item(), dtype=torch.float64) * 2 * np.pi
    kx2, ky2 = torch.meshgrid(kx, ky, indexing='ij')
    R0 = 25.0
    base = dict(eigenmodes=p["modes"], device=cpu, progress=False, return_power=True, variant="fused")
    print("\ndisorder self-test (CPU, 48x48 grid, complex128)")
    ok = True

    # --- (a) huge lperp + static: the map is uniform, and the run is the disorder-free run times a global phase ----
    steps_a, rms_a = 200, 1e-3
    torch.manual_seed(11)
    df = _DisorderField("bandlimited", p["B"], x, y, kx2, ky2, rms_a, 1e9, "static", R0, cpu)
    dn0 = df.dn(0.0)
    unif = ((dn0.amax(dim=(-2, -1)) - dn0.amin(dim=(-2, -1))) / dn0.abs().amax(dim=(-2, -1))).max().item()
    torch.manual_seed(11)
    ea, _, _ = split_step_pert_to_mode_torch(
        p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps_a * dz, 20, 1e-7, 200,
        disorder_type="bandlimited", disorder_rms=rms_a, disorder_lperp_um=1e9, disorder_lz_um="static",
        disorder_update_steps=10, R0_um=R0, **base)
    torch.manual_seed(11)
    e0, _, _ = split_step_pert_to_mode_torch(
        p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps_a * dz, 20, 1e-7, 200,
        disorder_type=None, **base)
    zc = torch.as_tensor(output_z_coords(steps_a * dz, dz, 20), dtype=torch.float64)
    phase = torch.exp(-1j * k0 * dn0[:, 0, 0][:, None, None] * zc[None, :, None])
    rel_a = ((ea - e0 * phase).abs().max() / ea.abs().max()).item()
    print(f"  (a) uniform map: max spatial spread / |dn| = {unif:.2e}; "
          f"run vs constant-index-offset run, max rel = {rel_a:.2e}")
    ok &= unif < 1e-12 and rel_a < 1e-12

    # --- (b) rms normalization over the core, and (c) no power outside the transverse cutoff --------------------
    torch.manual_seed(12)
    df_b = _DisorderField("bandlimited", p["B"], x, y, kx2, ky2, 1e-3, 30.0, 1e4, R0, cpu)
    dn_b = df_b.dn(0.0)
    rms_meas = dn_b[:, df_b.core].square().mean(dim=-1).sqrt()
    rel_b = (rms_meas / 1e-3 - 1).abs().max().item()
    print(f"  (b) rms over the core r < R0 vs disorder_rms: max rel deviation = {rel_b:.2e}")
    ok &= rel_b < 1e-10

    spec = torch.fft.fft2(dn_b, dim=(-2, -1)).abs()
    out = (spec * (1 - df_b.mask_k)).max().item() / spec.max().item()
    print(f"  (c) transverse spectrum outside |k| <= 2 pi / lperp, relative to the peak = {out:.2e}")
    ok &= out < 1e-12

    # --- (d) 'linear' with disorder_rms = 0 is bit for bit the disorder-free run -------------------------------
    steps_d = 137
    torch.manual_seed(13)
    ed, psid, wd = split_step_pert_to_mode_torch(
        p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps_d * dz, 20, 1e-7, 200,
        disorder_type="linear", disorder_rms=0.0, disorder_lz_um=1000.0, disorder_update_steps=10,
        R0_um=R0, **base)
    torch.manual_seed(13)
    en, psin, wn = split_step_pert_to_mode_torch(
        p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps_d * dz, 20, 1e-7, 200,
        disorder_type=None, **base)
    same = bool(torch.equal(ed, en) and torch.equal(psid, psin) and torch.equal(wd, wn))
    print(f"  (d) linear with disorder_rms = 0 vs disorder None: bit identical = {same}")
    ok &= same

    # --- (e) the field power is conserved with the disorder on and n2 = 0 --------------------------------------
    # The field is the fundamental mode of the parabolic profile, w0 = sqrt(R0 / (k0 n0 sqrt(2 Delta))), so that it is
    # guided and its amplitude at the window edge is negligible: the absorbing boundary then removes nothing
    # measurable and the only question is whether the disordered step is unitary. The window is widened to 120 um for
    # this check, because the light that the band-limited disorder scatters out of the mode travels transversely by
    # about k_cutoff / (k0 n0) = 0.024 rad, i.e. 24 um over the 1 mm of this test, and reaches the boundary of a
    # narrower window: the same run gives 1.6e-12 on a 60 um window, 1.5e-12 on 80 um and 1.7e-14 on 120 um, i.e. the
    # residue on the narrow windows is absorbed light and not a loss of unitarity.
    steps_e = 200
    q = _small_problem(ny=96, nx=96, Lxy=120.0)
    xe, ye = q["x"], q["y"]
    w0 = math.sqrt(R0 / (k0 * p["n0"] * math.sqrt(2 * 0.0103)))
    XE, YE = torch.meshgrid(xe, ye, indexing='ij')
    psi_tight = torch.exp(-(XE ** 2 + YE ** 2) / (2 * w0 ** 2)).to(torch.complex128)[None].repeat(2, 1, 1)
    for kind, kw in (("bandlimited", dict(disorder_rms=1e-3, disorder_lperp_um=30.0, disorder_lz_um=1e4)),
                     ("linear", dict(disorder_rms=1e-3, disorder_lz_um=1e4)),
                     (None, dict())):
        torch.manual_seed(14)
        _, _, w = split_step_pert_to_mode_torch(
            psi_tight.clone(), xe, ye, dz, q["nr"], k0, q["n0"], 0.0, steps_e * dz, 50, 1e-7, 200,
            disorder_type=kind, disorder_update_steps=10, R0_um=R0,
            eigenmodes=q["modes"], device=cpu, progress=False, return_power=True, variant="fused", **kw)
        drift = (w / w[:, :1] - 1).abs().max().item()
        print(f"  (e) {str(kind):11s}: n2 = 0, {steps_e} steps, max |P(z)/P(0) - 1| = {drift:.2e}")
        ok &= drift < 1e-12

    # --- consistency of the baseline and fused variants under the new disorder ---------------------------------
    for kind, kw in (("bandlimited", dict(disorder_rms=1e-3, disorder_lperp_um=30.0, disorder_lz_um=2000.0)),
                     ("linear", dict(disorder_rms=1e-3, disorder_lz_um=2000.0))):
        res = {}
        for variant in ("baseline", "fused"):
            torch.manual_seed(15)
            res[variant] = split_step_pert_to_mode_torch(
                p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], 613 * dz, 100, 1e-7, 200,
                disorder_type=kind, disorder_update_steps=10, R0_um=R0, eigenmodes=p["modes"], device=cpu,
                progress=False, return_power=True, variant=variant, **kw)
        rel = ((res["baseline"][0] - res["fused"][0]).abs().max()
               / res["baseline"][0].abs().max()).item()
        print(f"  (f) {kind:11s}: fused vs baseline over 613 steps, max rel |c| difference = {rel:.2e}")
        ok &= rel < 1e-11

    print("  VERDICT:", "PASS" if ok else "FAIL")
    return ok


def _selftest_absorber():
    """Unit checks (g) of the absorbing layer and (h) of the disorder log, on the CPU, on small grids."""
    p = _small_problem()
    x, y, dz, k0 = p["x"], p["y"], p["dz"], p["k0"]
    cpu = torch.device("cpu")
    base = dict(eigenmodes=p["modes"], device=cpu, progress=False, return_power=True)
    print("\nabsorber and disorder-log self-test (CPU, complex128)")
    ok = True

    # --- (g1) absorber_width_um = 0 passed explicitly is bit for bit the call without it -------------------------
    steps = 137
    torch.manual_seed(21)
    r0 = split_step_pert_to_mode_torch(p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps * dz, 20,
                                       1e-7, 200, disorder_type="random", max_delta_n=1e-4, variant="fused", **base)
    torch.manual_seed(21)
    r1 = split_step_pert_to_mode_torch(p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], steps * dz, 20,
                                       1e-7, 200, disorder_type="random", max_delta_n=1e-4, variant="fused",
                                       absorber_width_um=0.0, absorber_strength=None, **base)
    same = all(torch.equal(u, v) for u, v in zip(r0, r1))
    print(f"  (g1) absorber_width_um = 0 vs no absorber argument: bit identical = {same}")
    ok &= same

    # --- (g2) the baseline variant refuses an absorber ----------------------------------------------------------
    try:
        split_step_pert_to_mode_torch(p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], 2 * dz, 1, 1e-7,
                                      200, variant="baseline", absorber_width_um=5.0, absorber_strength=1e-3, **base)
        raised = False
    except ValueError:
        raised = True
    print(f"  (g2) baseline variant with an absorber raises ValueError = {raised}")
    ok &= raised

    # --- (g3) the profile: zero inside, strength at the edge pixel, quadratic in depth ---------------------------
    xg = torch.linspace(-150, 150, 512, dtype=torch.float64)
    a = absorber_profile(xg, xg, 65.0, 2.5e-3)
    inner = (xg.abs() < 150 - 65 - 1e-9)
    z_in = float(a[inner][:, inner].abs().max())
    edge = float(a[0, 256]); corner = float(a[0, 0])
    d = 65.0 - (xg[5] - xg[0]).item()
    quad = abs(float(a[5, 256]) - 2.5e-3 * (d / 65.0) ** 2)
    print(f"  (g3) profile: max inside |x|, |y| < 85 um = {z_in:.1e}, edge pixel {edge:.3e}, corner {corner:.3e}, "
          f"quadratic law error {quad:.1e}")
    ok &= z_in == 0.0 and abs(edge - 2.5e-3) < 1e-18 and abs(corner - 2.5e-3) < 1e-18 and quad < 1e-18

    # --- (g4) a guided field far from the layer keeps its power; a tilted packet is removed ---------------------
    q = _small_problem(ny=96, nx=96, Lxy=120.0)
    xe, ye = q["x"], q["y"]
    w0 = math.sqrt(25.0 / (k0 * p["n0"] * math.sqrt(2 * 0.0103)))
    XE, YE = torch.meshgrid(xe, ye, indexing='ij')
    psi_tight = torch.exp(-(XE ** 2 + YE ** 2) / (2 * w0 ** 2)).to(torch.complex128)[None]
    _, _, w = split_step_pert_to_mode_torch(psi_tight.clone(), xe, ye, dz, q["nr"], k0, q["n0"], 0.0, 200 * dz, 50,
                                            1e-7, 200, eigenmodes=q["modes"], device=cpu, progress=False,
                                            return_power=True, variant="fused", absorber_width_um=20.0,
                                            absorber_strength=5e-3)
    drift = (w / w[:, :1] - 1).abs().max().item()
    nr_flat = torch.full_like(q["nr"], q["n0"])
    tilt = torch.exp(-((XE + 20) ** 2 + YE ** 2) / (2 * 8.0 ** 2) + 1j * k0 * q["n0"] * 0.05 * XE).to(torch.complex128)
    _, _, wt = split_step_pert_to_mode_torch(tilt[None].clone(), xe, ye, dz, nr_flat, k0, q["n0"], 0.0, 600 * dz, 600,
                                             1e-7, 200, eigenmodes=q["modes"], device=cpu, progress=False,
                                             return_power=True, variant="fused", absorber_width_um=20.0,
                                             absorber_strength=2e-2)
    left = (wt[:, -1] / wt[:, 0]).max().item()
    print(f"  (g4) guided Gaussian, 200 steps, 20 um layer: max |P(z)/P(0) - 1| = {drift:.2e}; packet at 0.05 rad "
          f"toward the layer, power left after 3 mm = {left:.2e} (a sanity check only; the angle test of "
          f"2026-09-27-few-mode-thermal/0.2regression is the quantitative one)")
    ok &= drift < 1e-12 and left < 0.1

    # --- (h) the disorder log reads the maps without changing the run --------------------------------------------
    kw = dict(disorder_type="bandlimited", disorder_rms=1e-3, disorder_lperp_um=30.0, disorder_lz_um=200.0,
              disorder_update_steps=10, R0_um=25.0, variant="fused", **base)
    torch.manual_seed(22)
    ra = split_step_pert_to_mode_torch(p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], 137 * dz, 20,
                                       1e-7, 200, **kw)
    log = {}
    torch.manual_seed(22)
    rb = split_step_pert_to_mode_torch(p["psi0"].clone(), x, y, dz, p["nr"], k0, p["n0"], p["n2"], 137 * dz, 20,
                                       1e-7, 200, disorder_log=log, disorder_log_Rc_um=13.4, **kw)
    same_h = all(torch.equal(u, v) for u, v in zip(ra, rb))
    n_knots = log["sigma_core"].shape[1]
    # recompute knot 0 independently: the same seed, a fresh field object, its first map
    kx = torch.fft.fftfreq(p["ny"], d=(x[1] - x[0]).item(), dtype=torch.float64) * 2 * np.pi
    ky = torch.fft.fftfreq(p["nx"], d=(y[1] - y[0]).item(), dtype=torch.float64) * 2 * np.pi
    kx2, ky2 = torch.meshgrid(kx, ky, indexing='ij')
    torch.manual_seed(22)
    df = _DisorderField("bandlimited", p["B"], x, y, kx2, ky2, 1e-3, 30.0, 200.0, 25.0, cpu)
    m0 = df.dn(0.0)
    rr = x[:, None] ** 2 + y[None, :] ** 2
    c0 = m0[:, rr < 13.4 ** 2]
    sig0 = (c0 - c0.mean(-1, keepdim=True)).square().mean(-1).sqrt().numpy()
    dsig = float(np.abs(sig0 - log["sigma_core"][:, 0]).max() / sig0.max())
    print(f"  (h) disorder log: run bit identical with and without the log = {same_h}; {n_knots} knots logged "
          f"(z = {log['knot_z_um'][0]:g} .. {log['knot_z_um'][-1]:g} um); sigma_core of knot 0 against an "
          f"independent recomputation, max rel = {dsig:.1e}")
    ok &= same_h and dsig < 1e-12 and n_knots >= 2

    print("  VERDICT:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    ok_base = _selftest()
    ok_dis = _selftest_disorder()
    ok_abs = _selftest_absorber()
    sys.exit(0 if (ok_base and ok_dis and ok_abs) else 1)
