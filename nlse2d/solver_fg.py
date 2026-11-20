"""nlse2d/solver_fg.py -- the 2+1D step method B1-FG (fourth-order force-gradient step), an opt-in alternative.

This module holds the class FGSolver2D. It propagates a batch of B beams with the force-gradient (FG) step B1-FG, which
is scheme 4A of Chin. nlse2d/run.py calls it when the task file has step_method: B1-FG. The default solver of the
release is the Strang step of nlse2d/solver.py. docs/METHOD_2D.md gives the model, the tests and the results.

Model. The solver integrates d psi/dz = -i (T + V) psi + i k0 n2 |psi|^2 psi with these terms:

    T = k_perp^2 / (2 m),  m = k0 n0                       diffraction, diagonal in k space
    V = k0/(2 n0) (n0^2 - nr^2) + k0 dn(x, y, z_b)          1/um, dn constant over the block that starts at z_b
    P(s) = exp(-i V s),  D(s) = exp(-i T s),  K(s) = exp(+i k0 n2 |psi|^2 s)

Step. One step of length h (step_um) is

    K(h/2) P(h/6) D(h/2) P~(2h/3) D(h/2) P(h/6) K(h/2)

The phase of P~ is theta_mid = (2h/3) V + u G, with u = -(h^3/72)/m and G = |grad V|^2. G comes from
torch.gradient (second-order central differences, edge order 2) on V of shape [B or 1, ny, nx]. The Kerr factors
are outside the linear part.

Fused step. Adjacent diagonal factors commute, so the solver carries phi = P(h/6) K(h/2) psi. One step is then:
fft2, multiply by D(h/2)/n, ifft2 with norm="forward", multiply by exp(-i theta_mid) (Triton kernel _cmul_kernel),
fft2, multiply by D(h/2)/n, ifft2 with norm="forward", and the Triton tail of nlse2d/solver.py with the map
exp(-i (h/3) V) M_abs and the Kerr coefficient k0 n2 h. n = ny nx = 2^18, so the scale 1/n is exact. The output at z
is psi = K(-h/2) conj(P(h/6)) phi. At a new disorder block the solver multiplies phi once by P_new conj(P_old).

Absorbing layer. The solver has no one-pixel zero at the grid edge. An absorbing layer acts once per step:
M_abs = exp(-h a(x, y)), with a = a_max max((d_x/w)^2, (d_y/w)^2) from absorber_profile of nlse2d/lib/model2d.py.
d_x and d_y are the depths into the layer. The tested values are w = 40 um and a_max = 5e-3 per um (TESTED_ABSORBER).
The layer removes the power fraction 1 - exp(-2 h a) in each step, so the loss per um is 2 a for every step length.
The Kerr factor of the tail uses the intensity before M_abs. This error has the size h a k0 n2 |psi|^2 and occurs
only inside the layer.

Disorder. The model step dz of the task file defines the disorder: the map is constant over one block of length
block_um = disorder_update_steps dz (250 um in the tested tasks). The step h must divide block_um. The solver calls the
disorder object of nlse2d/lib/model2d.py only at z = j block_um, and a guard raises AssertionError for any other z.
The solver builds the disorder object at the same point of the code as solver D, so the draws of the global CUDA
generator are those of solver D. The switch-off z (disorder_off_um) must be a multiple of h. At that step the solver
rebuilds V, G and all maps with dn = 0.

Outputs. run() calls on_field(z, psi) at z = 0 and after each step that ends at a multiple of field_every_um. psi is
the physical field at exactly that z.

Rejected inputs (ValueError): absorber settings other than TESTED_ABSORBER, disorder_ramp_um, the disorder types
random, linear, linear_bending and quadratic_bending, eps not equal to 0, a step that does not divide block_um, a
length L or a switch-off z that is not a multiple of h, an output spacing that is not a multiple of h, a device that
is not CUDA, and a grid with a point count that is not a power of two.

Provenance. The step arithmetic is that of ComposedSolver2D(scheme="B1-FG") in the original project file
bfast2d/composed2d.py (md5 a1e3c75a59bcf4f3e15c8b77e431ece5), with absorber_width_um 40, absorber_strength 5e-3 and
edge_zero False. reproduce/bitwise_fg_2d.py shows that the fields of both are bitwise equal.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
for _p in (HERE, LIB):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model2d as _ref                                                       # noqa: E402  (the reference solver D)
import solver as _strang                                                     # noqa: E402  (its Triton tail)

import triton                                                                # noqa: E402
import triton.language as tl                                                 # noqa: E402

SOLVER_FG_IMPL = "nlse2d.solver_fg B1-FG (force-gradient scheme 4A of Chin, fused, Triton middle pass and tail)"
TESTED_ABSORBER = {"absorber_width_um": 40.0, "absorber_strength": 5.0e-3}
REJECTED_DISORDER = ("random", "linear", "linear_bending", "quadratic_bending")
FFT_PAIRS_PER_STEP = 2
CMUL_BLOCK = 256
CMUL_WARPS = 4


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _cmul_kernel(x_ptr, e_ptr, N, NB, BLOCK: tl.constexpr, BCAST: tl.constexpr):
    """x <- x e in place (complex128 as float64 pairs). BCAST: e is one [ny, nx] plane (NB complex elements, a
    multiple of BLOCK) for all trajectories."""
    pid = tl.program_id(0).to(tl.int64)
    o2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m2 = o2 < 2 * N
    v = tl.load(x_ptr + o2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BLOCK, 2)))
    if BCAST:
        ob = ((pid * BLOCK) % NB) * 2 + tl.arange(0, 2 * BLOCK)
        w = tl.load(e_ptr + ob, mask=m2, other=0.0)
    else:
        w = tl.load(e_ptr + o2, mask=m2, other=0.0)
    br, bi = tl.split(tl.reshape(w, (BLOCK, 2)))
    orr = ar * br - ai * bi
    oi = ar * bi + ai * br
    tl.store(x_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)


def cmul_(x, e):
    """x <- x e in place. x: contiguous complex128 [B, ny, nx] on CUDA. e: [1, ny, nx] or [B, ny, nx]."""
    n = x.numel()
    nb = e.numel()
    plane = x.shape[-1] * x.shape[-2]
    if not (x.is_contiguous() and e.is_contiguous()):
        raise ValueError("cmul_ needs contiguous tensors")
    if nb == n:
        bcast = False
    elif nb == plane and plane % CMUL_BLOCK == 0:
        bcast = True
    else:
        raise ValueError(f"cmul_: map {tuple(e.shape)} cannot broadcast to {tuple(x.shape)}")
    _cmul_kernel[(triton.cdiv(n, CMUL_BLOCK),)](torch.view_as_real(x), torch.view_as_real(e), n, nb,
                                                BLOCK=CMUL_BLOCK, BCAST=bcast, num_warps=CMUL_WARPS)
    return x


def fold(d):
    """D / n on the real view (n = ny nx). Exact for a power of two, which the function requires."""
    n = int(d.shape[-1]) * int(d.shape[-2])
    if n & (n - 1):
        raise ValueError(f"the grid has {n} points, not a power of two; the 1/n fold is not exact")
    return torch.view_as_complex((torch.view_as_real(d) * (1.0 / n)).contiguous())


# ------------------------------------------------------------------------------------------------ solver
class FGSolver2D:
    """B1-FG solver for one batch [B, ny, nx]. step_um is the step h. dz_model is the dz of the task file.

    The keywords follow split_step of nlse2d/solver.py. The absorber keywords must have the values of TESTED_ABSORBER.
    """

    def __init__(self, step_um, x, y, nr, k0, n0, n2, dz_model, L, device, batch, eigenmodes=None,
                 disorder_type=None, disorder_rms=None, disorder_lperp_um=None, disorder_lz_um=None,
                 disorder_update_steps=10, R0_um=25.0, disorder_off_um=None, disorder_ramp_um=None,
                 absorber_width_um=0.0, absorber_strength=None, eps=0.0):
        if (float(absorber_width_um or 0.0) != TESTED_ABSORBER["absorber_width_um"]
                or absorber_strength is None
                or float(absorber_strength) != TESTED_ABSORBER["absorber_strength"]):
            raise ValueError(f"B1-FG is tested only with the absorbing layer {TESTED_ABSORBER} and no one-pixel zero; "
                             f"got absorber_width_um = {absorber_width_um!r}, absorber_strength = "
                             f"{absorber_strength!r}")
        if disorder_ramp_um is not None:
            raise ValueError("B1-FG rejects disorder_ramp_um")
        if disorder_type in REJECTED_DISORDER:
            raise ValueError(f"B1-FG rejects disorder_type {disorder_type!r} (only none and 'bandlimited')")
        if disorder_type not in (None, "bandlimited"):
            raise ValueError(f"unknown disorder_type {disorder_type!r}")
        if float(eps) != 0.0:
            raise ValueError(f"B1-FG needs eps = 0, got {eps!r}")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"B1-FG needs a CUDA device (Triton kernels), got {device}")
        self.absorber_width_um = float(absorber_width_um)
        self.absorber_strength = float(absorber_strength)
        self.h = h = float(step_um)
        self.dz = dz = float(dz_model)
        self.k0, self.n0, self.n2 = float(k0), float(n0), float(n2)
        self.m = self.k0 * self.n0
        self.B = int(batch)
        self.L = float(L)
        self.block_um = int(disorder_update_steps) * dz
        self.ue = int(round(self.block_um / h))
        if self.ue < 1 or self.ue * h != self.block_um:
            raise ValueError(f"step_um = {h} must divide the disorder block disorder_update_steps dz = {self.block_um}")
        self.N = int(round(self.L / h))
        if self.N * h != self.L:
            raise ValueError(f"L = {self.L} um is not a multiple of step_um = {h}")

        dev = self.device
        x = torch.as_tensor(x, dtype=torch.float64)
        y = torch.as_tensor(y, dtype=torch.float64)
        self.dx = (x[1] - x[0]).item()
        self.dy = (y[1] - y[0]).item()
        ny, nx = x.numel(), y.numel()
        self.ny, self.nx = ny, nx
        # grids and constants with the expressions of solver D
        kx = torch.fft.fftfreq(ny, d=self.dx, dtype=torch.float64) * 2 * np.pi
        ky = torch.fft.fftfreq(nx, d=self.dy, dtype=torch.float64) * 2 * np.pi
        kx, ky = torch.meshgrid(kx, ky, indexing='ij')
        kx, ky = kx.to(dev), ky.to(dev)
        self.k2 = kx ** 2 + ky ** 2
        xy_mesh = torch.stack(torch.meshgrid(x.to(dev), y.to(dev), indexing="ij"), 0)
        edge = 0.5
        boundary = ((abs(xy_mesh[0] - x[0].item()) < edge) + (abs(xy_mesh[0] - x[-1].item()) < edge)
                    + (abs(xy_mesh[1] - y[0].item()) < edge) + (abs(xy_mesh[1] - y[-1].item()) < edge))
        base = torch.ones_like(boundary.to(torch.float64))             # no one-pixel zero: only the layer acts
        # the expression of solver D (model2d.py, fused loop) with dz replaced by the step h
        self.a_abs = _ref.absorber_profile(x.to(dev), y.to(dev), self.absorber_width_um, self.absorber_strength)
        self.mask = (base * torch.exp(-h * self.a_abs)).to(torch.float64)
        self.nr = torch.as_tensor(nr, dtype=torch.float64)
        self.V = (self.k0 / (2 * self.n0) * (self.n0 ** 2 - self.nr ** 2)).to(dev)
        self.sqrt_dxdy = (self.dx * self.dy) ** 0.5
        self.emodes_conj = None if eigenmodes is None else eigenmodes.to(dev, dtype=torch.complex128).conj()

        # the disorder object of solver D (built here, so it draws its first knots now, as solver D does)
        self.disorder_type = disorder_type
        n_model = int(self.L / dz)
        self.i_off_model = _ref.disorder_off_step(disorder_off_um, dz, n_model) if disorder_type is not None \
            else n_model
        if self.i_off_model == 0:
            disorder_type = None
            self.disorder_type = None
        self.dfield = None
        if disorder_type == "bandlimited":
            self.dfield = _ref._DisorderField(disorder_type, self.B, x, y, kx, ky, disorder_rms, disorder_lperp_um,
                                              disorder_lz_um, R0_um, dev)
        self.z_off = None
        if self.dfield is not None and disorder_off_um is not None and self.i_off_model < n_model:
            self.z_off = float(disorder_off_um)
        if self.z_off is not None:
            q = self.z_off / h
            if q != math.floor(q):
                raise ValueError(f"disorder_off_um = {self.z_off} is not a multiple of step_um = {h}")
            self.i_off = int(q)
        else:
            self.i_off = self.N
        self.active = self.dfield is not None and not self.dfield.zero
        # guarded disorder evaluation: only at block starts; record each z
        self.dn_calls = []
        if self.dfield is not None:
            orig = self.dfield.dn
            blk = self.block_um

            def guarded_dn(z_um, _orig=orig):
                q = float(z_um) / blk
                if q != math.floor(q):
                    raise AssertionError(f"_DisorderField.dn called at z = {z_um!r} um, not a block start "
                                         f"(multiple of {blk} um)")
                out = _orig(z_um)
                self.dn_calls.append(float(z_um))
                return out
            self.dfield.dn = guarded_dn
        self.fast_steps = 0
        self.rebuild_z = []

        # constants of the step
        self.w_c = h / 2
        self.u_FG = -(h ** 3 / 72.0) / self.m
        self.Dh2 = self._dmap(h / 2)
        self.kbuf = self._kbuf(self.kc(h))
        self.carry_coef = self.kc(self.w_c)
        self.Vt = None
        self.theta_c = None
        self.G = None

    # -------------------------------------------------------------------------------------- helpers
    def kc(self, w):
        return float(self.k0 * self.n2 * w)

    def _kbuf(self, coef):
        return torch.tensor([coef], dtype=torch.float64, device=self.device)

    def _dmap(self, s_eff):
        """exp(-i k^2 s_eff / (2 m)) / n."""
        return fold(torch.exp(-1j * (self.k2 * s_eff / (2 * self.k0 * self.n0))))

    def _hook(self, step, held):
        if _ref._DISORDER_PHASE_HOOK is not None:                  # test hook of the reference module; None in runs
            _ref._DISORDER_PHASE_HOOK(step=step, redraw=True, held=held, factor=None, dphase=None)

    def project(self, psi):
        """Modal coefficients [B, M] (complex128, on the device): sqrt(dx dy) sum conj(mode) psi."""
        return (self.sqrt_dxdy * torch.einsum('mxy,bxy->bm', self.emodes_conj, psi))

    # -------------------------------------------------------------------------------------- maps
    def _build(self, Vt):
        """All maps of the step for the potential Vt [1 or B, ny, nx]. Returns the new carry phase."""
        h = self.h
        one = torch.ones((), dtype=torch.float64, device=self.device)
        self.Vt = Vt
        gx, gy = torch.gradient(Vt, spacing=(self.dx, self.dy), dim=(-2, -1), edge_order=2)
        self.G = (gx.square() + gy.square()).contiguous()
        theta_mid = (2 * h / 3) * Vt + self.u_FG * self.G
        self.E = torch.polar(one.expand_as(theta_mid), -theta_mid).contiguous()
        self.tail = torch.polar(self.mask.expand_as(Vt), -(h / 3) * Vt).contiguous()
        return (h / 6) * Vt

    def _potential_at(self, i):
        """V of the block that starts at step i (z = i h)."""
        if self.active and i < self.i_off:
            z = i * self.h
            dn = self.dfield.dn(z)
            self._hook(i, dn)
            return (self.V + self.k0 * dn).contiguous()
        return self.V[None].contiguous() if self.V.dim() == 2 else self.V

    def _rebuild(self, i, phi):
        """Rebuild at the start of step i, and correct phi by P_c,new conj(P_c,old)."""
        theta_old = self.theta_c
        self.theta_c = self._build(self._potential_at(i))
        self.rebuild_z.append(i * self.h)
        corr = torch.polar(torch.ones_like(self.theta_c), -(self.theta_c - theta_old))
        return phi * corr

    def _due(self, i):
        if not self.active:
            return False
        if i == self.i_off:
            return True
        return i < self.i_off and i % self.ue == 0

    def carried(self, psi):
        """phi = P(h/6) K(h/2) psi."""
        inten = psi.real.square() + psi.imag.square()
        return (psi * torch.polar(torch.ones_like(inten), self.carry_coef * inten - self.theta_c)).contiguous()

    def physical(self, phi):
        """psi = K(-h/2) conj(P(h/6)) phi (|phi| = |psi|)."""
        inten = phi.real.square() + phi.imag.square()
        return phi * torch.polar(torch.ones_like(inten), self.theta_c - self.carry_coef * inten)

    def step(self, phi):
        """One fused B1-FG step of the carried field. Returns the new carried field."""
        k = torch.fft.fft2(phi)
        del phi
        k.mul_(self.Dh2)
        x = torch.fft.ifft2(k, norm="forward")
        cmul_(x, self.E)
        k = torch.fft.fft2(x)
        del x
        k.mul_(self.Dh2)
        x = torch.fft.ifft2(k, norm="forward")
        del k
        phi = _strang.tail_triton_(x, self.tail, self.kbuf)
        self.fast_steps += 1
        return phi

    # -------------------------------------------------------------------------------------- propagation
    def run(self, psi0, n_steps=None, field_every_um=None, on_field=None, progress=True, desc=None):
        """Propagate psi0 from z = 0 over n_steps steps (default: to L). Returns the physical field at the end.

        on_field(z, psi) is called at z = 0 and after every step that ends at a multiple of field_every_um."""
        h = self.h
        n = self.N if n_steps is None else int(n_steps)
        fe = None
        if field_every_um is not None:
            fe = int(round(float(field_every_um) / h))
            if fe < 1 or fe * h != float(field_every_um):
                raise ValueError(f"output spacing {field_every_um} um is not a multiple of step_um = {h}")
        psi0 = psi0.to(self.device, torch.complex128)

        def outputs(i_next, psi_fn):
            if on_field is not None and fe is not None and i_next % fe == 0:
                on_field(i_next * h, psi_fn())

        it = range(n)
        if progress:
            it = _ref.tqdm(it, desc=desc or f"nlse2d B1-FG h={h:g} um", mininterval=5.0)
        self.theta_c = self._build(self._potential_at(0))
        self.rebuild_z.append(0.0)
        outputs(0, lambda: psi0)
        phi = self.carried(psi0)
        for i in it:
            if i > 0 and self._due(i):
                phi = self._rebuild(i, phi)
            phi = self.step(phi)
            outputs(i + 1, lambda: self.physical(phi))
        self.phi = phi
        return self.physical(phi)

    # -------------------------------------------------------------------------------------- record
    def describe(self):
        """The settings of this solver, for the meta record of a round file."""
        return {"step_method": "B1-FG", "step_um": self.h, "dz_model_um": self.dz, "block_um": self.block_um,
                "steps_per_block": self.ue, "n_steps": self.N, "i_off": self.i_off, "z_off_um": self.z_off,
                "fft_pairs_per_step": FFT_PAIRS_PER_STEP, "absorber_width_um": self.absorber_width_um,
                "absorber_strength_per_um": self.absorber_strength, "edge_zero": False, "w_c": self.w_c,
                "carry_coef": self.carry_coef, "u_FG": self.u_FG, "n_disorder_maps": len(self.dn_calls),
                "torch": torch.__version__, "triton": triton.__version__}
