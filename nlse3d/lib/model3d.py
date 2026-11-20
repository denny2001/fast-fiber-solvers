"""nlse3d/lib/model3d.py -- the (x, y, t) model: grid, operators, disorder, Strang step, recorder (reference solver).

The field psi[..., nt, nx, ny] is in sqrt(W)/um as in the 2D production solver D
(../../2026-09-16-try-3m/common/gp_solver.py), so dx dy sum_xy |psi|^2 is the power P(t) of one time bin and
N = dt dx dy sum |psi|^2 is the energy in W ps. Leading dimensions are an optional batch of independent fields (the
unit tests use it; a production run has none). Units: um, ps, W, rad/ps.

------------------------------------------------------------------------------------------------
Model (PLAN_LEVEL_0 "Physics model", PLAN_LEVEL_1 "Conventions")
------------------------------------------------------------------------------------------------

Time grid t_j = (j - nt/2) dt. FFT offset Omega_k = 2 pi fftfreq(nt, dt). With D's phase convention exp(+i beta z)
and torch's inverse transform sum_k A_k exp(+i Omega_k t), the bin Omega_k is the optical frequency
omega_k = omega0 - Omega_k (REFERENCE_CODE_SURVEY.md section 6.3). Every function of omega is evaluated at omega_k.

    kw_k    = omega_k / c = k0 - Omega_k / c                       (k0 = 2 pi / lambda0)
    n_mat   = n0 + n_SiO2(omega) - n_SiO2(omega0)                  (Malitson 1965 Sellmeier, valid 0.21 to 3.71 um)
    k(w)    = n_mat(w) w / c
    V(x, y) = (n0^2 - n(x, y)^2) / (2 n0)                          (dimensionless; D's potential is k0 V)

One step of length dz, carried state phi = K^(1/2) psi (the field advanced by half a Kerr step):

    1. FFT along t.
    2. Potential half step in (omega, x, y):  * exp(-i kw_k [V + dn(x, y, z_b)] dz/2), and in the same kernel the
       spectral absorber * exp(-dz a_k) when spectral_absorber_THz is set (off by default: no factor, no extra pass).
    3. FFT2 in (x, y). Linear step:            * exp(+i [b_k - k_perp^2 / (2 k(omega_k))] dz),
                                               b_k = k(omega_k) - k_ref - k1_ref (omega_k - omega0). IFFT2.
    4. Potential half step as in 2.
    5. IFFT along t.
    6. Kerr phase and boundary mask in (t, x, y):  phi <- M exp(+i k0 n2 |phi|^2 dz) phi, the Kerr phase evaluated on
       the intensity before the mask (the order of D's fused tail).

The physical field at a save point is psi = K^(-1/2) phi = exp(-i k0 n2 |phi|^2 dz/2) phi. With M = 1 the map
psi_i -> psi_(i+1) is K^(1/2) L K^(1/2), L = P^(1/2) D P^(1/2): a symmetric (Strang) splitting with the Kerr step
outside, as PLAN_LEVEL_1 specifies; the two half Kerr steps of adjacent steps are merged into one full step. With the
absorbing layer the mask is applied once per step after the merged Kerr phase. This is D's order (D applies
M K(|chi|^2) chi), so that at nt = 1 the solver is exactly K^(-1/2) D_N K^(1/2) (test 0.1); the Kerr phase in the
layer then uses the intensity before the attenuation, which differs from "mask, then half Kerr step" only inside the
layer and only at the size of the Kerr phase there.

The bracket b_k is computed analytically, without forming k(omega) - k_ref as a difference of two numbers near 8.7:

    b_k = Omega_k dk1 + dn_mat(omega_k) kw_k + lam00,     dk1 = k1_ref - n0/c = omega0 n_SiO2'(omega0)/c - dlam0/domega,

where lam00 is the fundamental's eigenvalue of L_w0 = -grad^2/(2 k(w0)) + (w0/c) V at omega0 (D's beta_0), so that
k_ref = n0 k0 - lam00 and k1_ref = d(k - lam0)/domega at omega0 (common3d/modes256.py). With `dispersion="D"`
(test 0.1 only) the operator is D's: k(omega) = n0 k0 for every bin, k_ref = n0 k0, k1_ref = 0, i.e. b_k = 0.
With `dispersion="uncoupled"` (run3d.py `time_coupling: false`) the operator is D's and kw_k = k0 for every bin as
well, so that no operator depends on omega and every time bin propagates as an independent 2D (D) trajectory.

Phases: every phase is formed in float64 and reduced mod 2 pi before cos/sin (D reduces its potential phase in the
same way, gp_solver.py lines 261 to 264). No [nt, nx, ny] exponential is stored: the three elementwise passes
(potential, linear, Kerr plus mask) are compiled kernels that form the phase from an [nt, 1, 1] vector and an
[nx, ny] map, written on the real view of the field because torch inductor emits no code for complex operators
(the approach of D's `_tail_real`, gp_solver.py lines 463 to 479). If torch.compile fails, the same functions run
eagerly and a warning is printed.

Disorder: D's `_DisorderField` (gp_solver.py lines 303 to 412, imported unchanged) on D's 512^2 grid over 300 um with
batch 1, then the central 256^2 crop [128:384, 128:384]. The same map acts on every time bin and every frequency
bin. dn is rebuilt every `disorder_update_steps` steps at the start z_b = i dz of the block, as in D. The disorder
uses the global torch generator of the device, as D does; a checkpoint stores the generator state and the two knots
held by the field object.

Absorber: D's `absorber_profile` (gp_solver.py lines 243 to 258, imported) on the 256^2 grid times D's one-pixel
zero ring (gp_solver.py lines 590 to 597). The energy removed by the mask is accumulated every step (inside the Kerr
kernel) so that N + absorbed = N0 can be checked (test 0.4b).

Spectral absorber (added 2026-10-15; off when spectral_absorber_THz is None): with f_a = spectral_absorber_THz, the
Nyquist offset f_edge = 1/(2 dt) and w = f_edge - f_a, the rate on the field amplitude in frequency bin k is

    a_k = strength ((|df_k| - f_a)/w)^2 for |df_k| > f_a, else 0,     |df_k| = |Omega_k|/(2 pi) (THz)

with strength = spectral_absorber_strength (1/um): the quadratic ramp of D's spatial `absorber_profile`
(gp_solver.py lines 243 to 258, a = strength (d/w)^2 with d the depth into the layer), so a_k = strength at the
Nyquist bin. The factor exp(-dz a_k) multiplies the field once per step inside the first potential pass (step 2, after
the FFT along t), so no FFT is added. The energy it removes, (dt/nt) dx dy sum |psi~|^2 (1 - exp(-2 dz a_k)), is
accumulated apart from the spatial absorber, so that N + absorbed_space + absorbed_spectral = N0 (test 0.13).

Conserved quantities (PLAN_LEVEL_1; the equation is d psi/dz = -i dH/dpsi*):

    N      = dt dx dy sum |psi|^2
    M      = (dt/nt) dx dy sum_k Omega_k sum_xy |psi~|^2
    H      = H_kin + H_pot - H_disp - U
    H_kin  = (dt/nt) (dx dy/(nx ny)) sum_k [1/(2 k(omega_k))] sum_kxky k_perp^2 |psi^|^2
    H_pot  = (dt/nt) dx dy sum_k kw_k sum_xy (V + dn) |psi~|^2
    H_disp = (dt/nt) dx dy sum_k b_k sum_xy |psi~|^2
    U      = (k0 n2 kerr_scale / 2) dt dx dy sum |psi|^4
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import warnings

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

HERE = os.path.dirname(os.path.abspath(__file__))
D_COMMON = HERE                                 # model2d.py (the 2D solver) and fibers.py are in this folder
if D_COMMON not in sys.path:
    sys.path.insert(0, D_COMMON)
import fibers as fibersD                                                     # noqa: E402  (D, unchanged)
import model2d as gpD                                                        # noqa: E402  (D, unchanged)
from model2d import _DisorderField, absorber_profile, NEW_DISORDER          # noqa: E402

try:                                                    # the recompile limit matters only when one process builds
    import torch._dynamo                                # many solvers of different shapes (the unit tests)
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
except Exception:  # pragma: no cover
    pass

# ------------------------------------------------------------------------------------------------ constants
C_UM_PER_PS = 299.792458                       # speed of light, um/ps
HBAR_W_PS2 = 1.054571817e-34 * 1e24            # hbar in W ps^2 (J s = W s^2 = 1e24 W ps^2); hbar*omega is in W ps
LAMBDA0 = 1.064                                # um, carrier
K0 = 2 * np.pi / LAMBDA0                       # 1/um, the same expression as D's run_3m.K0
OMEGA0 = K0 * C_UM_PER_PS                      # rad/ps
N0 = fibersD.N0                                # 1.472
N2 = 3.2e-20 * 1e12                            # um^2/W, the expression of D's run_3m.N2
TWO_PI = 2 * math.pi
# Malitson (1965), fused silica: n^2 - 1 = sum_i B_i lam^2 / (lam^2 - C_i), lam in um, valid 0.21 to 3.71 um
SELLMEIER_B = (0.6961663, 0.4079426, 0.8974794)
SELLMEIER_C = (0.0684043 ** 2, 0.1162414 ** 2, 9.896161 ** 2)
SELLMEIER_RANGE_UM = (0.21, 3.71)
# the 256^2 grid is the central crop of D's 512^2 grid over 300 um (PLAN_LEVEL_1 "Conventions")
RES_D, LXY_D = 512, 300.0
CROP = slice(128, 384)


# ------------------------------------------------------------------------------------------------ material
def n_silica(lam_um):
    """Refractive index of fused silica, Malitson (1965) three-term Sellmeier formula, lam in um (float64)."""
    lam2 = np.asarray(lam_um, dtype=np.float64) ** 2
    n2 = 1.0 + sum(B * lam2 / (lam2 - C) for B, C in zip(SELLMEIER_B, SELLMEIER_C))
    return np.sqrt(n2)


def dn_silica_domega(omega):
    """d n_SiO2 / d omega (ps/rad), analytic: dn/dlam = -(lam/n) sum B C/(lam^2 - C)^2 and dlam/domega = -lam/omega."""
    omega = np.asarray(omega, dtype=np.float64)
    lam = TWO_PI * C_UM_PER_PS / omega
    lam2 = lam ** 2
    n = n_silica(lam)
    s = sum(B * C / (lam2 - C) ** 2 for B, C in zip(SELLMEIER_B, SELLMEIER_C))
    return lam2 * s / (n * omega)


def bulk_dispersion(n0=N0):
    """(beta2 in ps^2/km, beta3 in ps^3/km) of k(w) = n_mat(w) w/c at omega0, by central differences.

    n_mat = n0 + n_SiO2(w) - n_SiO2(w0); the term n0 w/c is linear in w and drops out of every derivative of order 2 or
    more, so the differences are taken of g(w) = n_SiO2(w) w / c only. Two step sizes are returned for each order so
    that the truncation error can be read off. 1 ps^2/um = 1e9 ps^2/km.
    """
    def g(w):
        return n_silica(TWO_PI * C_UM_PER_PS / w) * w / C_UM_PER_PS
    out = {}
    for h in (1.0, 2.0):
        out[f"beta2_h{h:g}"] = (g(OMEGA0 + h) - 2 * g(OMEGA0) + g(OMEGA0 - h)) / h ** 2 * 1e9
    for h in (2.0, 4.0):
        out[f"beta3_h{h:g}"] = ((g(OMEGA0 + 2 * h) - 2 * g(OMEGA0 + h) + 2 * g(OMEGA0 - h) - g(OMEGA0 - 2 * h))
                                / (2 * h ** 3) * 1e9)
    out["beta2_ps2_per_km"] = out["beta2_h1"]
    out["beta3_ps3_per_km"] = out["beta3_h2"]
    return out


# ------------------------------------------------------------------------------------------------ grids
def grid256():
    """x, y (numpy, 256) = D's x512[128:384]; dx is that of D's grid (asserted), never a new linspace."""
    x512, y512, dx512, dy512 = fibersD.grid(RES_D, LXY_D)
    x, y = x512[CROP].copy(), y512[CROP].copy()
    dx = float(x[1] - x[0])
    if abs(dx - dx512) > 1e-12 * dx512 or abs(float(y[1] - y[0]) - dy512) > 1e-12 * dy512:
        raise AssertionError(f"crop spacing {dx!r} differs from D's dx {dx512!r}")
    return x, y, dx512, dy512


def freq_vectors(nt, dt, lam00, dk1, dispersion="full", n0=N0, sellmeier_range_check=True):
    """Per-bin float64 vectors of the time axis (numpy). Keys: t, Omega, omega, kw, kofw, inv2k, bracket, lam_um,
    freq_THz, dn_mat. `dispersion` "full" (the model), "D" (D's operator, test 0.1: k = n0 k0, b = 0) or "uncoupled"
    (D's operator and kw = k0 in every bin: the time bins do not couple). If `sellmeier_range_check` is False, bins
    outside the Sellmeier range are allowed (the sideband check 1pilot_cw/1.4 only; the formula stays finite to 8.28 um)."""
    nt = int(nt)
    dt = float(dt)
    t = (np.arange(nt) - nt // 2) * dt
    Omega = TWO_PI * np.fft.fftfreq(nt, dt) if nt > 1 else np.zeros(1)
    omega = OMEGA0 - Omega
    kw = K0 - Omega / C_UM_PER_PS
    lam = TWO_PI * C_UM_PER_PS / omega
    if dispersion == "D":
        dn_mat = np.zeros(nt)
        kofw = np.full(nt, K0 * n0)
        bracket = np.zeros(nt)
    elif dispersion == "uncoupled":                 # D's operator with omega/c -> k0: no term couples the time bins
        kw = np.full(nt, K0)
        dn_mat = np.zeros(nt)
        kofw = np.full(nt, K0 * n0)
        bracket = np.zeros(nt)
    elif dispersion == "full":
        in_range = lam.min() >= SELLMEIER_RANGE_UM[0] and lam.max() <= SELLMEIER_RANGE_UM[1]
        if not (np.all(np.isfinite(lam)) and (in_range or not sellmeier_range_check)):
            raise ValueError(f"grid wavelengths {lam.min():.4f} to {lam.max():.4f} um leave the Sellmeier range "
                             f"{SELLMEIER_RANGE_UM} um (dt = {dt} ps is too small)")
        dn_mat = n_silica(lam) - n_silica(LAMBDA0)
        dn_mat[Omega == 0.0] = 0.0                  # exactly the carrier: no rounding of 2 pi c / omega0
        kofw = (n0 + dn_mat) * kw
        bracket = Omega * float(dk1) + dn_mat * kw + float(lam00)
    else:
        raise ValueError(f"dispersion must be 'full', 'D' or 'uncoupled', got {dispersion!r}")
    if not (np.all(np.isfinite(kofw)) and np.all(kofw > 0)):
        raise ValueError("k(omega) is not finite and positive on the grid")
    return dict(t=t, Omega=Omega, omega=omega, kw=kw, kofw=kofw, inv2k=1.0 / (2.0 * kofw), bracket=bracket,
                lam_um=lam, freq_THz=omega / TWO_PI, dn_mat=dn_mat)


def edge_bins_t(nt):
    """Outer 10 % of each end of the time window: |t_j| >= 0.4 nt dt."""
    j = np.arange(nt) - nt // 2
    return np.abs(j) >= 0.4 * nt


def edge_bins_w(nt):
    """Outer 10 % of each end of the frequency window: |Omega_k| >= 0.8 Omega_Nyquist."""
    f = np.fft.fftfreq(nt)                          # in units of 1/dt, range [-0.5, 0.5)
    return np.abs(f) >= 0.4 if nt > 1 else np.zeros(1, bool)


# ------------------------------------------------------------------------------------------------ disorder
class Disorder3D:
    """D's band-limited (or linear) disorder on D's 512^2 grid with batch 1, cropped to the central 256^2.

    `seed` (optional) seeds the global torch generator right before the field draws its first two knots, as D's
    driver does with torch.manual_seed(seed). `record` keeps every map handed out, keyed by z (test 0.1 injects them
    into D). The state (two knots, knot index, generator state) round-trips bit for bit through state()/load_state().
    """

    def __init__(self, kind, rms, lperp_um, lz_um, R0_um, device, seed=None, record=False):
        if kind not in NEW_DISORDER:
            raise ValueError(f"Disorder3D handles {NEW_DISORDER}, got {kind!r}")
        self.device = torch.device(device)
        x512, y512, dx, dy = fibersD.grid(RES_D, LXY_D)
        xt = torch.as_tensor(x512, dtype=torch.float64)
        yt = torch.as_tensor(y512, dtype=torch.float64)
        # the k grid exactly as gp_solver.py lines 552 to 555 build it
        kx = torch.fft.fftfreq(RES_D, d=dx, dtype=torch.float64) * 2 * np.pi
        ky = torch.fft.fftfreq(RES_D, d=dy, dtype=torch.float64) * 2 * np.pi
        kx, ky = torch.meshgrid(kx, ky, indexing="ij")
        if seed is not None:
            torch.manual_seed(int(seed))
        self.field = _DisorderField(kind, 1, xt, yt, kx.to(self.device), ky.to(self.device), rms, lperp_um, lz_um,
                                    R0_um, self.device)
        if self.field.zero:
            raise ValueError("disorder_rms = 0: pass disorder=None instead")
        self.record = {} if record else None

    def dn(self, z_um):
        """dn [256, 256] float64 on the device at z (um): the 512^2 map of D's field object, cropped."""
        m = self.field.dn(float(z_um))[0, CROP, CROP].contiguous()
        if self.record is not None:
            self.record[float(z_um)] = m.clone()
        return m

    def full_map(self, z_um):
        """The uncropped [512, 512] map at z (test 0.5 only)."""
        return self.field.dn(float(z_um))[0]

    def _rng(self):
        return torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else torch.get_rng_state()

    def state(self):
        f = self.field
        return {"cur": None if f._cur is None else f._cur.cpu(), "next": None if f._next is None else f._next.cpu(),
                "j": int(f.j), "rng": self._rng().cpu()}

    def load_state(self, st):
        f = self.field
        f._cur = None if st["cur"] is None else st["cur"].to(self.device)
        f._next = None if st["next"] is None else st["next"].to(self.device)
        f.j = int(st["j"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(st["rng"], self.device)
        else:
            torch.set_rng_state(st["rng"])


# ------------------------------------------------------------------------------------------------ kernels
def _pot_real(psi, kw, W):
    """psi * exp(-i theta), theta = (kw W) mod 2 pi; kw [nt, 1, 1], W [nx, ny] (both float64)."""
    a = torch.view_as_real(psi)
    ar, ai = a[..., 0], a[..., 1]
    th = torch.remainder(kw * W, TWO_PI)
    c, s = torch.cos(th), torch.sin(th)
    return torch.view_as_complex(torch.stack((ar * c + ai * s, ai * c - ar * s), dim=-1))


def _pot_spec_real(psi, kw, W, g, loss):
    """_pot_real times the spectral absorber factor g [nt, 1, 1], plus the removed intensity sum |psi|^2 loss
    (loss = 1 - g^2, [nt, 1, 1]); the phase leaves |psi| unchanged, so the removed part is exact."""
    a = torch.view_as_real(psi)
    ar, ai = a[..., 0], a[..., 1]
    inten = ar * ar + ai * ai
    th = torch.remainder(kw * W, TWO_PI)
    c, s = g * torch.cos(th), g * torch.sin(th)
    out = torch.view_as_complex(torch.stack((ar * c + ai * s, ai * c - ar * s), dim=-1))
    return out, (inten * loss).sum()


def _lin_real(psi, av, bv, K2):
    """psi * exp(+i theta), theta = (av - bv k_perp^2) mod 2 pi; av = b_k dz, bv = dz/(2 k(omega_k)), [nt, 1, 1]."""
    a = torch.view_as_real(psi)
    ar, ai = a[..., 0], a[..., 1]
    th = torch.remainder(av - bv * K2, TWO_PI)
    c, s = torch.cos(th), torch.sin(th)
    return torch.view_as_complex(torch.stack((ar * c - ai * s, ar * s + ai * c), dim=-1))


def _kerr_real(psi, mask, coef):
    """mask * exp(+i coef |psi|^2) * psi, the Kerr phase from the intensity before the mask (D's tail order)."""
    a = torch.view_as_real(psi)
    ar, ai = a[..., 0], a[..., 1]
    th = torch.remainder((ar * ar + ai * ai) * coef, TWO_PI)
    c, s = torch.cos(th), torch.sin(th)
    mr, mi = mask * c, mask * s
    return torch.view_as_complex(torch.stack((ar * mr - ai * mi, ar * mi + ai * mr), dim=-1))


def _kerr_abs_real(psi, mask, coef, loss):
    """_kerr_real plus the removed intensity sum |psi|^2 (1 - mask^2) (the sum over every pixel and bin)."""
    a = torch.view_as_real(psi)
    ar, ai = a[..., 0], a[..., 1]
    inten = ar * ar + ai * ai
    th = torch.remainder(inten * coef, TWO_PI)
    c, s = torch.cos(th), torch.sin(th)
    mr, mi = mask * c, mask * s
    out = torch.view_as_complex(torch.stack((ar * mr - ai * mi, ar * mi + ai * mr), dim=-1))
    return out, (inten * loss).sum()


class _Kernel:
    """torch.compile wrapper with an eager fallback on the first call (the pattern of gp_solver.py lines 707 to 752)."""

    def __init__(self, fn, use_compile):
        self.eager = fn
        self.fn = fn
        self.checked = True
        self.compiled = False
        if use_compile:
            try:
                self.fn = torch.compile(fn, dynamic=False)
                self.checked = False
                self.compiled = True
            except Exception as exc:  # pragma: no cover
                print(f"WARNING: torch.compile unavailable for {fn.__name__} ({exc}); eager kernel", flush=True)

    def __call__(self, *args):
        if self.checked:
            return self.fn(*args)
        try:
            out = self.fn(*args)
        except Exception as exc:
            print(f"WARNING: compiled {self.eager.__name__} failed ({type(exc).__name__}: {exc}); eager kernel",
                  flush=True)
            self.fn = self.eager
            self.compiled = False
            out = self.fn(*args)
        self.checked = True
        return out


# ------------------------------------------------------------------------------------------------ solver
class Solver3D:
    """Operators, kernels and the step loop for one (x, y, t) setting. See the module docstring for the model.

    nr      index map [nx, ny] (numpy float64) on the grid x, y (numpy, 1-D)
    lam00   fundamental eigenvalue at omega0 (1/um); dk1 = k1_ref - n0/c (ps/um); both from modes256
    disorder  a Disorder3D or None; absorber_width_um 0 = D's one-pixel zero ring only
    """

    def __init__(self, *, nt, dt, dz, x, y, nr, lam00, dk1, device, dispersion="full", n0=N0, n2=N2,
                 kerr_scale=1.0, disorder=None, disorder_update_steps=50, absorber_width_um=0.0,
                 absorber_strength=None, compile=True, track_absorbed=None, edge_ring=True,
                 sellmeier_range_check=True, spectral_absorber_THz=None, spectral_absorber_strength=None):
        self.device = torch.device(device)
        dev = self.device
        self.nt, self.dt, self.dz = int(nt), float(dt), float(dz)
        self.n0 = float(n0)
        x_t = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        y_t = torch.as_tensor(np.asarray(y), dtype=torch.float64)
        self.nx, self.ny = x_t.numel(), y_t.numel()
        self.dx = (x_t[1] - x_t[0]).item()          # as D computes it (gp_solver.py line 531)
        self.dy = (y_t[1] - y_t[0]).item()
        self.x, self.y = x_t, y_t
        self.dispersion = dispersion
        self.lam00, self.dk1 = float(lam00), float(dk1)

        # [nt] vectors, float64, shaped [nt, 1, 1] for broadcasting over [..., nt, nx, ny]
        self.fv = freq_vectors(self.nt, self.dt, lam00, dk1, dispersion, n0, sellmeier_range_check)
        col = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=dev)[:, None, None].contiguous()
        self.kw_t = col(self.fv["kw"])
        self.av_t = col(self.fv["bracket"] * self.dz)
        self.bv_t = col(self.fv["inv2k"] * self.dz)
        self.bracket_t = torch.as_tensor(self.fv["bracket"], device=dev)          # [nt], for H_disp
        self.inv2k_t = torch.as_tensor(self.fv["inv2k"], device=dev)              # [nt], for H_kin
        self.Omega_t = torch.as_tensor(self.fv["Omega"], device=dev)

        # [nx, ny] maps, float64; the k grid exactly as gp_solver.py lines 552 to 556
        kx = torch.fft.fftfreq(self.nx, d=self.dx, dtype=torch.float64) * 2 * np.pi
        ky = torch.fft.fftfreq(self.ny, d=self.dy, dtype=torch.float64) * 2 * np.pi
        kx, ky = torch.meshgrid(kx, ky, indexing="ij")
        self.K2 = (kx ** 2 + ky ** 2).to(dev).contiguous()
        nr_t = torch.as_tensor(np.asarray(nr), dtype=torch.float64, device=dev)
        self.Vn = ((self.n0 ** 2 - nr_t ** 2) / (2 * self.n0)).contiguous()

        # boundary: D's one-pixel zero ring (gp_solver.py lines 590 to 593) times the optional absorbing layer
        X = x_t[:, None].expand(self.nx, self.ny)
        Y = y_t[None, :].expand(self.nx, self.ny)
        edge = 0.5
        boundary = ((abs(X - x_t[0].item()) < edge) | (abs(X - x_t[-1].item()) < edge)
                    | (abs(Y - y_t[0].item()) < edge) | (abs(Y - y_t[-1].item()) < edge))
        mask = (~boundary).to(torch.float64) if edge_ring else torch.ones(self.nx, self.ny, dtype=torch.float64)
        self.edge_ring = bool(edge_ring)        # False only in test 0.4 (no boundary at all: N must be conserved)
        self.absorber_width_um = float(absorber_width_um or 0.0)
        self.absorber_strength = absorber_strength
        if self.absorber_width_um > 0.0:
            if absorber_strength is None or not float(absorber_strength) > 0.0:
                raise ValueError("absorber_width_um > 0 needs a positive absorber_strength")
            mask = mask * torch.exp(-self.dz * absorber_profile(x_t, y_t, self.absorber_width_um,
                                                                float(absorber_strength)))
        self.mask = mask.to(dev).contiguous()
        self.loss = (1.0 - self.mask ** 2).contiguous()
        self.track_absorbed = (self.absorber_width_um > 0.0) if track_absorbed is None else bool(track_absorbed)

        self.kerr_scale = float(kerr_scale)
        self.n2 = float(n2)
        self.kerr_coef = float(K0 * self.n2 * self.kerr_scale * self.dz)
        self.disorder = disorder
        self.update_every = int(disorder_update_steps)
        if self.update_every < 1:
            raise ValueError("disorder_update_steps must be >= 1")
        self.dn = None                               # dn of the current block, [nx, ny] float64 (None = no disorder)
        self.z_block = 0.0
        self.built_step = None                       # step at which the potential map was last built
        self.W = (self.Vn * (self.dz / 2)).contiguous()
        self.absorbed = torch.zeros((), dtype=torch.float64, device=dev)   # sum |phi|^2 (1 - mask^2), no dt dx dy

        # spectral absorber (module docstring); None = off, and then nothing below is used by the step
        self.spectral_on = spectral_absorber_THz is not None
        self.spectral_absorber_THz = None if spectral_absorber_THz is None else float(spectral_absorber_THz)
        self.spectral_absorber_strength = (None if spectral_absorber_strength is None
                                           else float(spectral_absorber_strength))
        self.f_edge_THz = 1.0 / (2.0 * self.dt)
        self.absorbed_spec = torch.zeros((), dtype=torch.float64, device=dev)   # sum |psi~|^2 (1 - g^2), raw
        self.spec_rate = np.zeros(self.nt)                                         # a_k, 1/um
        if self.spectral_on:
            fa, st = self.spectral_absorber_THz, self.spectral_absorber_strength
            if st is None or not st > 0.0:
                raise ValueError("spectral_absorber_THz needs a positive spectral_absorber_strength")
            if not 0.0 < fa < self.f_edge_THz:
                raise ValueError(f"spectral_absorber_THz = {fa} must lie in (0, f_edge = {self.f_edge_THz:.4f}) THz")
            df = np.abs(self.fv["Omega"]) / TWO_PI
            u = np.maximum(df - fa, 0.0) / (self.f_edge_THz - fa)
            self.spec_rate = st * u ** 2
            g = np.exp(-self.dz * self.spec_rate)
            self.spec_g_t = col(g)
            self.spec_loss_t = col(1.0 - g ** 2)
            self.k_pot_spec = _Kernel(_pot_spec_real, compile)

        self.k_pot = _Kernel(_pot_real, compile)
        self.k_lin = _Kernel(_lin_real, compile)
        self.k_kerr = _Kernel(_kerr_abs_real if self.track_absorbed else _kerr_real, compile)

    # -------------------------------------------------------------------------------------- pieces
    def rebuild(self, step):
        """Potential map of the block that starts at step `step` (D's rule: dn evaluated at z_b = step dz)."""
        self.built_step = int(step)
        if self.disorder is None:
            return
        self.z_block = step * self.dz
        self.dn = self.disorder.dn(self.z_block)
        self.W = ((self.Vn + self.dn) * (self.dz / 2)).contiguous()

    def carried(self, psi):
        """phi = K^(1/2) psi."""
        inten = psi.real.square() + psi.imag.square()
        return psi * torch.exp(1j * (0.5 * self.kerr_coef) * inten)

    def physical(self, phi):
        """psi = K^(-1/2) phi (|phi| = |psi|, so the half phase is the same function of either)."""
        inten = phi.real.square() + phi.imag.square()
        return phi * torch.exp(-1j * (0.5 * self.kerr_coef) * inten)

    def step(self, phi):
        pt = torch.fft.fft(phi, dim=-3)
        del phi
        if self.spectral_on:
            pt, a_spec = self.k_pot_spec(pt, self.kw_t, self.W, self.spec_g_t, self.spec_loss_t)
            self.absorbed_spec = self.absorbed_spec + a_spec
        else:
            pt = self.k_pot(pt, self.kw_t, self.W)
        ph = torch.fft.fft2(pt, dim=(-2, -1))
        del pt
        ph = self.k_lin(ph, self.av_t, self.bv_t, self.K2)
        pt = torch.fft.ifft2(ph, dim=(-2, -1))
        del ph
        pt = self.k_pot(pt, self.kw_t, self.W)
        phi = torch.fft.ifft(pt, dim=-3)
        del pt
        if self.track_absorbed:
            phi, a = self.k_kerr(phi, self.mask, self.kerr_coef, self.loss)
            self.absorbed = self.absorbed + a
        else:
            phi = self.k_kerr(phi, self.mask, self.kerr_coef)
        return phi

    def absorbed_energy(self):
        """Energy removed by the mask so far, W ps."""
        return float(self.absorbed.item()) * self.dt * self.dx * self.dy

    def absorbed_spectral_energy(self):
        """Energy removed by the spectral absorber so far, W ps (0 when it is off)."""
        return float(self.absorbed_spec.item()) * (self.dt / self.nt) * self.dx * self.dy

    # -------------------------------------------------------------------------------------- loop
    def run(self, phi, n_steps, start_step=0, output_every=None, on_save=None, checkpoint_every=None,
            on_checkpoint=None, progress=True, desc="split-step 3d"):
        """Advance the carried state phi from step `start_step` to `n_steps`.

        After step i the position is z = (i + 1) dz. on_save(z_um, step, phi) is called when (i + 1) is a multiple of
        output_every and at the last step; a True return value stops the run (edge rule). on_checkpoint(state) is
        called at the save points whose step is a multiple of checkpoint_every, at the last step and at a stop.
        Returns (phi, last_step, status) with status "done" or "edge_stop".
        """
        n_steps = int(n_steps)
        if start_step == 0 and self.built_step != 0:
            self.rebuild(0)
        it = range(int(start_step), n_steps)
        if progress:
            it = tqdm(it, desc=desc, mininterval=10.0, initial=int(start_step), total=n_steps)
        for i in it:
            if self.disorder is not None and i > 0 and i % self.update_every == 0:
                self.rebuild(i)
            phi = self.step(phi)
            j = i + 1
            if output_every and (j % output_every == 0 or j == n_steps):
                stop = bool(on_save(j * self.dz, j, phi)) if on_save is not None else False
                if on_checkpoint is not None and ((checkpoint_every and j % checkpoint_every == 0)
                                                  or j == n_steps or stop):
                    on_checkpoint(self.state(phi, j))
                if stop:
                    return phi, j, "edge_stop"
        return phi, n_steps, "done"

    def state(self, phi, step):
        """Everything needed to continue bit for bit from `step` (the carried field, not the physical one)."""
        return {"phi": phi.detach().cpu(), "step": int(step), "absorbed_raw": float(self.absorbed.item()),
                "absorbed_spec_raw": float(self.absorbed_spec.item()),
                "built_step": self.built_step,
                "W": self.W.cpu(), "dn": None if self.dn is None else self.dn.cpu(), "z_block": self.z_block,
                "disorder": None if self.disorder is None else self.disorder.state()}

    def load_state(self, st):
        """Restore the solver from state(); returns (phi on the device, step)."""
        dev = self.device
        self.absorbed = torch.tensor(st["absorbed_raw"], dtype=torch.float64, device=dev)
        self.absorbed_spec = torch.tensor(st.get("absorbed_spec_raw", 0.0), dtype=torch.float64, device=dev)
        self.W = st["W"].to(dev)
        self.dn = None if st["dn"] is None else st["dn"].to(dev)
        self.z_block = float(st["z_block"])
        self.built_step = st["built_step"]
        if self.disorder is not None:
            self.disorder.load_state(st["disorder"])
        return st["phi"].to(dev), int(st["step"])

    # -------------------------------------------------------------------------------------- diagnostics
    def conserved(self, psi, keep_spectrum=False):
        """N, M, M_scale, H and its parts, U for a physical field psi[..., nt, nx, ny] (sums over everything).

        M_scale = (dt/nt) dx dy sum |Omega_k| sum_xy |psi~|^2 is the scale against which a change of M is measured
        (M itself is close to 0 for a symmetric spectrum). With keep_spectrum, also returns psi~ = FFT_t psi and
        spec[..., nt] = sum_xy |psi~|^2.
        """
        dt, dxdy, nt = self.dt, self.dx * self.dy, self.nt
        inten = psi.real.square() + psi.imag.square()
        N = dt * dxdy * inten.sum().item()
        U = 0.5 * K0 * self.n2 * self.kerr_scale * dt * dxdy * inten.square().sum().item()
        del inten
        pt = torch.fft.fft(psi, dim=-3)
        it = pt.real.square() + pt.imag.square()
        spec = it.sum(dim=(-2, -1))                                        # [..., nt]
        spec_k = spec.reshape(-1, nt).sum(0)
        M = (dt / nt) * dxdy * float((self.Omega_t * spec_k).sum())
        Ms = (dt / nt) * dxdy * float((self.Omega_t.abs() * spec_k).sum())
        Vtot = self.Vn if self.dn is None else self.Vn + self.dn
        pot_k = (it * Vtot).sum(dim=(-2, -1)).reshape(-1, nt).sum(0)
        H_pot = (dt / nt) * dxdy * float((self.kw_t[:, 0, 0] * pot_k).sum())
        H_disp = (dt / nt) * dxdy * float((self.bracket_t * spec_k).sum())
        del it
        ph = torch.fft.fft2(pt, dim=(-2, -1))
        ih = ph.real.square() + ph.imag.square()
        kin_k = (ih * self.K2).sum(dim=(-2, -1)).reshape(-1, nt).sum(0)
        del ph, ih
        H_kin = (dt / nt) * (dxdy / (self.nx * self.ny)) * float((self.inv2k_t * kin_k).sum())
        out = {"N": N, "M": M, "M_scale": Ms, "U": U, "H_kin": H_kin, "H_pot": H_pot, "H_disp": H_disp,
               "H": H_kin + H_pot - H_disp - U}
        if keep_spectrum:
            out["psi_tilde"] = pt
            out["spec"] = spec
        return out


# ------------------------------------------------------------------------------------------------ recorder
class Recorder3D:
    """The saved quantities of PLAN_LEVEL_1 "Output npz" for a production run (no batch dimension).

    F_L      [M_g, nx, ny] Loewdin guided modes (real or complex) on the device, pixel-normalized
    betas15  the first 15 eigenvalues at omega0 (D's beta convention), S15 [15,15,15,15], gamma_eff (bundle conventions)
    xy_map_steps  steps at which sum_t |psi|^2 maps are kept; time_check False for pulse: cw
    """

    KEYS = ("z", "c_guided", "P15_t", "Hl15_t", "U15_t", "cw15_power", "spectrum", "side_x", "side_y", "energy",
            "energy_guided", "energy_15", "energy_absorbed", "energy_absorbed_spectral", "M", "M_scale", "H", "H_kin",
            "H_pot", "H_disp", "U", "edge_t", "edge_w", "edgepsd_t", "edgepsd_w")

    def __init__(self, solver, F_L, betas15, S15, gamma_eff, xy_map_steps=(), time_check=True,
                 edge_stop_fraction=1e-5, progress_print=True):
        self.s = solver
        dev = solver.device
        self.F = torch.as_tensor(F_L, device=dev).to(torch.complex128)
        self.Mg = int(self.F.shape[0])
        self.Fm = self.F.reshape(self.Mg, -1)
        self.betas15 = torch.as_tensor(np.asarray(betas15, np.float64), device=dev)
        self.S2 = torch.as_tensor(np.asarray(S15, np.complex128).reshape(225, 225), device=dev)
        self.gamma_eff = float(gamma_eff) * solver.kerr_scale
        self.xy_map_steps = set(int(s) for s in xy_map_steps)
        self.time_check = bool(time_check)
        self.edge_stop = float(edge_stop_fraction)
        self.mask_t = torch.as_tensor(edge_bins_t(solver.nt), device=dev)
        self.mask_w = torch.as_tensor(edge_bins_w(solver.nt), device=dev)
        # launch noise floor (1 photon per guided mode and bin), PLAN_LEVEL_0 "Resolution rule"
        hw = HBAR_W_PS2 * solver.fv["omega"]
        self.floor_t = self.Mg * float(hw.mean())                        # energy per time bin, W ps
        self.floor_w = torch.as_tensor(self.Mg * hw, device=dev)         # energy per frequency bin, W ps
        jy = solver.ny // 2
        self.y0_cols = (jy - 1, jy)                                      # the two columns next to y = 0
        self.x0_rows = (solver.nx // 2 - 1, solver.nx // 2)
        self.data = {k: [] for k in self.KEYS}
        self.xy_maps, self.xy_maps_z = [], []
        self.progress_print = progress_print

    def load(self, partial):
        """Continue from the arrays of a partial result (dict of numpy arrays with the KEYS)."""
        for k in self.KEYS:
            if k == "energy_absorbed_spectral" and k not in partial:      # a result written before the key existed
                self.data[k] = [0.0] * len(partial["z"])
            else:
                self.data[k] = list(partial[k])
        self.xy_maps = list(partial["xy_maps"])
        self.xy_maps_z = list(partial["xy_maps_z"])

    def record_phys(self, z_um, step, psi, absorbed, absorbed_spectral=0.0):
        s = self.s
        dt, dxdy, nt = s.dt, s.dx * s.dy, s.nt
        cons = s.conserved(psi, keep_spectrum=True)
        pt, spec = cons.pop("psi_tilde"), cons.pop("spec")
        # modal coefficients per time bin and per frequency bin (Loewdin guided basis at omega0)
        c = math.sqrt(dxdy) * (psi.reshape(nt, -1) @ self.Fm.conj().T)              # [nt, M_g]
        ct = math.sqrt(dxdy) * (pt.reshape(nt, -1) @ self.Fm[:15].conj().T)          # [nt, 15]
        del pt
        c15 = c[:, :15]
        f15 = c15.real.square() + c15.imag.square()
        P15 = f15.sum(-1)
        Hl15 = (f15 * self.betas15).sum(-1)
        A = (c15.conj()[:, :, None] * c15.conj()[:, None, :]).reshape(nt, 225)
        B = (c15[:, :, None] * c15[:, None, :]).reshape(nt, 225)
        U15 = 0.5 * self.gamma_eff * ((A @ self.S2) * B).sum(-1).real
        inten = psi.real.square() + psi.imag.square()                               # [nt, nx, ny]
        e_t = dt * dxdy * inten.sum(dim=(-2, -1))                                    # energy per time bin
        e_w = (dt / nt) * dxdy * spec                                                # energy per frequency bin
        tot_t, tot_w = float(e_t.sum()), float(e_w.sum())
        edge_t = float(e_t[self.mask_t].sum()) / tot_t
        edge_w = float(e_w[self.mask_w].sum()) / tot_w
        epsd_t = float(e_t[self.mask_t].mean()) / self.floor_t
        epsd_w = float(e_w[self.mask_w].mean()) / float(self.floor_w[self.mask_w].mean())
        Pxy = inten.sum(dim=0)                                                       # sum_t |psi|^2 [nx, ny]
        del inten
        side_x = 0.5 * (Pxy[:, self.y0_cols[0]] + Pxy[:, self.y0_cols[1]])
        side_y = 0.5 * (Pxy[self.x0_rows[0], :] + Pxy[self.x0_rows[1], :])
        d = self.data
        d["z"].append(float(z_um))
        d["c_guided"].append(c.cpu().numpy())
        d["P15_t"].append(P15.cpu().numpy())
        d["Hl15_t"].append(Hl15.cpu().numpy())
        d["U15_t"].append(U15.cpu().numpy())
        d["cw15_power"].append((ct.real.square() + ct.imag.square()).cpu().numpy())
        d["spectrum"].append(spec.cpu().numpy())
        d["side_x"].append(side_x.cpu().numpy())
        d["side_y"].append(side_y.cpu().numpy())
        d["energy"].append(cons["N"])
        d["energy_guided"].append(dt * float((c.real.square() + c.imag.square()).sum()))
        d["energy_15"].append(dt * float(P15.sum()))
        d["energy_absorbed"].append(float(absorbed))
        d["energy_absorbed_spectral"].append(float(absorbed_spectral))
        for k in ("M", "M_scale", "H", "H_kin", "H_pot", "H_disp", "U"):
            d[k].append(cons[k])
        d["edge_t"].append(edge_t)
        d["edge_w"].append(edge_w)
        d["edgepsd_t"].append(epsd_t)
        d["edgepsd_w"].append(epsd_w)
        if int(step) in self.xy_map_steps:
            self.xy_maps.append(Pxy.cpu().numpy())
            self.xy_maps_z.append(float(z_um))
        if self.progress_print:
            print(f"  z = {z_um / 1e6:8.4f} m  N = {cons['N']:.10e}  absorbed = {absorbed:.3e}  "
                  f"E15/N = {d['energy_15'][-1] / cons['N']:.6f}  H = {cons['H']:.10e}  "
                  f"edge_t = {edge_t:.2e}  edge_w = {edge_w:.2e}  psd_t/floor = {epsd_t:.2e}  "
                  f"psd_w/floor = {epsd_w:.2e}"
                  + (f"  absorbed_spectral = {absorbed_spectral:.3e}" if s.spectral_on else ""), flush=True)
        stop = edge_w > self.edge_stop or (self.time_check and edge_t > self.edge_stop)
        return stop

    def __call__(self, z_um, step, phi):
        return self.record_phys(z_um, step, self.s.physical(phi), self.s.absorbed_energy(),
                                self.s.absorbed_spectral_energy())

    def arrays(self):
        out = {k: np.asarray(v) for k, v in self.data.items()}
        nx, ny = self.s.nx, self.s.ny
        out["xy_maps"] = np.asarray(self.xy_maps) if self.xy_maps else np.zeros((0, nx, ny))
        out["xy_maps_z"] = np.asarray(self.xy_maps_z, dtype=np.float64)
        return out


# ------------------------------------------------------------------------------------------------ provenance
def code_sources(paths):
    """{file name: (sha256, text)} of the given source files, read now (the pattern of run_3m._common_sources)."""
    out = {}
    for p in paths:
        p = os.path.realpath(p)
        with open(p, "rb") as fh:
            raw = fh.read()
        out[os.path.relpath(p, os.path.dirname(HERE))] = (hashlib.sha256(raw).hexdigest(), raw.decode("utf-8"))
    return out


def environment_meta(device):
    """Host, GPU, versions, SLURM job, command line (no source text; see code_sources)."""
    dev = torch.device(device)
    return {"hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", ""),
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
            "platform": platform.platform(), "command_line": list(sys.argv), "cwd": os.getcwd(),
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def peak_memory_gb(device):
    dev = torch.device(device)
    return torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else float("nan")


def provenance_json(device, extra_files=(), run_seconds=None, params=None, seeds=None):
    """JSON string for the `meta` key of any npz written by common3d or a test: environment, sha256 and text of this
    module, of D's gp_solver.py and fibers.py, and of `extra_files`, run time, peak device memory."""
    files = [os.path.join(HERE, "model3d.py"), os.path.join(D_COMMON, "model2d.py"),
             os.path.join(D_COMMON, "fibers.py")] + list(extra_files)
    src = code_sources(files)
    meta = environment_meta(device)
    meta.update({"code_sha256": {k: v[0] for k, v in src.items()}, "code_source": {k: v[1] for k, v in src.items()},
                 "run_seconds": run_seconds, "peak_memory_GB": peak_memory_gb(device), "params": params,
                 "seeds": seeds})
    return json.dumps(meta, sort_keys=True, default=str)


def load_modes256(path, device=None, with_modes=True):
    """The modes256 npz as a dict of numpy arrays (and, with device, the Loewdin guided modes F_L as a tensor)."""
    d = dict(np.load(path, allow_pickle=True))
    if with_modes and device is not None:
        F = torch.as_tensor(d["modes"][d["guided_idx"]], dtype=torch.complex128, device=torch.device(device))
        U = torch.as_tensor(d["lowdin_U_guided"], dtype=torch.complex128, device=torch.device(device))
        d["F_L_t"] = torch.einsum("mn,nxy->mxy", U.conj(), F)         # F_L,m = sum_n conj(U)_mn F_n (D's convention)
    return d
