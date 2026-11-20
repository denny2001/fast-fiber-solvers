"""nlse3d/solver.py -- THE (x, y, t) solver: the composed split-step step on the F2 passes (docs/METHOD_3D.md).

nlse3d/run.py uses the scheme B1-FG at dz = 25 um. The aliases NLSESolver3D and make_solver at the end of this file
are the names of ComposedSolver3D and make_composed for users.

ComposedSolver3D is a subclass of FastSolver3DTL (lib/passes.py, solver F2). The parent constructor
builds every operator vector, map, mask, the disorder object and the absorbed-energy buffers. This class uses them and
replaces carried(), physical(), rebuild(), step(), state() and load_state(). The constructor keyword dz is the length
h of one composed step.

Schemes. K is the Kerr phase, P the potential phase and D the diffraction (linear) phase. A Strang substep of length s
is K(s/2) P(s/2) D(s) P(s/2) K(s/2). Adjacent Kerr factors merge into one pass.

    S2      production Strang step of length h (bitwise equal to F2 on the same input).
    B1-Y    Yoshida triple jump S2(w1 h) S2(w0 h) S2(w1 h), w1 = 1/(2 - 2^(1/3)), w0 = 1 - 2 w1.
    B1-H    harmonic-oscillator-exact (HO-exact) Strang step: the parabolic part c2 r^2 of Vn gets the coefficient
            a_k(s) = tan(Omega_k s/2)/Omega_k in each potential half step, and the diffraction gets
            sin(Omega_k s)/Omega_k in place of s. The rest of Vn, the disorder dn, the dispersion bracket and the Kerr
            phase keep the plain coefficients.
    B1-HY   Yoshida triple jump of B1-H.
    B1-FG   scheme 4A of S. A. Chin, Phys. Lett. A 226, 344 (1997), for the linear part, Kerr outside:
            K(h/2) P(h/6) D(h/2) P~(2h/3) D(h/2) P(h/6) K(h/2), with the force-gradient phase in P~.

Frequency bin k. Solver3D multiplies bin k by exp(-i kw_k (Vn + dn) s) in a potential step and by
exp(+i (b_k - K2/(2 k_k)) s) in a linear step, with kw_k = omega_k/c and k_k = k(omega_k). Thus bin k obeys
d psi/dz = -i H_k psi with H_k = K2/(2 k_k) + kw_k (Vn + dn) - b_k.

HO-exact coefficients (B1-H). Write Vn = c2 r^2 + V_rest (c2 from a least-squares fit of Vn over the unclipped core).
The HO part of H_k is K2/(2 k_k) + (1/2) k_k Omega_k^2 r^2 with

    Omega_k^2 = 2 kw_k c2 / k_k = 2 c2 / n_mat(omega_k).

kw_k enters through the potential factor kw_k c2 r^2, and k_k through the kinetic factor 1/(2 k_k). For nt = 1 and the
dispersion "D" (kw = k0, k = n0 k0), Omega = sqrt(2 c2/n0) is the single-frequency value of B1.0proxy_screen.md. The
product P(a_k) D(b_k) P(a_k) of the HO part is the exact HO map of length s if b_k = sin(Omega_k s)/Omega_k and
a_k = tan(Omega_k s/2)/Omega_k (B1.0proxy_screen.md, section "Derivation of B1-H"). The potential phase of a half
step is

    theta = kw_k (s/2) (Vn + dn) + u_k c2 r^2,      u_k = kw_k (a_k - s/2).

The second term is the correction. With Omega_k -> 0 it vanishes, and the step is S2. The linear pass uses
bv_k = sin(Omega_k s)/(2 k_k Omega_k) in place of s/(2 k_k). The bracket term av_k = b_k s keeps its coefficient.

Force gradient (B1-FG). For exp(eps (T + V)) Chin 4A is exp(eps V/6) exp(eps T/2) exp(2 eps V~/3) exp(eps T/2)
exp(eps V/6) with V~ = V + (eps^2/48) [V, [T, V]]. Here eps = -i h, T = K2/(2 k_k) - b_k and V = kw_k (Vn + dn).
[V, [T, V]] = |grad V|^2 / k_k. The phase of the middle potential pass is thus

    theta = kw_k (2h/3) (Vn + dn) + u_k G,      u_k = -(h^3/72) kw_k^2 / k_k,      G = |grad(Vn + dn)|^2.

G is computed on the grid with second-order central differences (torch.gradient, edge order 2) at each rebuild of
the disorder map. Central differences are exact for the quadratic and quartic terms of the core expression of Vn.
Test 0.7composition_units item 8 measures the error against the analytic core gradient and the spectral gradient
of dn.

Absorbers (PLAN_B_LEVEL_1 section 3). The parent mask is ring exp(-h a(x, y)) and the parent spectral factor is
exp(-h a_k), because dz = h. The mask and its absorbed-energy sum act once per composed step, in the merged boundary
Kerr pass. The spectral factor and its sum act once per composed step, in the first potential pass. The one-pixel
zero ring is part of the mask, as in the reference.

Carried field. phi = K(w_c) psi, with w_c the first Kerr weight of the scheme (h/2, or w1 h/2 for B1-Y and B1-HY).
physical() removes the same phase. The boundary Kerr pass uses the merged weight (h, or w1 h). The constant table
_consts of the parent (index 1, the Kerr coefficient) is replaced by the boundary value.

Disorder. The map is evaluated only at block starts z_b = j block_um (block_um = 250 um). The constructor requires
that h divides block_um and sets disorder_update_steps = block_um / h. It wraps disorder.dn with an assertion, so any
call at another z raises an AssertionError before the disorder object draws a knot.

Kernels. The one-term potential passes, the linear passes and the Kerr passes call the F2 and F1 Triton kernels
(fast3d) with per-pass coefficient tensors. The two-term potential passes (B1-H, B1-HY, the middle pass of B1-FG) use
the kernels of this file. Each is the F2 or F1 potential kernel with the extra term u_t R_xy in the phase. The method
torch_step() is a plain torch implementation of the same composed step for the unit tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAST3D = os.path.join(HERE, "lib")
if FAST3D not in sys.path:
    sys.path.insert(0, FAST3D)
import kernels as f1                                                         # noqa: E402
import passes as f2                                                          # noqa: E402
from kernels import g3, _rem, libdevice                                     # noqa: E402

import triton                                                                # noqa: E402
import triton.language as tl                                                 # noqa: E402

SCHEMES = ("S2", "B1-Y", "B1-H", "B1-HY", "B1-FG")
W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
W0 = 1.0 - 2.0 * W1
BLOCK_UM = 250.0
FFTS_PER_STEP = {"S2": 4, "B1-H": 4, "B1-Y": 12, "B1-HY": 12, "B1-FG": 6}
SOLVER_PATH = "bfast.composed triton (F2 passes)"


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _pot2_tr_kernel(x_ptr, o_ptr, kw_ptr, w_ptr, u_ptr, r_ptr, g_ptr, loss_ptr, c_ptr, part_ptr,
                    NT: tl.constexpr, NXY: tl.constexpr, BT: tl.constexpr, BXY: tl.constexpr,
                    T2F: tl.constexpr, SPEC: tl.constexpr, SCALE: tl.constexpr):
    """Two-term potential pass with a layout change: a exp(-i theta), theta = (kw_t W_xy + u_t R_xy) mod 2 pi.

    The layout, the tiles, the scale and the spectral factor are those of passes._pot_tr_kernel."""
    pxy = tl.program_id(0).to(tl.int64)
    pt = tl.program_id(1).to(tl.int64)
    pb = tl.program_id(2).to(tl.int64)
    base = pb * (2 * NT * NXY)
    xy = pxy * BXY + tl.arange(0, BXY).to(tl.int64)
    t = pt * BT + tl.arange(0, BT).to(tl.int64)
    mxy = xy < NXY
    mt = t < NT
    ct = tl.arange(0, 2 * BT).to(tl.int64)
    cxy = tl.arange(0, 2 * BXY).to(tl.int64)
    rows_t = (pt * (2 * BT) + ct) < 2 * NT
    rows_xy = (pxy * (2 * BXY) + cxy) < 2 * NXY
    kw1 = tl.load(kw_ptr + t, mask=mt, other=0.0)
    w1 = tl.load(w_ptr + xy, mask=mxy, other=0.0)
    u1 = tl.load(u_ptr + t, mask=mt, other=0.0)
    r1 = tl.load(r_ptr + xy, mask=mxy, other=0.0)
    if T2F:
        src = base + xy[:, None] * (2 * NT) + pt * (2 * BT) + ct[None, :]
        v = tl.load(x_ptr + src, mask=mxy[:, None] & rows_t[None, :], other=0.0)
        ar, ai = tl.split(tl.reshape(v, (BXY, BT, 2)))
        kw = kw1[None, :]
        w = w1[:, None]
        u = u1[None, :]
        r = r1[:, None]
        m = mxy[:, None] & mt[None, :]
    else:
        src = base + t[:, None] * (2 * NXY) + pxy * (2 * BXY) + cxy[None, :]
        v = tl.load(x_ptr + src, mask=mt[:, None] & rows_xy[None, :], other=0.0)
        ar, ai = tl.split(tl.reshape(v, (BT, BXY, 2)))
        kw = kw1[:, None]
        w = w1[None, :]
        u = u1[:, None]
        r = r1[None, :]
        m = mt[:, None] & mxy[None, :]
    if SCALE:
        sc = tl.load(c_ptr + 2)
        ar = ar * sc
        ai = ai * sc
    two_pi = tl.load(c_ptr)
    th = _rem(kw * w + u * r, two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    if SPEC:
        g1 = tl.load(g_ptr + t, mask=mt, other=0.0)
        l1 = tl.load(loss_ptr + t, mask=mt, other=0.0)
        if T2F:
            g = g1[None, :]
            ls = l1[None, :]
        else:
            g = g1[:, None]
            ls = l1[:, None]
        c = g * c
        s = g * s
        inten = ar * ar + ai * ai
        part = tl.sum(tl.sum(tl.where(m, inten * ls, 0.0), axis=1), axis=0)
        slot = (pb * tl.num_programs(1) + pt) * tl.num_programs(0) + pxy
        tl.store(part_ptr + slot, tl.load(part_ptr + slot) + part)
    orr = ar * c + ai * s
    oi = ai * c - ar * s
    o3 = tl.permute(tl.join(orr, oi), (1, 0, 2))
    if T2F:
        o = tl.reshape(o3, (BT, 2 * BXY))
        dst = base + t[:, None] * (2 * NXY) + pxy * (2 * BXY) + cxy[None, :]
        tl.store(o_ptr + dst, o, mask=mt[:, None] & rows_xy[None, :])
    else:
        o = tl.reshape(o3, (BXY, 2 * BT))
        dst = base + xy[:, None] * (2 * NT) + pt * (2 * BT) + ct[None, :]
        tl.store(o_ptr + dst, o, mask=mxy[:, None] & rows_t[None, :])


@triton.jit
def _pot2_kernel(x_ptr, o_ptr, kw_ptr, w_ptr, u_ptr, r_ptr, c_ptr, N,
                 NT: tl.constexpr, NX: tl.constexpr, NY: tl.constexpr, ST: tl.constexpr, SX: tl.constexpr,
                 SY: tl.constexpr, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    """Two-term potential pass without a layout change (memory order of the input):
    a exp(-i theta), theta = (kw_t W_xy + u_t R_xy) mod 2 pi. SCALE: the input is a s2 first."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    o2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m2 = o2 < 2 * N
    v = tl.load(x_ptr + o2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BLOCK, 2)))
    if SCALE:
        sc = tl.load(c_ptr + 2)
        ar = ar * sc
        ai = ai * sc
    t = (idx // ST) % NT
    xy = ((idx // SX) % NX) * NY + (idx // SY) % NY
    kw = tl.load(kw_ptr + t, mask=m, other=0.0)
    w = tl.load(w_ptr + xy, mask=m, other=0.0)
    u = tl.load(u_ptr + t, mask=m, other=0.0)
    r = tl.load(r_ptr + xy, mask=m, other=0.0)
    two_pi = tl.load(c_ptr)
    th = _rem(kw * w + u * r, two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    orr = ar * c + ai * s
    oi = ai * c - ar * s
    tl.store(o_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)


# ------------------------------------------------------------------------------------------------ scheme table
def scheme_table(scheme, h):
    """The composed step of length h as a list of blocks and the Kerr weights (all floats are float64).

    Each block is a list of operations between one FFT along t and the next inverse FFT along t:
        ("P", c, ho_s, fg)   potential: theta = kw_k c (Vn + dn) + u_k R. ho_s: HO correction of a substep of
                             length ho_s (R = c2 r^2). fg: force-gradient coefficient (R = G). Both None or 0: no R.
        ("D", s, ho_s)       linear: av_k = b_k s, bv_k = s/(2 k_k), or sin(Omega_k ho_s)/(2 k_k Omega_k).
    kerr: {"carry": w_c, "between": [weights of the Kerr passes between blocks], "boundary": merged weight}.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    h = float(h)

    def strang(s, ho):
        return [("P", s / 2, s if ho else None, 0.0), ("D", s, s if ho else None), ("P", s / 2, s if ho else None, 0.0)]
    if scheme in ("S2", "B1-H"):
        return {"blocks": [strang(h, scheme == "B1-H")], "kerr": {"carry": h / 2, "between": [], "boundary": h}}
    if scheme in ("B1-Y", "B1-HY"):
        ho = scheme == "B1-HY"
        return {"blocks": [strang(w * h, ho) for w in (W1, W0, W1)],
                "kerr": {"carry": W1 * h / 2, "between": [(W1 + W0) * h / 2, (W0 + W1) * h / 2], "boundary": W1 * h}}
    return {"blocks": [[("P", h / 6, None, 0.0), ("D", h / 2, None), ("P", 2 * h / 3, None, -h ** 3 / 72),
                        ("D", h / 2, None), ("P", h / 6, None, 0.0)]],
            "kerr": {"carry": h / 2, "between": [], "boundary": h}}


def ho_fit(Vn, x, y, rmax=None):
    """Least-squares fit Vn = v0 + c2 r^2 over the unclipped core (B1.0proxy_screen.setup).

    Without rmax the core is the set of points with Vn < max(Vn) (1 - 1e-12), that is the points that the clip of
    fibers.index_profile leaves unchanged. With rmax the core is r <= rmax. Returns a dict (numpy floats)."""
    V = Vn.detach().cpu().numpy() if torch.is_tensor(Vn) else np.asarray(Vn)
    X, Y = np.meshgrid(np.asarray(x, np.float64), np.asarray(y, np.float64), indexing="ij")
    r2 = X ** 2 + Y ** 2
    core = (r2 <= rmax ** 2) if rmax is not None else (V < V.max() * (1 - 1e-12))
    A = np.stack([np.ones(core.sum()), r2[core]], 1)
    (v0, c2), *_ = np.linalg.lstsq(A, V[core], rcond=None)
    res = V[core] - (v0 + c2 * r2[core])
    return {"v0": float(v0), "c2": float(c2), "n_core_points": int(core.sum()),
            "core_radius_max": float(np.sqrt(r2[core].max())), "res_rms": float(res.std()),
            "res_max": float(np.abs(res).max()), "rmax": rmax}


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=repr).encode()).hexdigest()


def code_hashes():
    """sha256 of the source files that define the composed step."""
    files = [os.path.join(HERE, "solver.py"), os.path.join(FAST3D, "kernels.py"),
             os.path.join(FAST3D, "passes.py"), os.path.join(FAST3D, "model3d.py")]
    out = {}
    for p in files:
        with open(p, "rb") as fh:
            out[os.path.relpath(p, ROOT)] = hashlib.sha256(fh.read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ solver
class ComposedSolver3D(f2.FastSolver3DTL):
    """Track B composed solver. Keywords: scheme (one of SCHEMES), block_um (250), ho_rmax (None: the clip rule of
    ho_fit), ho_c2 (None: fit), and every keyword of Solver3D. dz is the composed step h.

    Attributes added to those of FastSolver3DTL:
        scheme, table (scheme_table), fit (HO fit), Omega_k (numpy [nt]), table_sha (sha256 of the coefficients),
        dn_calls (list of the z of every disorder evaluation), fast_steps, solver_path.
    """

    def __init__(self, scheme="S2", block_um=BLOCK_UM, ho_rmax=None, ho_c2=None, **kwargs):
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
        h = float(kwargs["dz"])
        ue = int(round(float(block_um) / h))
        if ue < 1 or ue * h != float(block_um):
            raise ValueError(f"dz = {h} um must divide block_um = {block_um} um")
        if "disorder_update_steps" in kwargs and int(kwargs["disorder_update_steps"]) != ue:
            raise ValueError(f"disorder_update_steps must be block_um/dz = {ue}, got {kwargs['disorder_update_steps']}")
        kwargs["disorder_update_steps"] = ue
        super().__init__(**kwargs)
        self.scheme = scheme
        self.block_um = float(block_um)
        self.h = h
        self.table = scheme_table(scheme, h)
        self.solver_path = SOLVER_PATH
        dev = self.device
        fv = self.fv
        # HO fit and Omega_k (module docstring)
        self.fit = ho_fit(self.Vn, self.x.numpy(), self.y.numpy(), rmax=ho_rmax)
        if ho_c2 is not None:
            self.fit["c2"] = float(ho_c2)
        c2 = self.fit["c2"]
        self.Omega_k = np.sqrt(2.0 * fv["kw"] * c2 / fv["kofw"])
        X = self.x[:, None].expand(self.nx, self.ny)
        Y = self.y[None, :].expand(self.nx, self.ny)
        self.R_ho = (c2 * (X ** 2 + Y ** 2)).to(dev).contiguous()               # c2 r^2 [nx, ny]
        self.G = None                                                          # |grad(Vn + dn)|^2 (B1-FG)
        # per-pass coefficient vectors (numpy float64, then device tensors)
        vec = lambda v: torch.as_tensor(np.ascontiguousarray(v, np.float64), device=dev)
        self.passes = []
        need_G = False
        for blk in self.table["blocks"]:
            row = []
            for op in blk:
                if op[0] == "P":
                    _, c, ho_s, fg = op
                    u = None
                    rmap = None
                    if ho_s is not None:
                        a = np.tan(self.Omega_k * ho_s / 2) / self.Omega_k
                        if not np.all(np.abs(self.Omega_k * ho_s) < math.pi):
                            raise ValueError(f"|Omega_k s| >= pi for s = {ho_s}")
                        u, rmap = fv["kw"] * (a - ho_s / 2), "R_ho"
                    elif fg != 0.0:
                        u, rmap = fg * fv["kw"] ** 2 / fv["kofw"], "G"
                        need_G = True
                    row.append({"op": "P", "c": float(c), "u": None if u is None else vec(u), "rmap": rmap,
                                "u_np": None if u is None else np.asarray(u)})
                else:
                    _, s, ho_s = op
                    av = fv["bracket"] * s
                    bv = fv["inv2k"] * (np.sin(self.Omega_k * ho_s) / self.Omega_k if ho_s is not None else s)
                    row.append({"op": "D", "s": float(s), "av": vec(av), "bv": vec(bv), "av_np": av, "bv_np": bv})
            self.passes.append(row)
        self.need_G = need_G
        # Kerr coefficients: coef(w) = ((K0 n2) kerr_scale) w, the association of Solver3D.kerr_coef
        kunit = lambda w: float(g3.K0 * self.n2 * self.kerr_scale * w)
        kt = self.table["kerr"]
        self.carry_coef = kunit(kt["carry"])
        self.boundary_coef = kunit(kt["boundary"])
        if scheme in ("S2", "B1-H", "B1-FG"):
            assert self.boundary_coef == self.kerr_coef and self.carry_coef == 0.5 * self.kerr_coef
        self.between_coef = [kunit(w) for w in kt["between"]]
        if dev.type == "cuda":
            mk = lambda coef: torch.tensor([g3.TWO_PI, coef, 1.0 / float(self.nx * self.ny), 1.0 / float(self.nt)],
                                           dtype=torch.float64, device=dev)
            self._consts = mk(self.boundary_coef)                     # the parent's table, boundary Kerr weight
            self._consts_between = [mk(c) for c in self.between_coef]
            self._ones = torch.ones(self.nx * self.ny, dtype=torch.float64, device=dev)
        self.kerr_coef_boundary = self.boundary_coef
        self.table_sha = _sha({"scheme": scheme, "h": h, "table": self.table, "c2": c2,
                               "Omega_k": self.Omega_k.tolist(), "carry": self.carry_coef,
                               "boundary": self.boundary_coef, "between": self.between_coef,
                               "u": [[None if p.get("u_np") is None else p["u_np"].tolist() for p in row]
                                     for row in self.passes],
                               "bv": [[p["bv_np"].tolist() for p in row if p["op"] == "D"] for row in self.passes]})
        # disorder: evaluate only at block starts
        self.dn_calls = []
        if self.disorder is not None:
            orig = self.disorder.dn
            blk_um = self.block_um
            calls = self.dn_calls

            def guarded_dn(z_um, _orig=orig):
                q = float(z_um) / blk_um
                if q != math.floor(q):
                    raise AssertionError(f"Disorder3D.dn called at z = {z_um!r} um, not a block start "
                                         f"(multiple of {blk_um} um)")
                calls.append(float(z_um))
                return _orig(z_um)
            self.disorder.dn = guarded_dn
        self.Wc = {}
        self._build_maps()

    # -------------------------------------------------------------------------------------- maps
    def _build_maps(self):
        """W_c = (Vn + dn) c for every potential coefficient c of the table, and G for B1-FG."""
        V = self.Vn if self.dn is None else self.Vn + self.dn
        cs = sorted({p["c"] for row in self.passes for p in row if p["op"] == "P"})
        self.Wc = {c: (V * c).contiguous() for c in cs}
        if self.need_G:
            gx, gy = torch.gradient(V, spacing=(self.dx, self.dy), edge_order=2)
            self.G = (gx.square() + gy.square()).contiguous()

    def rebuild(self, step):
        """Disorder map of the block that starts at step `step`. z_b = step h must be a block start."""
        z = int(step) * self.dz
        q = z / self.block_um
        if q != math.floor(q):
            raise AssertionError(f"rebuild at step {step} (z = {z} um) is not a block start")
        super().rebuild(step)
        self._build_maps()

    # -------------------------------------------------------------------------------------- carried variable
    def carried(self, psi):
        """phi = K(w_c) psi as a T field."""
        inten = psi.real.square() + psi.imag.square()
        return f2.to_T(psi * torch.exp(1j * self.carry_coef * inten), self.device)

    def physical(self, phi):
        """psi = K(-w_c) phi (|phi| = |psi|)."""
        inten = phi.real.square() + phi.imag.square()
        return phi * torch.exp(-1j * self.carry_coef * inten)

    # -------------------------------------------------------------------------------------- checkpoints
    def state(self, phi, step):
        st = super().state(phi, step)
        st.update(scheme=self.scheme, composed_dz=self.dz, table_sha=self.table_sha)
        return st

    def load_state(self, st):
        sch = st.get("scheme")
        if sch is None:
            if not (self.scheme == "S2"):
                raise ValueError(f"a state without a scheme (reference, F1 or F2) cannot load into scheme {self.scheme}")
        elif sch != self.scheme or float(st.get("composed_dz")) != self.dz or st.get("table_sha") != self.table_sha:
            raise ValueError(f"state of scheme {sch} at dz {st.get('composed_dz')} cannot load into scheme "
                             f"{self.scheme} at dz {self.dz}")
        out = super().load_state(st)
        self._build_maps()
        return out

    # -------------------------------------------------------------------------------------- passes
    def _pot(self, x, p, mode, spectral, scaled):
        """Potential pass p on x. mode "t2f" (T in, F out), "f2t" (F in, T out) or "f2f" (F in place)."""
        W = self.Wc[p["c"]].reshape(-1)
        two = p["u"] is not None
        R = None if not two else (self.R_ho if p["rmap"] == "R_ho" else self.G).reshape(-1)
        if mode == "f2f":
            if spectral:
                raise RuntimeError("the spectral factor acts only in a transposing first pass")
            st, sx, sy = self._layout(x)
            n = x.numel()
            nb = triton.cdiv(n, f1.BLOCK)
            if two:
                _pot2_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(x), self._kw, W, p["u"], R,
                                    self._consts, n, NT=self.nt, NX=self.nx, NY=self.ny, ST=st, SX=sx, SY=sy,
                                    BLOCK=f1.BLOCK, SCALE=bool(scaled), num_warps=f1.NUM_WARPS)
            else:
                f1._pot_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(x), self._kw, W, self._dummy,
                                      self._dummy, self._consts, self._dummy, n, NT=self.nt, NX=self.nx, NY=self.ny,
                                      ST=st, SX=sx, SY=sy, BLOCK=f1.BLOCK, SPEC=False, SCALE=bool(scaled),
                                      num_warps=f1.NUM_WARPS)
            return x
        t2f = mode == "t2f"
        b = self._check(x, "T" if t2f else "F")
        out = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device) if t2f else \
            f2.empty_T(tuple(x.shape), x.dtype, x.device)
        bt, bxy, nw = self.tile
        nxy = self.nx * self.ny
        grid = (triton.cdiv(nxy, bxy), triton.cdiv(self.nt, bt), b)
        if spectral:
            if not self.spectral_on:
                raise RuntimeError("spectral pass requested but the spectral absorber is off")
            g, gl, part = self._g, self._gloss, self._parts("_spec_parts", grid[0] * grid[1] * grid[2])
        else:
            g, gl, part = self._dummy, self._dummy, self._dummy
        if two:
            _pot2_tr_kernel[grid](torch.view_as_real(x), torch.view_as_real(out), self._kw, W, p["u"], R, g, gl,
                                  self._consts, part, NT=self.nt, NXY=nxy, BT=bt, BXY=bxy, T2F=bool(t2f),
                                  SPEC=bool(spectral), SCALE=bool(scaled), num_warps=nw)
        else:
            f2._pot_tr_kernel[grid](torch.view_as_real(x), torch.view_as_real(out), self._kw, W, g, gl, self._consts,
                                    part, NT=self.nt, NXY=nxy, BT=bt, BXY=bxy, T2F=bool(t2f), SPEC=bool(spectral),
                                    SCALE=bool(scaled), num_warps=nw)
        return out

    def _lin(self, x, p):
        """Linear pass p on x, in place (the F1 kernel with the coefficient vectors of p)."""
        st, sx, sy = self._layout(x)
        n = x.numel()
        f1._lin_kernel[(triton.cdiv(n, f1.BLOCK),)](torch.view_as_real(x), torch.view_as_real(x), p["av"], p["bv"],
                                                    self._K2, self._consts, n, NT=self.nt, NX=self.nx, NY=self.ny,
                                                    ST=st, SX=sx, SY=sy, BLOCK=f1.BLOCK, num_warps=f1.NUM_WARPS)
        return x

    def _kerr(self, x, j):
        """Kerr pass after block j, out of place, input scale 1/nt. The last block: merged boundary weight, mask
        and absorbed sum. Other blocks: the weight between blocks, no mask."""
        _, sx, sy = self._layout(x)
        out = self._out(x, False)
        n = x.numel()
        nb = triton.cdiv(n, f1.BLOCK)
        if j == len(self.passes) - 1:
            consts, mask, loss, track = self._consts, self._mask, self._loss, self.track_absorbed
        else:
            consts, mask, loss, track = self._consts_between[j], self._ones, self._dummy, False
        part = self._parts("_abs_parts", nb) if track else self._dummy
        f1._kerr_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(out), mask, loss, consts, part, n,
                               NX=self.nx, NY=self.ny, SX=sx, SY=sy, BLOCK=f1.BLOCK, SUM=bool(track),
                               SCALE=True, num_warps=f1.NUM_WARPS)
        return out

    # -------------------------------------------------------------------------------------- step
    def _fast_step(self, phi):
        for j, row in enumerate(self.passes):
            A = torch.fft.fft(phi, dim=-3)                                     # T
            del phi
            X = self._pot(A, row[0], "t2f", spectral=(j == 0 and self.spectral_on), scaled=False)   # F
            del A
            last = len(row) - 1
            for k in range(1, len(row), 2):
                B = torch.fft.fft2(X, dim=(-2, -1))                            # F
                del X
                self._check(B, "F")
                B = self._lin(B, row[k])
                X = torch.fft.ifft2(B, dim=(-2, -1), norm="forward")           # F
                del B
                X = self._pot(X, row[k + 1], "f2t" if k + 1 == last else "f2f", spectral=False, scaled=True)
            B = torch.fft.ifft(X, dim=-3, norm="forward")                      # T
            del X
            self._check(B, "T")
            phi = self._kerr(B, j)
            del B
        return phi

    def step(self, phi):
        """One composed step of length h of the carried T field. Returns a new T tensor."""
        out = self._fast_step(phi)
        self.fast_steps += 1
        return out

    # -------------------------------------------------------------------------------------- torch reference
    def torch_step(self, phi):
        """The same composed step in plain torch complex arithmetic (contiguous [.., nt, nx, ny]). The absorbed
        sums go to the attributes torch_absorbed and torch_absorbed_spec (raw sums). For the unit tests."""
        if not hasattr(self, "torch_absorbed"):
            self.torch_absorbed, self.torch_absorbed_spec = 0.0, 0.0
        x = phi.contiguous()
        kw = self.kw_t
        TP = g3.TWO_PI
        for j, row in enumerate(self.passes):
            A = torch.fft.fft(x, dim=-3)
            for k, p in enumerate(row):
                if p["op"] == "P":
                    th = kw * self.Wc[p["c"]]
                    if p["u"] is not None:
                        R = self.R_ho if p["rmap"] == "R_ho" else self.G
                        th = th + p["u"][:, None, None] * R
                    th = torch.remainder(th, TP)
                    if j == 0 and k == 0 and self.spectral_on:
                        inten = A.real.square() + A.imag.square()
                        self.torch_absorbed_spec += float((inten * self.spec_loss_t).sum())
                        A = A * self.spec_g_t
                    A = A * torch.complex(torch.cos(th), -torch.sin(th))
                else:
                    B = torch.fft.fft2(A, dim=(-2, -1))
                    th = torch.remainder(p["av"][:, None, None] - p["bv"][:, None, None] * self.K2, TP)
                    A = torch.fft.ifft2(B * torch.complex(torch.cos(th), torch.sin(th)), dim=(-2, -1))
            x = torch.fft.ifft(A, dim=-3)
            inten = x.real.square() + x.imag.square()
            if j == len(self.passes) - 1:
                coef, mask = self.boundary_coef, self.mask
                if self.track_absorbed:
                    self.torch_absorbed += float((inten * self.loss).sum())
            else:
                coef, mask = self.between_coef[j], None
            th = torch.remainder(inten * coef, TP)
            f = torch.complex(torch.cos(th), torch.sin(th))
            x = x * (f if mask is None else f * mask)
        return x

    # -------------------------------------------------------------------------------------- record
    def describe(self):
        """JSON-ready description of the scheme, coefficients and versions."""
        return {"scheme": self.scheme, "h_um": self.h, "table": self.table, "fit": self.fit,
                "Omega_k_min": float(self.Omega_k.min()), "Omega_k_max": float(self.Omega_k.max()),
                "Omega_k_carrier": float(self.Omega_k[0]), "carry_coef": self.carry_coef,
                "boundary_coef": self.boundary_coef, "between_coef": self.between_coef, "table_sha": self.table_sha,
                "block_um": self.block_um, "update_every": self.update_every, "ffts_per_step": FFTS_PER_STEP[self.scheme],
                "code_sha256": code_hashes(), "torch": torch.__version__, "triton": triton.__version__,
                "cuda": torch.version.cuda, "solver_path": self.solver_path}


def make_composed(scheme, p, md, dev, dz=None, record_disorder=False, **over):
    """ComposedSolver3D for the task parameters p, built as equivlib.make_solver builds a solver (own Disorder3D with
    the seed of p). dz overrides p["dz"]. Keyword overrides go to the constructor."""
    R0_um = float(g3.fibersD.PROFILES[p["fiber"]]["R0"])
    disorder = None
    if p["disorder_type"] is not None:
        disorder = g3.Disorder3D(p["disorder_type"], p["disorder_rms"], p["disorder_lperp_um"], p["disorder_lz_um"],
                                 R0_um, dev, seed=p["seed"], record=record_disorder)
    dispersion = p["dispersion"] if p["time_coupling"] else "uncoupled"
    kw = dict(nt=p["nt"], dt=p["dt_ps"], dz=float(dz if dz is not None else p["dz"]), x=md["x"], y=md["y"],
              nr=md["nr"], lam00=float(md["lam00"]), dk1=float(md["dk1"]), device=dev, dispersion=dispersion,
              kerr_scale=p["kerr_scale"], disorder=disorder, absorber_width_um=p["absorber_width_um"],
              absorber_strength=p["absorber_strength"], compile=False,
              sellmeier_range_check=p["sellmeier_range_check"], spectral_absorber_THz=p["spectral_absorber_THz"],
              spectral_absorber_strength=p["spectral_absorber_strength"])
    kw.update(over)
    return ComposedSolver3D(scheme=scheme, **kw)


# Names for users (the same objects).
NLSESolver3D = ComposedSolver3D
make_solver = make_composed
