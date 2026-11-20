"""nlse3d/lib/passes.py -- solver F2 (FastSolver3DTL): the passes of kernels.py with the time-last memory layout.

FastSolver3DTL is a subclass of FastSolver3D (lib/kernels.py, solver F1). It keeps the step order, the
arithmetic of every pass, the operators, the disorder object and the absorbed-energy buffers of F1. It changes only
the memory layout of the field between the fast Fourier transforms (FFTs).

Layout names. "T" is the time-last memory layout: the memory of [nx, ny, nt] in row-major order. "F" is the
time-first memory layout: the memory of [nt, nx, ny] in row-major order. Every field that this class gives to a caller
has the reference index order [nt, nx, ny]. A T field is a permuted view of [nx, ny, nt] memory.

The torch FFT puts the transformed axes last in memory. Thus the FFT along t always returns a T field, and the FFT2 in
(x, y) always returns an F field. The FFTs are fastest for these inputs: the FFT along t on a T field, and the FFT2 on
an F field (MICROBENCH.md group 2). F1 gives the FFT2 a T field and the inverse FFT along t an F field. F2 changes
the two potential passes so that each pass also transposes the field:

    1. A = FFT along t of the carried T field (torch, no scale). A is T.
    2. Potential pass T -> F, with the spectral absorber factor and its sum if the absorber is on.
    3. B = FFT2 in (x, y) of the F field. B is F.
    4. Linear pass on B, in place (the F1 kernel).
    5. A = inverse FFT2 with norm="forward". A is F. Potential pass F -> T, with the input scale 1/(nx ny).
    6. B = inverse FFT along t with norm="forward". B is T. Kerr and mask pass with the input scale 1/nt, out of
       place (the F1 kernel). The output is the new carried T field.

The transposing passes use the expressions of the F1 potential kernel for every element. Each program of a pass
handles one tile of BT time bins and BXY (x, y) points. It loads the tile with contiguous rows, computes the phase,
cosine and sine one time per complex element, and stores the tile with contiguous rows in the other layout. Each
program owns one slot of the spectral sum buffer, so a pass uses no atomic operations and is bitwise repeatable.

The cuFFT plans differ from those of the reference, so an F2 step agrees with the reference to round-off, not bit for
bit. carried(), load_state() and step() return T fields. physical() returns a T field in the index order [nt, nx, ny].
state() writes the field as a contiguous [nt, nx, ny] CPU tensor, the layout of a reference checkpoint.
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import kernels as f1                                                         # noqa: E402
from kernels import g3, _rem, libdevice, LIBDEVICE_SOURCE                   # noqa: E402,F401

import triton                                                                # noqa: E402
import triton.language as tl                                                 # noqa: E402

# ------------------------------------------------------------------------------------------------ settings
TILE_T = 16                     # time bins per tile of a transposing pass (test 0.4kernel_units_tl item 4 scan)
TILE_XY = 16                    # (x, y) points per tile
TILE_WARPS = 4
CHUNK_BYTES = 1 << 30           # size of one chunk of the layout change in state() and load_state()
SOLVER_PATH_FAST = "fast3d.F2 triton time-last"
SOLVER_PATH_FALLBACK = f1.SOLVER_PATH_FALLBACK
FALLBACK_ENV = f1.FALLBACK_ENV
# The linear pass works in place and the Kerr pass out of place, as in F1 (test 0.3kernel_units item 4). A transposing
# pass cannot work in place.
INPLACE = {"lin": f1.INPLACE["lin"], "kerr": f1.INPLACE["kerr"]}


# ------------------------------------------------------------------------------------------------ kernel
@triton.jit
def _pot_tr_kernel(x_ptr, o_ptr, kw_ptr, w_ptr, g_ptr, loss_ptr, c_ptr, part_ptr,
                   NT: tl.constexpr, NXY: tl.constexpr, BT: tl.constexpr, BXY: tl.constexpr,
                   T2F: tl.constexpr, SPEC: tl.constexpr, SCALE: tl.constexpr):
    """Potential pass with a layout change: a exp(-i theta), theta = (kw_t W_xy) mod 2 pi.

    T2F: input T, output F. Otherwise input F, output T. SPEC: factor g_t and the sum of |a|^2 loss_t into the slot
    of the program. SCALE: the input is a s2 first. c_ptr holds [2 pi, kerr_coef, s2, st]. Grid: (xy tiles, t tiles,
    batch). The arithmetic is that of kernels._pot_kernel.
    """
    pxy = tl.program_id(0).to(tl.int64)
    pt = tl.program_id(1).to(tl.int64)
    pb = tl.program_id(2).to(tl.int64)
    base = pb * (2 * NT * NXY)
    xy = pxy * BXY + tl.arange(0, BXY).to(tl.int64)
    t = pt * BT + tl.arange(0, BT).to(tl.int64)
    mxy = xy < NXY
    mt = t < NT
    ct = tl.arange(0, 2 * BT).to(tl.int64)            # float64 column inside a T row (contiguous time bins)
    cxy = tl.arange(0, 2 * BXY).to(tl.int64)          # float64 column inside an F row (contiguous (x, y) points)
    rows_t = (pt * (2 * BT) + ct) < 2 * NT
    rows_xy = (pxy * (2 * BXY) + cxy) < 2 * NXY
    kw1 = tl.load(kw_ptr + t, mask=mt, other=0.0)
    w1 = tl.load(w_ptr + xy, mask=mxy, other=0.0)
    if T2F:
        # tile [BXY, BT]: rows are (x, y) points, columns are time bins
        src = base + xy[:, None] * (2 * NT) + pt * (2 * BT) + ct[None, :]
        v = tl.load(x_ptr + src, mask=mxy[:, None] & rows_t[None, :], other=0.0)
        ar, ai = tl.split(tl.reshape(v, (BXY, BT, 2)))
        kw = kw1[None, :]
        w = w1[:, None]
        m = mxy[:, None] & mt[None, :]
    else:
        # tile [BT, BXY]: rows are time bins, columns are (x, y) points
        src = base + t[:, None] * (2 * NXY) + pxy * (2 * BXY) + cxy[None, :]
        v = tl.load(x_ptr + src, mask=mt[:, None] & rows_xy[None, :], other=0.0)
        ar, ai = tl.split(tl.reshape(v, (BT, BXY, 2)))
        kw = kw1[:, None]
        w = w1[None, :]
        m = mt[:, None] & mxy[None, :]
    if SCALE:
        sc = tl.load(c_ptr + 2)
        ar = ar * sc
        ai = ai * sc
    two_pi = tl.load(c_ptr)
    th = _rem(kw * w, two_pi)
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


# ------------------------------------------------------------------------------------------------ layout helpers
def _dims(x):
    """(batch, nt, nx, ny) of a field [nt, nx, ny] or [batch, nt, nx, ny]."""
    if x.dim() == 3:
        return 1, x.shape[0], x.shape[1], x.shape[2]
    if x.dim() == 4:
        return tuple(x.shape)
    raise RuntimeError(f"fast3d F2 needs a field [nt, nx, ny] or [batch, nt, nx, ny], got shape {tuple(x.shape)}")


def strides_T(x):
    """Element strides of a T field with the shape of x (batch outermost)."""
    b, nt, nx, ny = _dims(x)
    s = (1, ny * nt, nt)
    return s if x.dim() == 3 else (nt * nx * ny,) + s


def strides_F(x):
    """Element strides of an F field (contiguous [.., nt, nx, ny]) with the shape of x."""
    b, nt, nx, ny = _dims(x)
    s = (nx * ny, ny, 1)
    return s if x.dim() == 3 else (nt * nx * ny,) + s


def _same(x, strides):
    """True if x has these strides on every axis of size above 1."""
    return all(n == 1 or a == b for n, a, b in zip(x.shape, x.stride(), strides))


def is_T(x):
    return _same(x, strides_T(x))


def is_F(x):
    return _same(x, strides_F(x))


def empty_T(shape, dtype, device):
    """An empty T field with the index order of shape [.., nt, nx, ny]."""
    if len(shape) == 3:
        nt, nx, ny = shape
        return torch.empty((nx, ny, nt), dtype=dtype, device=device).permute(2, 0, 1)
    b, nt, nx, ny = shape
    return torch.empty((b, nx, ny, nt), dtype=dtype, device=device).permute(0, 3, 1, 2)


def _t_chunks(nt, per_bin_bytes):
    k = max(1, CHUNK_BYTES // max(1, per_bin_bytes))
    for i in range(0, nt, k):
        yield slice(i, min(nt, i + k))


def to_T(x, device):
    """The field x [.., nt, nx, ny] (any layout, any device) as a T field on device. The copy goes in chunks of time
    bins, so the device holds one field plus one chunk. Exact: a copy changes no value."""
    if x.device == torch.device(device) and is_T(x):
        return x
    out = empty_T(tuple(x.shape), x.dtype, device)
    per = x[..., 0, :, :].numel() * x.element_size()
    for sl in _t_chunks(x.shape[-3], per):
        out[..., sl, :, :].copy_(x[..., sl, :, :].to(device))
    return out


def to_F_cpu(x):
    """The field x [.., nt, nx, ny] as a contiguous CPU tensor. Each chunk of time bins becomes contiguous on the
    device of x first, so the device holds one field plus one chunk."""
    out = torch.empty(tuple(x.shape), dtype=x.dtype, device="cpu")
    per = x[..., 0, :, :].numel() * x.element_size()
    for sl in _t_chunks(x.shape[-3], per):
        out[..., sl, :, :].copy_(x[..., sl, :, :].contiguous().cpu())
    return out


# ------------------------------------------------------------------------------------------------ solver
class FastSolver3DTL(f1.FastSolver3D):
    """Candidate F2. The constructor takes the keywords of Solver3D and passes all of them to it.

    Attributes added to those of FastSolver3D:
        tile          (TILE_T, TILE_XY, TILE_WARPS) of the transposing passes
    fast_steps counts the steps that the Triton path ran. solver_path is "fast3d.F2 triton time-last", or
    "reference fallback" after a fallback step.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.solver_path = SOLVER_PATH_FAST
        self.tile = (TILE_T, TILE_XY, TILE_WARPS)

    # -------------------------------------------------------------------------------------- layout of the field
    def carried(self, psi):
        """phi = K^(1/2) psi (the reference arithmetic) as a T field."""
        return to_T(super().carried(psi), self.device)

    def state(self, phi, step):
        """The state of the reference, with the same keys. The field is a contiguous [nt, nx, ny] CPU tensor."""
        st = super().state(phi[..., :0, :, :], step)              # folds the sums. The field goes below.
        st["phi"] = to_F_cpu(phi.detach())
        return st

    def load_state(self, st):
        """Restore a state of the reference, F1 or F2. Returns (T field on the device, step)."""
        phi, step = super().load_state(dict(st, phi=st["phi"][..., :0, :, :]))
        return to_T(st["phi"], self.device), step

    # -------------------------------------------------------------------------------------- passes
    def _check(self, x, layout):
        if x.dtype != torch.complex128 or x.device.type != "cuda":
            raise RuntimeError(f"fast3d F2 pass needs a complex128 CUDA tensor, got {x.dtype} on {x.device}")
        b, nt, nx, ny = _dims(x)
        if (nt, nx, ny) != (self.nt, self.nx, self.ny):
            raise RuntimeError(f"fast3d F2 pass needs shape [.., {self.nt}, {self.nx}, {self.ny}], "
                               f"got {tuple(x.shape)}")
        ok = is_T(x) if layout == "T" else is_F(x)
        if not ok:
            raise RuntimeError(f"fast3d F2 pass needs a {layout} field, got shape {tuple(x.shape)} "
                               f"strides {x.stride()}")
        return b

    def pot_pass_tr(self, x, t2f, spectral=False, scaled=False):
        """Potential pass with a layout change. t2f: T input, F output. Otherwise F input, T output. spectral: also
        the factor g and the spectral sum. scaled: input scale s2 = 1/(nx ny). Returns a new tensor."""
        b = self._check(x, "T" if t2f else "F")
        if t2f:
            out = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
        else:
            out = empty_T(tuple(x.shape), x.dtype, x.device)
        bt, bxy, nw = self.tile
        nxy = self.nx * self.ny
        grid = (triton.cdiv(nxy, bxy), triton.cdiv(self.nt, bt), b)
        W = self.W.reshape(-1)                                 # read at every call: rebuild() replaces it
        if not W.is_contiguous() or W.dtype != torch.float64:
            W = W.contiguous().to(torch.float64)
        if spectral:
            if not self.spectral_on:
                raise RuntimeError("spectral pass requested but the spectral absorber is off")
            g, gl, part = self._g, self._gloss, self._parts("_spec_parts", grid[0] * grid[1] * grid[2])
        else:
            g, gl, part = self._dummy, self._dummy, self._dummy
        _pot_tr_kernel[grid](torch.view_as_real(x), torch.view_as_real(out), self._kw, W, g, gl, self._consts, part,
                             NT=self.nt, NXY=nxy, BT=bt, BXY=bxy, T2F=bool(t2f), SPEC=bool(spectral),
                             SCALE=bool(scaled), num_warps=nw)
        return out

    # -------------------------------------------------------------------------------------- step
    def _fast_step(self, phi):
        A = torch.fft.fft(phi, dim=-3)                                         # T
        Af = self.pot_pass_tr(A, t2f=True, spectral=self.spectral_on, scaled=False)
        del A
        B = torch.fft.fft2(Af, dim=(-2, -1))                                   # F
        del Af
        self._check(B, "F")
        B = self.lin_pass(B, inplace=INPLACE["lin"])
        A = torch.fft.ifft2(B, dim=(-2, -1), norm="forward")                   # F
        del B
        At = self.pot_pass_tr(A, t2f=False, spectral=False, scaled=True)
        del A
        B = torch.fft.ifft(At, dim=-3, norm="forward")                         # T
        del At
        self._check(B, "T")
        return self.kerr_pass(B, scaled=True, inplace=INPLACE["kerr"])

    def step(self, phi):
        """One split step of the carried field. Returns a new T tensor."""
        try:
            out = self._fast_step(phi)
        except Exception as exc:
            if os.environ.get(FALLBACK_ENV, "") != "1":
                raise
            print(f"WARNING: fast3d F2 step failed ({type(exc).__name__}: {exc}); reference step "
                  f"({FALLBACK_ENV}=1)", flush=True)
            self.solver_path = SOLVER_PATH_FALLBACK
            return g3.Solver3D.step(self, phi)
        self.fast_steps += 1
        return out
