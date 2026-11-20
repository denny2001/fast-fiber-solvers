"""nlse3d/lib/kernels.py -- the Triton passes of the (x, y, t) step and the bitwise solver F1 (FastSolver3D).

FastSolver3D is a subclass of the reference Solver3D (lib/model3d.py). The parent constructor builds
every operator vector, map, mask and the disorder object. This class uses them unchanged and replaces only step().

One step, in the order of the reference:
    1. A = FFT along t (torch, no scale).
    2. Potential pass on A. If the spectral absorber is on, the pass also applies g_k and adds |A|^2 (1 - g_k^2).
    3. B = FFT2 in (x, y) (torch).
    4. Linear pass on B.
    5. A = inverse FFT2 with norm="forward" (no 1/n). Potential pass with the input scale s2 = 1/(nx ny).
    6. B = inverse FFT along t with norm="forward". Kerr and mask pass with the input scale st = 1/nt.
       If the absorbed energy is tracked, the pass adds |phi|^2 (1 - mask^2) to a buffer.
    7. Return the output of the Kerr pass.

Layout of the carried field (constructor keyword match_ref_layout, default True). The inverse FFT along t returns a
field with the time axis last in memory (the T layout). The compiled reference Kerr kernel writes a contiguous
[nt, nx, ny] field (the F layout). cuFFT selects its plan from the strides of the input, and each plan has its own small
norm bias (test 0.5fft_gain_drift). Thus the layout of the carried field changes the FFT along t of the next step.
    match_ref_layout=True: the Kerr pass reads T and writes F (the tiled transposing kernel _kerr_tr_kernel). The
        carried field has the strides of the reference, and the trajectory is bitwise equal to the reference.
    match_ref_layout=False: the Kerr pass writes the layout of its input (T). One step is bitwise equal to the
        reference, but a trajectory is not (test 0.6trajectory_bitwise).

Each Triton pass gives one complex element to each thread position. The passes walk the memory of the field in
order. They compute the time index and the (x, y) index of each element from the strides of the tensor. This is
necessary because a torch FFT along t returns its result with the time axis last in memory. Each pass computes its phase, cosine and sine one
time for each complex element. The phase expressions are those of the reference kernels. A pass that applies a scale
first computes fl(a s), then uses the scaled value. This is the arithmetic of torch, which multiplies by 1/n after
cuFFT. The sums of the absorbers go to per-block float64 buffers. Each block owns one slot, so the passes use no atomic
operations and each run is bitwise repeatable. The buffers persist across steps. The solver reduces them only when it
reports the absorbed energy or writes a state.

The environment variable FAST3D_ALLOW_FALLBACK=1 lets a failed fast step run the reference step. Without it, a
failure raises the exception. The attribute fast_steps counts the fast steps, and solver_path names the path that ran.
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF_COMMON3D = HERE                             # model3d.py is in this folder
if REF_COMMON3D not in sys.path:
    sys.path.insert(0, REF_COMMON3D)
import model3d as g3                                                         # noqa: E402  (the name driver.py uses)

import triton                                                                # noqa: E402
import triton.language as tl                                                 # noqa: E402

try:                                                    # the public path first, the torch inductor path second
    from triton.language.extra import libdevice                              # noqa: E402
    LIBDEVICE_SOURCE = "triton.language.extra"
except ImportError:  # pragma: no cover
    from torch._inductor.runtime.triton_helpers import libdevice             # noqa: E402
    LIBDEVICE_SOURCE = "torch._inductor.runtime.triton_helpers"

# ------------------------------------------------------------------------------------------------ settings
BLOCK = 256                     # complex elements per program (MICROBENCH.md group 3 scan)
NUM_WARPS = 4
SOLVER_PATH_FAST = "fast3d.F1 triton"
SOLVER_PATH_FALLBACK = "reference fallback"
FALLBACK_ENV = "FAST3D_ALLOW_FALLBACK"
# True: the pass writes into its input. False: the pass writes a new tensor. Test 0.3kernel_units item 4 measured
# both forms at S_prod = [10240, 256, 256] on an H200, and this table holds the faster form of each pass.
INPLACE = {"pot1": True, "lin": True, "pot2": True, "kerr": False}
# Tile of the transposing Kerr pass (match_ref_layout=True): time bins, (x, y) points, warps.
KERR_TILE = (16, 16, 4)


# ------------------------------------------------------------------------------------------------ kernels
# ROUNDING. The compiler may fuse a product and a sum into one fused multiply-add (FMA), and it chooses which product
# to fuse. The reference kernels are inductor Triton kernels with FMA fusion on. A diagnostic test on an H200 compared
# variants of each expression with the inductor kernels bit for bit. The forms below gave zero differing numbers:
#   linear:  theta and the real part as written, imaginary part fma(ar, s, ai c)
#   Kerr:    intensity fma(ar, ar, ai ai), real part as written, imaginary part fma(ar, mi, ai mr)
# Written as ar s + ai c, the compiler fuses the other product, and up to 16 % of the numbers differ by about one ulp.
@triton.jit
def _rem(x, b):
    """torch.remainder(x, b) as inductor lowers it: Triton frem, then add b if the signs differ."""
    r = x % b
    cond = (r != 0) & ((r < 0) != (b < 0))
    return tl.where(cond, r + b, r)


@triton.jit
def _mul(a, b):
    """a b rounded once, with the parallel thread execution (PTX) instruction mul.rn.f64.

    The compiler cannot fuse this product into an FMA."""
    return tl.inline_asm_elementwise("mul.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True,
                                     pack=1)


@triton.jit
def _pot_kernel(x_ptr, o_ptr, kw_ptr, w_ptr, g_ptr, loss_ptr, c_ptr, part_ptr, N,
                NT: tl.constexpr, NX: tl.constexpr, NY: tl.constexpr, ST: tl.constexpr, SX: tl.constexpr,
                SY: tl.constexpr, BLOCK: tl.constexpr, SPEC: tl.constexpr, SCALE: tl.constexpr):
    """Potential pass: a exp(-i theta), theta = (kw_t W_xy) mod 2 pi. SPEC: factor g_t and the sum of |a|^2 loss_t.
    SCALE: the input is a s2 first. c_ptr holds [2 pi, kerr_coef, s2, st]."""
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
    two_pi = tl.load(c_ptr)
    th = _rem(kw * w, two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    if SPEC:
        g = tl.load(g_ptr + t, mask=m, other=0.0)
        ls = tl.load(loss_ptr + t, mask=m, other=0.0)
        c = g * c
        s = g * s
        inten = ar * ar + ai * ai
        part = tl.sum(tl.where(m, inten * ls, 0.0), axis=0)
        tl.store(part_ptr + pid, tl.load(part_ptr + pid) + part)
    orr = ar * c + ai * s
    oi = ai * c - ar * s
    tl.store(o_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)


@triton.jit
def _lin_kernel(x_ptr, o_ptr, av_ptr, bv_ptr, k2_ptr, c_ptr, N,
                NT: tl.constexpr, NX: tl.constexpr, NY: tl.constexpr, ST: tl.constexpr, SX: tl.constexpr,
                SY: tl.constexpr, BLOCK: tl.constexpr):
    """Linear pass: a exp(+i theta), theta = (av_t - bv_t K2_xy) mod 2 pi."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    o2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m2 = o2 < 2 * N
    v = tl.load(x_ptr + o2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BLOCK, 2)))
    t = (idx // ST) % NT
    xy = ((idx // SX) % NX) * NY + (idx // SY) % NY
    av = tl.load(av_ptr + t, mask=m, other=0.0)
    bv = tl.load(bv_ptr + t, mask=m, other=0.0)
    k2 = tl.load(k2_ptr + xy, mask=m, other=0.0)
    two_pi = tl.load(c_ptr)
    th = _rem(av - bv * k2, two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    orr = ar * c - ai * s
    oi = tl.fma(ar, s, _mul(ai, c))                    # the rounding of the inductor kernel (see ROUNDING below)
    tl.store(o_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)


@triton.jit
def _kerr_kernel(x_ptr, o_ptr, mask_ptr, loss_ptr, c_ptr, part_ptr, N,
                 NX: tl.constexpr, NY: tl.constexpr, SX: tl.constexpr, SY: tl.constexpr,
                 BLOCK: tl.constexpr, SUM: tl.constexpr, SCALE: tl.constexpr):
    """Kerr and mask pass: mask_xy exp(+i theta) a, theta = (|a|^2 kerr_coef) mod 2 pi. SCALE: the input is a st
    first. SUM: add the sum of |a|^2 loss_xy to the slot of the block."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    o2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m2 = o2 < 2 * N
    v = tl.load(x_ptr + o2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BLOCK, 2)))
    if SCALE:
        sc = tl.load(c_ptr + 3)
        ar = ar * sc
        ai = ai * sc
    xy = ((idx // SX) % NX) * NY + (idx // SY) % NY
    mk = tl.load(mask_ptr + xy, mask=m, other=0.0)
    two_pi = tl.load(c_ptr)
    coef = tl.load(c_ptr + 1)
    inten = tl.fma(ar, ar, _mul(ai, ai))               # the rounding of the inductor kernel (see ROUNDING below)
    th = _rem(_mul(inten, coef), two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    mr = _mul(mk, c)
    mi = _mul(mk, s)
    orr = ar * mr - ai * mi
    oi = tl.fma(ar, mi, _mul(ai, mr))
    tl.store(o_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)
    if SUM:
        ls = tl.load(loss_ptr + xy, mask=m, other=0.0)
        part = tl.sum(tl.where(m, inten * ls, 0.0), axis=0)
        tl.store(part_ptr + pid, tl.load(part_ptr + pid) + part)


@triton.jit
def _kerr_tr_kernel(x_ptr, o_ptr, mask_ptr, loss_ptr, c_ptr, part_ptr,
                    NT: tl.constexpr, NXY: tl.constexpr, BT: tl.constexpr, BXY: tl.constexpr,
                    SUM: tl.constexpr, SCALE: tl.constexpr):
    """Kerr and mask pass with a layout change: input T (memory of [.., nx, ny, nt]), output F (memory of
    [.., nt, nx, ny]). The arithmetic of each element is that of _kerr_kernel. Grid: (xy tiles, t tiles, batch).
    SUM: add the sum of |a|^2 loss_xy of the tile to the slot of the program."""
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
    # tile [BXY, BT]: rows are (x, y) points, columns are time bins
    src = base + xy[:, None] * (2 * NT) + pt * (2 * BT) + ct[None, :]
    v = tl.load(x_ptr + src, mask=mxy[:, None] & rows_t[None, :], other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BXY, BT, 2)))
    if SCALE:
        sc = tl.load(c_ptr + 3)
        ar = ar * sc
        ai = ai * sc
    mk = tl.load(mask_ptr + xy, mask=mxy, other=0.0)[:, None]
    two_pi = tl.load(c_ptr)
    coef = tl.load(c_ptr + 1)
    inten = tl.fma(ar, ar, _mul(ai, ai))
    th = _rem(_mul(inten, coef), two_pi)
    c = libdevice.cos(th)
    s = libdevice.sin(th)
    mr = _mul(mk, c)
    mi = _mul(mk, s)
    orr = ar * mr - ai * mi
    oi = tl.fma(ar, mi, _mul(ai, mr))
    o3 = tl.permute(tl.join(orr, oi), (1, 0, 2))      # [BT, BXY, 2]
    o = tl.reshape(o3, (BT, 2 * BXY))
    dst = base + t[:, None] * (2 * NXY) + pxy * (2 * BXY) + cxy[None, :]
    tl.store(o_ptr + dst, o, mask=mt[:, None] & rows_xy[None, :])
    if SUM:
        ls = tl.load(loss_ptr + xy, mask=mxy, other=0.0)[:, None]
        m = mxy[:, None] & mt[None, :]
        part = tl.sum(tl.sum(tl.where(m, inten * ls, 0.0), axis=1), axis=0)
        slot = (pb * tl.num_programs(1) + pt) * tl.num_programs(0) + pxy
        tl.store(part_ptr + slot, tl.load(part_ptr + slot) + part)


# ------------------------------------------------------------------------------------------------ solver
class FastSolver3D(g3.Solver3D):
    """Candidate F1. The constructor takes the keywords of Solver3D and passes all of them to it. The keyword
    match_ref_layout (default True) selects the Kerr pass that writes the layout of the reference (module docstring).

    Attributes added to those of Solver3D:
        fast_steps        number of steps that the Triton path ran
        solver_path       "fast3d.F1 triton", or "reference fallback" after a fallback step
        match_ref_layout  True: the carried field is F after each step, as in the reference. False: it is T.
    The attributes absorbed and absorbed_spec keep their reference meaning (raw sums, 0-d float64 tensors). Each read
    adds the pending per-block buffer to the stored scalar.
    """

    def __init__(self, match_ref_layout=True, **kwargs):
        self._abs_parts = None
        self._spec_parts = None
        super().__init__(**kwargs)
        self.match_ref_layout = bool(match_ref_layout)
        self.kerr_tile = KERR_TILE
        self.fast_steps = 0
        self.solver_path = SOLVER_PATH_FAST
        self.libdevice_source = LIBDEVICE_SOURCE
        if self.device.type == "cuda":
            nxy = self.nx * self.ny
            # every scalar goes through a float64 tensor (Triton turns a Python float argument into float32)
            self._consts = torch.tensor([g3.TWO_PI, self.kerr_coef, 1.0 / float(nxy), 1.0 / float(self.nt)],
                                        dtype=torch.float64, device=self.device)
            self._kw = self.kw_t.reshape(-1).contiguous()
            self._av = self.av_t.reshape(-1).contiguous()
            self._bv = self.bv_t.reshape(-1).contiguous()
            self._K2 = self.K2.reshape(-1).contiguous()
            self._mask = self.mask.reshape(-1).contiguous()
            self._loss = self.loss.reshape(-1).contiguous()
            if self.spectral_on:
                self._g = self.spec_g_t.reshape(-1).contiguous()
                self._gloss = self.spec_loss_t.reshape(-1).contiguous()
            self._dummy = torch.zeros(1, dtype=torch.float64, device=self.device)

    # -------------------------------------------------------------------------------------- absorbed sums
    @property
    def absorbed(self):
        """Raw sum of |phi|^2 (1 - mask^2): the stored scalar plus the pending per-block buffer."""
        base = self.__dict__["_absorbed_base"]
        p = self.__dict__.get("_abs_parts")
        return base if p is None else base + p.sum()

    @absorbed.setter
    def absorbed(self, value):
        self.__dict__["_absorbed_base"] = value
        p = self.__dict__.get("_abs_parts")
        if p is not None:
            p.zero_()

    @property
    def absorbed_spec(self):
        """Raw sum of |psi~|^2 (1 - g^2): the stored scalar plus the pending per-block buffer."""
        base = self.__dict__["_absorbed_spec_base"]
        p = self.__dict__.get("_spec_parts")
        return base if p is None else base + p.sum()

    @absorbed_spec.setter
    def absorbed_spec(self, value):
        self.__dict__["_absorbed_spec_base"] = value
        p = self.__dict__.get("_spec_parts")
        if p is not None:
            p.zero_()

    def fold_sums(self):
        """Add each per-block buffer to its stored scalar and set the buffer to zero."""
        if self._abs_parts is not None:
            self.__dict__["_absorbed_base"] = self.__dict__["_absorbed_base"] + self._abs_parts.sum()
            self._abs_parts.zero_()
        if self._spec_parts is not None:
            self.__dict__["_absorbed_spec_base"] = self.__dict__["_absorbed_spec_base"] + self._spec_parts.sum()
            self._spec_parts.zero_()

    def pending_sums(self):
        """(absorbed, spectral) sums of the per-block buffers only, as floats (for the unit tests)."""
        a = 0.0 if self._abs_parts is None else float(self._abs_parts.sum().item())
        s = 0.0 if self._spec_parts is None else float(self._spec_parts.sum().item())
        return a, s

    def clear_pending(self):
        """Set both per-block buffers to zero, without a change of the stored scalars (for the unit tests)."""
        for p in (self._abs_parts, self._spec_parts):
            if p is not None:
                p.zero_()

    def _parts(self, name, nblocks):
        """The per-block buffer `name` with nblocks slots. If the field size changes, the solver folds the old buffer first."""
        p = getattr(self, name)
        if p is None or p.numel() != nblocks:
            if p is not None:
                self.fold_sums()
            p = torch.zeros(nblocks, dtype=torch.float64, device=self.device)
            setattr(self, name, p)
        return p

    def absorbed_energy(self):
        """Energy removed by the mask so far, W ps."""
        return float(self.absorbed.item()) * self.dt * self.dx * self.dy

    def absorbed_spectral_energy(self):
        """Energy removed by the spectral absorber so far, W ps (0 when it is off)."""
        return float(self.absorbed_spec.item()) * (self.dt / self.nt) * self.dx * self.dy

    def state(self, phi, step):
        """The state of the reference, with the same keys. The solver folds the buffers first."""
        self.fold_sums()
        return super().state(phi, step)

    def load_state(self, st):
        """Restore the state of the reference format. The setters set the buffers to zero."""
        return super().load_state(st)

    # -------------------------------------------------------------------------------------- passes
    def _layout(self, x):
        """Layout constants (ST, SX, SY) of x [..., nt, nx, ny]: the element strides of the t, x and y axes.

        x must be a complex128 CUDA tensor whose elements fill one dense block of memory in some axis order. A torch
        FFT along t returns such a tensor with the time axis last in memory. The kernels walk the memory in order and
        compute the t and (x, y) indices from these strides. For a contiguous tensor this is t = (k // (nx ny)) % nt.
        """
        if x.dtype != torch.complex128 or x.device.type != "cuda":
            raise RuntimeError(f"fast3d pass needs a complex128 CUDA tensor, got {x.dtype} on {x.device}")
        if x.dim() < 3 or tuple(x.shape[-3:]) != (self.nt, self.nx, self.ny):
            raise RuntimeError(f"fast3d pass needs shape [..., {self.nt}, {self.nx}, {self.ny}], got {tuple(x.shape)}")
        expected = 1
        for d in sorted(range(x.dim()), key=lambda d: x.stride(d)):
            if x.shape[d] == 1:
                continue
            if x.stride(d) != expected:
                raise RuntimeError(f"fast3d pass needs a dense tensor, got shape {tuple(x.shape)} "
                                   f"strides {x.stride()}")
            expected *= x.shape[d]
        st, sx, sy = (x.stride(-3) if self.nt > 1 else 1), (x.stride(-2) if self.nx > 1 else 1), \
            (x.stride(-1) if self.ny > 1 else 1)
        return st, sx, sy

    def _out(self, x, inplace):
        if inplace:
            return x
        out = torch.empty_like(x)                              # keeps the strides of a dense tensor
        if out.stride() != x.stride():
            raise RuntimeError(f"empty_like changed the strides {x.stride()} -> {out.stride()}")
        return out

    def pot_pass(self, x, spectral=False, scaled=False, inplace=True):
        """Potential pass on x [..., nt, nx, ny]. spectral: also the factor g and the spectral sum. scaled: input
        scale s2 = 1/(nx ny). Returns the output tensor (x itself if inplace)."""
        st, sx, sy = self._layout(x)
        out = self._out(x, inplace)
        n = x.numel()
        nb = triton.cdiv(n, BLOCK)
        W = self.W.reshape(-1)                                 # read at every call: rebuild() replaces it
        if not W.is_contiguous() or W.dtype != torch.float64:
            W = W.contiguous().to(torch.float64)
        if spectral:
            if not self.spectral_on:
                raise RuntimeError("spectral pass requested but the spectral absorber is off")
            g, gl, part = self._g, self._gloss, self._parts("_spec_parts", nb)
        else:
            g, gl, part = self._dummy, self._dummy, self._dummy
        _pot_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(out), self._kw, W, g, gl, self._consts, part,
                           n, NT=self.nt, NX=self.nx, NY=self.ny, ST=st, SX=sx, SY=sy, BLOCK=BLOCK,
                           SPEC=bool(spectral), SCALE=bool(scaled), num_warps=NUM_WARPS)
        return out

    def lin_pass(self, x, inplace=False):
        """Linear pass on x [..., nt, kx, ky]."""
        st, sx, sy = self._layout(x)
        out = self._out(x, inplace)
        n = x.numel()
        _lin_kernel[(triton.cdiv(n, BLOCK),)](torch.view_as_real(x), torch.view_as_real(out), self._av, self._bv,
                                              self._K2, self._consts, n, NT=self.nt, NX=self.nx, NY=self.ny, ST=st,
                                              SX=sx, SY=sy, BLOCK=BLOCK, num_warps=NUM_WARPS)
        return out

    def kerr_pass(self, x, scaled=True, inplace=True):
        """Kerr and mask pass on x [..., nt, nx, ny]. scaled: input scale st = 1/nt. If track_absorbed, the pass adds
        |phi|^2 (1 - mask^2) to the absorbed buffer."""
        _, sx, sy = self._layout(x)
        out = self._out(x, inplace)
        n = x.numel()
        nb = triton.cdiv(n, BLOCK)
        part = self._parts("_abs_parts", nb) if self.track_absorbed else self._dummy
        _kerr_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(out), self._mask, self._loss, self._consts,
                            part, n, NX=self.nx, NY=self.ny, SX=sx, SY=sy, BLOCK=BLOCK,
                            SUM=bool(self.track_absorbed), SCALE=bool(scaled), num_warps=NUM_WARPS)
        return out

    def _layout_name(self, x):
        """"F" if x is a dense F field, else "T" if x is a dense T field, else None (axes of size 1 are ignored)."""
        nt, nx, ny = self.nt, self.nx, self.ny
        tail_f, tail_t = (nx * ny, ny, 1), (1, ny * nt, nt)
        lead = (nt * nx * ny,) if x.dim() == 4 else ()
        for name, tail in (("F", tail_f), ("T", tail_t)):
            if all(n == 1 or a == b for n, a, b in zip(x.shape, x.stride(), lead + tail)):
                return name
        return None

    def kerr_pass_ref_layout(self, x, scaled=True):
        """Kerr and mask pass that writes a new F field (contiguous [.., nt, nx, ny]), the layout of the reference
        Kerr kernel. A T input goes through the transposing kernel. An F input goes through _kerr_kernel. The
        arithmetic of each element is the same in both kernels. scaled: input scale st = 1/nt. If track_absorbed, the
        pass adds |phi|^2 (1 - mask^2) to the absorbed buffer."""
        self._layout(x)                                        # dtype, device, shape and density checks
        if x.dim() not in (3, 4):
            raise RuntimeError(f"fast3d Kerr pass needs a field [nt, nx, ny] or [batch, nt, nx, ny], "
                               f"got shape {tuple(x.shape)}")
        lay = self._layout_name(x)
        out = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
        if lay == "F":
            n = x.numel()
            nb = triton.cdiv(n, BLOCK)
            part = self._parts("_abs_parts", nb) if self.track_absorbed else self._dummy
            _kerr_kernel[(nb,)](torch.view_as_real(x), torch.view_as_real(out), self._mask, self._loss, self._consts,
                                part, n, NX=self.nx, NY=self.ny, SX=self.ny, SY=1, BLOCK=BLOCK,
                                SUM=bool(self.track_absorbed), SCALE=bool(scaled), num_warps=NUM_WARPS)
            return out
        if lay != "T":
            raise RuntimeError(f"fast3d Kerr pass needs an F or T field, got shape {tuple(x.shape)} "
                               f"strides {x.stride()}")
        bt, bxy, nw = self.kerr_tile
        nxy = self.nx * self.ny
        b = x.shape[0] if x.dim() == 4 else 1
        grid = (triton.cdiv(nxy, bxy), triton.cdiv(self.nt, bt), b)
        part = self._parts("_abs_parts", grid[0] * grid[1] * grid[2]) if self.track_absorbed else self._dummy
        _kerr_tr_kernel[grid](torch.view_as_real(x), torch.view_as_real(out), self._mask, self._loss, self._consts,
                              part, NT=self.nt, NXY=nxy, BT=bt, BXY=bxy, SUM=bool(self.track_absorbed),
                              SCALE=bool(scaled), num_warps=nw)
        return out

    # -------------------------------------------------------------------------------------- step
    def _fast_step(self, phi):
        A = torch.fft.fft(phi, dim=-3)
        A = self.pot_pass(A, spectral=self.spectral_on, scaled=False, inplace=INPLACE["pot1"])
        B = torch.fft.fft2(A, dim=(-2, -1))
        del A
        B = self.lin_pass(B, inplace=INPLACE["lin"])
        A = torch.fft.ifft2(B, dim=(-2, -1), norm="forward")
        del B
        A = self.pot_pass(A, spectral=False, scaled=True, inplace=INPLACE["pot2"])
        B = torch.fft.ifft(A, dim=-3, norm="forward")
        del A
        if self.match_ref_layout:
            return self.kerr_pass_ref_layout(B, scaled=True)
        return self.kerr_pass(B, scaled=True, inplace=INPLACE["kerr"])

    def step(self, phi):
        """One split step of the carried field (PLAN_LEVEL_1 section 3). Returns a new tensor. With
        match_ref_layout=True, the tensor is an F field, as in the reference."""
        try:
            out = self._fast_step(phi)
        except Exception as exc:
            if os.environ.get(FALLBACK_ENV, "") != "1":
                raise
            print(f"WARNING: fast3d step failed ({type(exc).__name__}: {exc}); reference step "
                  f"({FALLBACK_ENV}=1)", flush=True)
            self.solver_path = SOLVER_PATH_FALLBACK
            return super().step(phi)
        self.fast_steps += 1
        return out
