"""nlse2d/solver.py -- THE (x, y) + z split-step solver (bitwise equal to the reference solver D, docs/METHOD_2D.md).

The alias split_step at the end of this file is the name of split_step_pert_to_mode_torch_fast for users.

Changes against version 1 (gp_solver_fast_v1.py; the step arithmetic is the same):
    - assert_no_subnormal works on chunks of trajectories, so it adds no full-field temporaries at the output steps.
    - fold_scale raises ValueError if ny nx is not a power of two, unless ALLOW_INEXACT_FOLD is True.
    - The import prints a warning if the torch version, the Triton version or the GPU name differs from TESTED.

The function split_step_pert_to_mode_torch_fast has the signature and the return values of the reference function
split_step_pert_to_mode_torch in reference/common/gp_solver.py (solver D). Its body is a copy of the reference body.
Only the lines of the fused loop and the checks of the arguments are different. Test U6 (0.2kernel_units.py) checks
this diff. Everything outside the step loop (grids, potential, absorber, disorder, rebuilds, switch-off, ramp, output
record, disorder log) uses the code of the reference module.

The fast path accepts only variant="fused_compile", dtype=torch.complex128 and a CUDA device. Any other value raises
ValueError. There is no fallback: if the Triton kernel fails, the exception stops the run.

One reference step (fused loop):
    psi_k = fft2(psi); psi_k *= D; psi = ifft2(psi_k)            ifft2 = cuFFT inverse, then a separate 1/n kernel
    psi = compiled _tail_real(psi, pot_full, kerr_coef)          a new tensor

One fast step (_fast_step):
    psi_k = fft2(psi); psi_k *= D_n; psi = ifft2(psi_k, norm="forward")      D_n = D / n, no 1/n kernel
    tail_triton_(psi, pot_full, kerr_buf)                                     in place, one read and one write

A1 (scale fold). n = ny nx. If n is a power of two (512 x 512 = 2^18), D_n = D 2^-18 is exact, and every rounding in
the multiply and in the inverse FFT commutes with the scale. Then the fast step is bitwise equal to the reference step,
if no value becomes subnormal. The subnormal check is a sampled heuristic: only at the output steps, and only on the
FFT input psi_k, the loop checks that the smallest nonzero component is above 2^-1000. It does not check the values
inside the FFT. The smallest value measured in the tests is 2.4e-15. If n is not a power of two, the fold is not
exact: fold_scale then raises ValueError, unless the module flag ALLOW_INEXACT_FOLD is True (the self-tests set it).

A2 (Triton tail). _tail_kernel reads the complex128 field as float64 pairs, one complex element per thread position.
It computes the expressions of reference _tail_real with explicit fused multiply-add (FMA) forms (FORMS below), and
the float64 libdevice cos and sin. The forms come from fast2d/rounding_probe.py. The kernel writes the field in place.
Each element reads only its own input, so the in-place write is safe. No autotuning: the block size is fixed.

Bitwise equality holds on an H200 with torch 2.10.0+cu128 and Triton 3.6.0. Other GPUs or versions need a new test.
"""
from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REF_COMMON = os.path.join(HERE, "lib")          # model2d.py (the reference solver D) and fibers.py
if REF_COMMON not in sys.path:
    sys.path.insert(0, REF_COMMON)
import model2d as _ref                                                       # noqa: E402  (the reference module)
from model2d import (REAL_OF, VARIANTS, NEW_DISORDER, DISORDER_TYPES, absorber_profile,  # noqa: E402,F401
                       potential_term, _disorder_phase, parse_lz, _DisorderField, disorder_off_step,
                       disorder_ramp_steps, _tail_eager, _tail_real, output_step_indices, output_z_coords, tqdm)

import triton                                                                # noqa: E402
import triton.language as tl                                                 # noqa: E402
from triton.language.extra import libdevice                                  # noqa: E402

# ------------------------------------------------------------------------------------------------ settings
# Block size (complex elements per program) and warps. Test 0.2kernel_units item BLOCKSCAN measured 256, 512 and 1024
# elements with 4 and 8 warps at B = 50 on an H200 and selected the fastest configuration.
BLOCK = 256
NUM_WARPS = 4
# FMA form of each expression p q +- r t: 0 = fma(p, q, +-(r t)), 1 = fma(+-r, t, p q), 2 = no FMA.
#   IN = ar ar + ai ai,  MR = br c - bi s,  MI = br s + bi c,  OR = ar mr - ai mi,  OI = ar mi + ai mr.
# The inductor kernel computes one real output per thread, so the compiler contracts MR and MI separately for the real
# output (suffix _R) and for the imaginary output (suffix _I). It chose different forms of MI for the two outputs.
# fast2d/rounding_probe.py found the forms that give zero differing numbers against the inductor kernel.
FORMS = {"IN": 0, "MR_R": 0, "MI_R": 1, "OR": 0, "MR_I": 0, "MI_I": 0, "OI": 0}
# Tail of the step: "triton" (A1 + A2) or "compiled" (A1 only: the compiled reference _tail_real, as solver D runs it).
TAIL_IMPL = "triton"
SOLVER_IMPL = {"triton": "fast2d.gp_solver_fast A1 (1/n fold) + A2 (Triton tail)",
               "compiled": "fast2d.gp_solver_fast A1 (1/n fold) + compiled reference tail"}[TAIL_IMPL]
MIN_NORMAL_CHECK = 2.0 ** -1000
SUBNORMAL_CHUNK = 8            # trajectories per chunk of the subnormal check
ALLOW_INEXACT_FOLD = False     # True permits ny nx that is not a power of two (the fold is then not exact)
_WARNED = set()
# The software and the GPU of the bitwise tests (fast2d/README.md). Another value gives a warning at import.
TESTED = {"torch": "2.10.0+cu128", "triton": "3.6.0", "gpu": "NVIDIA H200"}


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _mul(a, b):
    """a b rounded once (PTX mul.rn.f64). The compiler cannot fuse this product into an FMA."""
    return tl.inline_asm_elementwise("mul.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True,
                                     pack=1)


@triton.jit
def _neg(a):
    """-a with the sign bit flipped (PTX neg.f64), so -(+0) = -0. Triton lowers the unary minus to 0 - a, which gives
    +0 for a = +0. The inductor kernel negates with the sign flip, and the boundary pixels (pot_full = 0) need it."""
    return tl.inline_asm_elementwise("neg.f64 $0, $1;", "=d,d", [a], dtype=tl.float64, is_pure=True, pack=1)


@triton.jit
def _comb(p, q, r, t, SUB: tl.constexpr, F: tl.constexpr):
    """p q - r t (SUB) or p q + r t, with the FMA form F (see FORMS)."""
    if F == 0:
        if SUB:
            out = tl.fma(p, q, _neg(_mul(r, t)))
        else:
            out = tl.fma(p, q, _mul(r, t))
    elif F == 1:
        if SUB:
            out = tl.fma(_neg(r), t, _mul(p, q))
        else:
            out = tl.fma(r, t, _mul(p, q))
    else:
        if SUB:
            out = _mul(p, q) - _mul(r, t)
        else:
            out = _mul(p, q) + _mul(r, t)
    return out


@triton.jit
def _tail_kernel(x_ptr, b_ptr, c_ptr, N, NB, BLOCK: tl.constexpr, BCAST: tl.constexpr, CONTIG_B: tl.constexpr,
                 F_IN: tl.constexpr, F_MR_R: tl.constexpr, F_MI_R: tl.constexpr, F_OR: tl.constexpr,
                 F_MR_I: tl.constexpr, F_MI_I: tl.constexpr, F_OI: tl.constexpr):
    """psi <- psi * pot_full * exp(i coef |psi|^2) in place, with the expressions of reference _tail_real.

    x_ptr: the field as float64 pairs (N complex elements). b_ptr: pot_full as float64 pairs, NB complex elements.
    BCAST: pot_full has one [ny, nx] plane (NB = ny nx) for all trajectories. CONTIG_B: NB is a multiple of BLOCK, so
    the plane index of a block is contiguous. c_ptr: float64 [kerr_coef].
    """
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    o2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m2 = o2 < 2 * N
    v = tl.load(x_ptr + o2, mask=m2, other=0.0)
    ar, ai = tl.split(tl.reshape(v, (BLOCK, 2)))
    if BCAST:
        if CONTIG_B:
            ob = ((pid * BLOCK) % NB) * 2 + tl.arange(0, 2 * BLOCK)
            w = tl.load(b_ptr + ob, mask=m2, other=0.0)
            br, bi = tl.split(tl.reshape(w, (BLOCK, 2)))
        else:
            bidx = idx % NB
            br = tl.load(b_ptr + 2 * bidx, mask=m, other=0.0)
            bi = tl.load(b_ptr + 2 * bidx + 1, mask=m, other=0.0)
    else:
        w = tl.load(b_ptr + o2, mask=m2, other=0.0)
        br, bi = tl.split(tl.reshape(w, (BLOCK, 2)))
    coef = tl.load(c_ptr)
    inten = _comb(ar, ar, ai, ai, False, F_IN)
    ph = _mul(inten, coef)
    c = libdevice.cos(ph)
    s = libdevice.sin(ph)
    mr_r = _comb(br, c, bi, s, True, F_MR_R)
    mi_r = _comb(br, s, bi, c, False, F_MI_R)
    orr = _comb(ar, mr_r, ai, mi_r, True, F_OR)
    if F_MR_I == F_MR_R:
        mr_i = mr_r
    else:
        mr_i = _comb(br, c, bi, s, True, F_MR_I)
    if F_MI_I == F_MI_R:
        mi_i = mi_r
    else:
        mi_i = _comb(br, s, bi, c, False, F_MI_I)
    oi = _comb(ar, mi_i, ai, mr_i, False, F_OI)
    tl.store(x_ptr + o2, tl.reshape(tl.join(orr, oi), (2 * BLOCK,)), mask=m2)


def tail_triton_(psi, pot_full, kerr_buf, block=None, num_warps=None, forms=None):
    """In-place Triton tail. psi: contiguous complex128 [B, ny, nx] on CUDA. pot_full: contiguous complex128 with shape
    [B, ny, nx], [1, ny, nx] or [ny, nx]. kerr_buf: float64 tensor [1] with kerr_coef. Returns psi."""
    block = BLOCK if block is None else int(block)
    num_warps = NUM_WARPS if num_warps is None else int(num_warps)
    f = FORMS if forms is None else forms
    if psi.dtype != torch.complex128 or pot_full.dtype != torch.complex128:
        raise ValueError(f"tail_triton_ needs complex128 tensors, got {psi.dtype} and {pot_full.dtype}")
    if psi.device.type != "cuda" or pot_full.device != psi.device or kerr_buf.device != psi.device:
        raise ValueError("tail_triton_ needs psi, pot_full and kerr_buf on the same CUDA device")
    if kerr_buf.dtype != torch.float64 or kerr_buf.numel() != 1:
        raise ValueError("kerr_buf must be a float64 tensor with one element")
    if not (psi.is_contiguous() and pot_full.is_contiguous()):
        raise ValueError("tail_triton_ needs contiguous psi and pot_full")
    if psi.dim() != 3 or tuple(pot_full.shape[-2:]) != tuple(psi.shape[-2:]):
        raise ValueError(f"shape mismatch: psi {tuple(psi.shape)}, pot_full {tuple(pot_full.shape)}")
    n = psi.numel()
    nb = pot_full.numel()
    plane = psi.shape[-1] * psi.shape[-2]
    if nb == n and tuple(pot_full.shape) == tuple(psi.shape):
        bcast = False
    elif nb == plane:
        bcast = True
    else:
        raise ValueError(f"pot_full shape {tuple(pot_full.shape)} cannot broadcast to psi {tuple(psi.shape)}")
    grid = (triton.cdiv(n, block),)
    _tail_kernel[grid](torch.view_as_real(psi), torch.view_as_real(pot_full), kerr_buf, n, nb, BLOCK=block,
                       BCAST=bcast, CONTIG_B=(nb % block == 0), F_IN=f["IN"], F_MR_R=f["MR_R"], F_MI_R=f["MI_R"],
                       F_OR=f["OR"], F_MR_I=f["MR_I"], F_MI_I=f["MI_I"], F_OI=f["OI"], num_warps=num_warps)
    return psi


def fold_scale(diffraction_exp):
    """(D_n, exact): D_n = D / n on the real view (n = ny nx), exact = True if n is a power of two.

    The real-view product keeps the sign of each zero component. A complex product by (s + 0i) can change it.
    If n is not a power of two, the function raises ValueError, unless ALLOW_INEXACT_FOLD is True."""
    n = int(diffraction_exp.shape[-1]) * int(diffraction_exp.shape[-2])
    exact = n > 0 and (n & (n - 1)) == 0
    if not exact and not ALLOW_INEXACT_FOLD:
        raise ValueError(f"fast2d: the grid has ny nx = {n} points, which is not a power of two, so the 1/n fold is "
                         f"not exact. Set gp_solver_fast_v2.ALLOW_INEXACT_FOLD = True to accept a result that is not "
                         f"bitwise equal to the reference.")
    d_n = torch.view_as_complex((torch.view_as_real(diffraction_exp) * (1.0 / n)).contiguous())
    return d_n, exact


def assert_no_subnormal(psi_k):
    """Raise RuntimeError if the smallest nonzero |component| of psi_k is below 2^-1000 (the fold needs normal values).

    A sampled heuristic: the loop calls it only at the output steps, on the FFT input. It works on chunks of
    SUBNORMAL_CHUNK trajectories, so the temporaries are small."""
    flat = psi_k.reshape(-1, *psi_k.shape[-2:]) if psi_k.dim() >= 2 else psi_k.reshape(1, 1, -1)
    mn = math.inf
    for i in range(0, flat.shape[0], SUBNORMAL_CHUNK):
        a = torch.view_as_real(flat[i:i + SUBNORMAL_CHUNK]).abs()
        a.masked_fill_(a == 0, math.inf)
        mn = min(mn, float(a.min()))
        del a
    if mn < MIN_NORMAL_CHECK:
        raise RuntimeError(f"fast2d: smallest nonzero |psi_k| component {mn:.3e} is below 2^-1000; the 1/n fold "
                           f"is then not guaranteed exact")
    return mn


def _fast_step(psi, diffraction_exp_n, pot_full, kerr_buf, check_normal=False, tail_c=None, kerr_coef=None):
    """One fused step: fft2, multiply by D_n, ifft2 with norm="forward" (A1), then the tail.

    tail_c None: the Triton tail in place (A2). Otherwise tail_c is the compiled reference _tail_real, called as the
    reference calls it, tail_c(psi, pot_full, kerr_coef) (TAIL_IMPL = "compiled", A1 only)."""
    psi_k = torch.fft.fft2(psi)
    psi_k.mul_(diffraction_exp_n)
    if check_normal:
        assert_no_subnormal(psi_k)
    psi = torch.fft.ifft2(psi_k, norm="forward")
    del psi_k
    if tail_c is not None:
        return tail_c(psi, pot_full, kerr_coef)
    return tail_triton_(psi, pot_full, kerr_buf)


def _check_tested():
    """Print a warning if torch, Triton or the GPU differs from TESTED (the bit equality is tested only there)."""
    got = {"torch": torch.__version__, "triton": triton.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(no CUDA device)"}
    bad = {k: (got[k], v) for k, v in TESTED.items() if got[k] != v}
    if bad:
        _warn_once(("tested",), f"fast2d: this environment differs from the tested one {bad} (found, tested); the "
                                f"bit equality with the reference is not verified here, run the tests first")
    return got


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        warnings.warn(msg)
        print(f"WARNING: {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ the solver
def split_step_pert_to_mode_torch_fast(psi, x, y, dz, nr, k0, n0, n2, L, output_every, eps,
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
    if variant != "fused_compile" or dtype != torch.complex128:     # fast2d: the only path with a fast step
        raise ValueError(f"fast2d supports only variant='fused_compile' at complex128, got {variant!r}, {dtype}")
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
    if torch.device(device).type != "cuda":                          # fast2d: the Triton tail needs CUDA
        raise ValueError(f"fast2d needs a CUDA device, got {device}")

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
        if _ref._DISORDER_PHASE_HOOK is not None:     # test hook of the reference module; None in every run
            _ref._DISORDER_PHASE_HOOK(step=step, redraw=redraw, held=held[0], factor=factor, dphase=dphase)
        return torch.exp(potential_phase + dphase).to(dtype)

    def record(field):
        evolution_weight.append((sqrt_dxdy * torch.einsum('mxy,bxy->bm', emodes_conj, field)).cpu())
        if return_power:
            power.append((dx * dy * field.real.square().add_(field.imag.square())
                          .sum(dim=(-2, -1))).cpu())

    desc = f"split-step fast2d [{variant}/{str(dtype).split('.')[-1]}] on {device}"
    iterator = tqdm(range(N_steps), desc=desc, mininterval=2.0) if progress else range(N_steps)

    # ---------------------------------------------------------------------------------------
    # fast2d: A1 (D_n = D / n, ifft2 with norm="forward") and A2 (Triton tail in place); see the module docstring
    diffraction_exp_n, fold_exact = fold_scale(diffraction_exp)
    if not fold_exact:
        _warn_once(("fold", ny, nx), f"fast2d: n = {ny} x {nx} is not a power of two, so the 1/n fold is not exact "
                                     f"and the run is not bitwise equal to the reference")
    kerr_buf = torch.tensor([kerr_coef], dtype=torch.float64, device=device)
    tail_c = torch.compile(_tail_real, dynamic=False) if TAIL_IMPL == "compiled" else None   # no fallback

    potential_exp = draw_potential_exp(0)
    pot_full = potential_exp * potential_exp * mask
    psi = potential_exp * psi                      # phi_0 = U_0 psi_0, unmasked as in the baseline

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
        is_output = i >= skip_first and (i % output_every == 0 or i == N_steps - 1)
        psi = _fast_step(psi, diffraction_exp_n, pot_full, kerr_buf, check_normal=is_output, tail_c=tail_c,
                         kerr_coef=kerr_coef)
        if is_output:
            record(psi * potential_exp.conj())

    psi = psi * potential_exp.conj()
    finish_log()
    out = (torch.stack(evolution_weight, dim=1), psi)
    return out + (torch.stack(power, dim=1),) if return_power else out


_check_tested()


# Name for users (the same function).
split_step = split_step_pert_to_mode_torch_fast
