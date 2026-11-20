"""GPU mode solver: the lowest 200 eigenpairs of L = -grad_perp^2/(2 k0 n0) + V on a GPU, in double precision.

Same operator, grid, normalization and output files as `mode_solver.py` (which calls scipy `eigsh` and takes about
2 to 4 h on CPU):

    L = T + V,   T applied by FFT with T_k = (kx^2 + ky^2)/(2 n0 k0),   V = k0 (n0^2 - n(x,y)^2)/(2 n0) >= 0,

on the 512 x 512 grid of a 300 um window, with the index profile of `fibers.py`. Writes

    <outdir>/eigenvalues1064_<k>_res<res>.npy   float64 [k],              1/um, sorted increasing
    <outdir>/eigenmodes1064_<k>_res<res>.npy    complex128 [k, res, res], pixel-normalized sum_xy |F|^2 = 1

Method, and why it is not `torch.lobpcg`. `torch.lobpcg` takes the matrix itself as a tensor; there is no
matrix-free interface, and L is 262144 x 262144, so it cannot be used here at all. The method used instead is
Chebyshev-filtered subspace iteration (Zhou and Saad, 2006), the block method that the plan's fallback clause
allows. One outer iteration is

    1.  X <- p_d(L) X      with p_d the degree-d Chebyshev polynomial that is ~1 below the cut b and oscillates
                           inside the unwanted interval [b, a]; a is the analytic upper bound max(T_k) + max(V)
                           and b is the largest Ritz value of the current subspace, updated every iteration
    2.  X <- orthonormalize(X)                   (Cholesky-QR, applied twice)
    3.  Y = L X,  H = X Y^T,  eigh(H) -> theta, C,  X <- C^T X,  Y <- C^T Y     (Rayleigh-Ritz)
    4.  residuals ||Y_j - theta_j X_j|| / theta_j, from the same Y; no extra operator applications

and the iteration stops when the largest relative residual over the k wanted modes is below --tol.

Why the subspace must be much larger than k. Only about 120 of the modes are guided (beta below the cladding value
of the potential, 0.0891 1/um); above that the spectrum is the near-continuum of the 300 um computational box, whose
density of states is about 1.2e5 per 1/um, i.e. a level spacing of order 1e-5 near mode 200. The convergence rate of
any filter method is set by the separation between the wanted modes and the first mode outside the subspace, so a
margin of 20 states (a separation of 2e-4) converges far more slowly than a margin of 200 (a separation of 2e-3).
The default is therefore --m 400, not 220.

Why the filter degree must be small. The filter amplifies the bottom of the wanted window relative to its top by
about exp(0.29 * deg) for this operator, so a degree of 200 spans 1e25 inside the block and the modes near 200 are
below the rounding of the modes near 0: the iteration then stalls at a relative residual of about 1e-6 no matter how
many outer iterations are run (measured on the base fiber, job 26520886). A degree of 50 spans about 1e6, which the
Householder QR in `orthonormalize` handles, and costs only a factor 4 to 5 of convergence per outer iteration.

Everything is done in real float64. L is real symmetric, its lowest eigenspace has a real orthonormal basis, and a
real starting block stays real under the whole iteration, so the modes come out real by construction (the files are
still written as complex128 for compatibility with the CPU solver's output). The transverse Laplacian uses rfft2 /
irfft2, which halves both the memory and the bandwidth of the dominant operation.

Usage:
    python mode_solver_gpu.py wu-grin-small [--k 200] [--m 400] [--deg 200] [--tol 1e-9]
                              [--res 512] [--Lxy 300] [--outdir DIR] [--device cuda] [--overwrite]
                              [--compare-to DIR]      # validation: report beta and subspace agreement with the
                                                      # CPU solver's files in DIR
                              [--Rc UM] [--no-write-modes]

Design scans (2026-09-28, ../../2026-09-27-few-mode-thermal/0.3fiber_design): --Rc overrides the clip radius of the
named fiber for this solve only (through fibers.index_profile / fibers.n_clad, the fiber table is not changed) and then
requires --outdir, so that fibers/<fiber>/ is never written with modes of another clip. --no-write-modes writes only
the eigenvalues, the solver info json and a small diagnostics json (diagnostics1064_<k>_res<res>.json: n_clad, V_clad,
guided count, and per mode the power inside r < Rc + {0, 5, 10, 20} um, the rms radius, the power in the outer 30 um
frame of the window and three parity expectation values); the modes stay in memory. Without these flags the solver
writes exactly what it wrote before.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibers as fibers_mod

WAVELENGTH = 1.064   # um
N0 = fibers_mod.N0   # 1.472


class Operator:
    """L = T + V applied to a block of real fields X[m, res*res], T by rfft2 with the same T_k as mode_solver.py."""

    def __init__(self, fiber, res, Lxy, device, chunk=128, Rc=None):
        x, y, dx, dy = fibers_mod.grid(res, Lxy)
        k0 = 2 * np.pi / WAVELENGTH
        nr = fibers_mod.index_profile(x, y, N0, fiber, Rc=Rc)   # Rc=None: the fiber's own clip (the default)
        V = (k0 / (2 * N0)) * (N0 ** 2 - nr ** 2)
        kx = np.fft.fftfreq(res, d=dx) * 2 * np.pi
        ky = np.fft.rfftfreq(res, d=dy) * 2 * np.pi          # rfft2 halves the last axis
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        T_k = (KX ** 2 + KY ** 2) / (2 * N0 * k0)
        self.res, self.N, self.chunk, self.device = res, res * res, chunk, device
        self.V = torch.as_tensor(V.reshape(-1), dtype=torch.float64, device=device)
        self.T_k = torch.as_tensor(T_k, dtype=torch.float64, device=device)
        # analytic upper bound of the spectrum: max T_k + max V (both diagonal in their own basis)
        self.upper = float(T_k.max() + V.max())
        self.dx, self.dy = dx, dy
        self.nr = nr
        self.n_apply = 0

    def __call__(self, X, out=None):
        """out = L X for X[m, N] real float64; `out` may be X itself only if the caller does not need X afterwards."""
        m = X.shape[0]
        out = torch.empty_like(X) if out is None else out
        for a in range(0, m, self.chunk):
            b = min(a + self.chunk, m)
            blk = X[a:b].view(-1, self.res, self.res)
            t = torch.fft.irfft2(self.T_k * torch.fft.rfft2(blk), s=(self.res, self.res))
            out[a:b] = t.view(b - a, self.N) + self.V * X[a:b]
        self.n_apply += m
        return out


def orthonormalize(X, refine=2):
    """Orthonormalize the rows of X (X X^T = I afterwards).

    A Householder QR first, because the filtered block is badly conditioned by construction (the filter amplifies the
    bottom of the wanted window relative to its top by orders of magnitude, see the --deg note in the docstring) and
    Cholesky-QR alone breaks down above a condition number of about 1e8. Cholesky-QR passes afterwards are cheap and
    push the orthogonality error down to rounding.
    """
    Q, _ = torch.linalg.qr(X.T, mode="reduced")
    X = Q.T.contiguous()
    eye = torch.eye(X.shape[0], dtype=X.dtype, device=X.device)
    for _ in range(refine):
        G = X @ X.T
        G = 0.5 * (G + G.T)
        if float((G - eye).abs().max()) < 1e-13:
            break
        X = torch.linalg.solve_triangular(torch.linalg.cholesky(G), X, upper=False)
    return X


def chebyshev_filter(op, X, deg, lo, hi, a0):
    """p_deg(L) X, with p_deg the scaled Chebyshev polynomial damping the interval [lo, hi] (Zhou and Saad 2006).

    a0 is a lower bound for the wanted part of the spectrum; it only sets the normalization, which keeps the
    recurrence from overflowing.
    """
    e = 0.5 * (hi - lo)
    c = 0.5 * (hi + lo)
    sigma = e / (a0 - c)
    sigma1 = sigma
    Y = op(X)
    Y = (Y - c * X) * (sigma1 / e)
    for _ in range(2, deg + 1):
        sigma_new = 1.0 / (2.0 / sigma1 - sigma)
        Yt = op(Y)
        Yt = (Yt - c * Y) * (2.0 * sigma_new / e) - (sigma * sigma_new) * X
        X, Y = Y, Yt
        sigma = sigma_new
    return Y


def solve_modes_gpu(fiber, k=200, m=400, deg=50, tol=1e-9, maxiter=60, res=512, Lxy=300.0,
                    device="cuda", seed=0, chunk=128, verbose=True, Rc=None):
    """Lowest k eigenpairs of L for the named fiber. Returns (betas[k], modes[k, res, res] real float64, info).

    Rc (um, default None) overrides the fiber's clip radius for this solve only (see fibers.n_clad)."""
    dev = torch.device(device)
    op = Operator(fiber, res, Lxy, dev, chunk=chunk, Rc=Rc)
    a_hi = op.upper * 1.001                                  # analytic upper bound, with a small safety margin
    if verbose:
        print(f"operator: N = {op.N}, spectrum upper bound {a_hi:.6f} 1/um, max V = {float(op.V.max()):.6f}",
              flush=True)

    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.randn(m, op.N, generator=g, dtype=torch.float64, device=dev)
    X = orthonormalize(X)

    # first Rayleigh-Ritz, only to get a cut b = largest Ritz value for the first filter
    Y = op(X)
    H = X @ Y.T
    theta, C = torch.linalg.eigh(0.5 * (H + H.T))
    X = (C.T @ X).contiguous()
    Y = (C.T @ Y).contiguous()
    b_cut = float(theta[-1])
    a0 = 0.0                                                 # L is positive semidefinite

    info = {"iterations": [], "m": m, "deg": deg, "tol": tol, "a_hi": a_hi}
    t0 = time.time()
    res_max = float("inf")
    for it in range(1, maxiter + 1):
        # the filter damps [b_cut, a_hi]; b_cut is the largest Ritz value, the subspace's own upper bound
        b_cut = min(max(b_cut, float(theta[k - 1]) * (1.0 + 1e-9)), a_hi * 0.999)
        X = chebyshev_filter(op, X, deg, b_cut, a_hi, a0)
        X = orthonormalize(X)
        Y = op(X)
        H = X @ Y.T
        theta, C = torch.linalg.eigh(0.5 * (H + H.T))
        X = (C.T @ X).contiguous()
        Y = (C.T @ Y).contiguous()
        R = Y[:k] - theta[:k, None] * X[:k]
        rel = (torch.linalg.norm(R, dim=1) / theta[:k]).cpu().numpy()
        res_max = float(rel.max())
        b_cut = float(theta[-1])
        dt = time.time() - t0
        info["iterations"].append({"iter": it, "res_max": res_max, "res_max_first15": float(rel[:15].max()),
                                   "beta0": float(theta[0]), "beta_k_minus_1": float(theta[k - 1]),
                                   "b_cut": b_cut, "seconds": dt})
        if verbose:
            print(f"  iter {it:3d}  max rel residual over the first {k}: {res_max:.3e}  "
                  f"(first 15: {rel[:15].max():.3e})  beta[0] = {float(theta[0]):.10f}  "
                  f"beta[{k-1}] = {float(theta[k-1]):.10f}  cut {b_cut:.6f}  {dt:.1f} s", flush=True)
        if res_max < tol:
            break

    betas = theta[:k].cpu().numpy().astype(np.float64)
    modes = X[:k].reshape(k, res, res).cpu().numpy().astype(np.float64)
    # fix the sign of each mode: the largest-magnitude pixel is made positive (a global phase convention only)
    for i in range(k):
        j = np.unravel_index(np.argmax(np.abs(modes[i])), modes[i].shape)
        if modes[i][j] < 0:
            modes[i] = -modes[i]
    info["res_max"] = res_max
    info["converged"] = bool(res_max < tol)
    info["operator_applications"] = op.n_apply
    info["seconds"] = time.time() - t0
    info["n_iter"] = len(info["iterations"])
    return betas, modes, info, op


def subspace_projector_diff(A, B):
    """Frobenius norm of P_A - P_B for two equal-dimension subspaces given by their rows.

    Computed through the principal angles as ||P_A - P_B||_F = sqrt(2) ||Q_b - Q_a (Q_a^H Q_b)||_F, i.e. sqrt of
    twice the sum of sin^2 of the principal angles. The textbook form dim(A) + dim(B) - 2 ||Q_a^H Q_b||_F^2 is
    mathematically the same but cancels two numbers of order the dimension against each other, so in float64 it
    cannot resolve anything below sqrt(eps * dim), about 3e-8 here; the form used below has no cancellation and
    resolves down to rounding. Returns (norm, largest sin of a principal angle).
    """
    A = np.asarray(A).reshape(A.shape[0], -1)
    B = np.asarray(B).reshape(B.shape[0], -1)
    Qa = np.linalg.qr(A.conj().T)[0]
    Qb = np.linalg.qr(B.conj().T)[0]
    Z = Qb - Qa @ (Qa.conj().T @ Qb)                          # the part of span(B) orthogonal to span(A)
    sin_theta = np.linalg.svd(Z, compute_uv=False)
    return float(np.sqrt(2.0) * np.linalg.norm(Z)), float(sin_theta.max())


def compare_to_cpu(betas, modes, cpu_dir, k, res, groups=None, rtol=1e-4):
    """Validation against the CPU solver's files: beta agreement and degenerate-subspace projector agreement.

    The groups are those of `build_fiber_bundle.degenerate_groups` (same rtol, same grouping by value rather than by
    position) applied to the first 15 modes in increasing order of beta. A group of one mode is also compared, which
    is the strongest form of the test: it asks the two single eigenvectors to span the same line.
    """
    vals = np.load(os.path.join(cpu_dir, f"eigenvalues1064_{k}_res{res}.npy")).astype(np.float64)
    order = np.argsort(vals)
    vals_s = vals[order]
    rel = np.abs(betas - vals_s) / np.abs(vals_s)
    out = {"cpu_dir": cpu_dir, "beta_max_rel_diff": float(rel.max()),
           "beta_argmax_rel_diff": int(np.argmax(rel)),
           "beta_max_abs_diff": float(np.abs(betas - vals_s).max()),
           "beta_max_rel_diff_first15": float(rel[:15].max())}
    mm = np.load(os.path.join(cpu_dir, f"eigenmodes1064_{k}_res{res}.npy"), mmap_mode="r")
    if groups is None:                                       # exact-degeneracy groups among the first 15, by value
        groups = []
        used = set()
        for i in range(15):
            if i in used:
                continue
            g = [j for j in range(15) if abs(vals_s[j] - vals_s[i]) <= rtol * abs(vals_s[i])]
            used.update(g)
            groups.append(g)
    out["group_rtol"] = rtol
    diffs = []
    for g in groups:
        gpu_rows = modes[g].reshape(len(g), -1)
        cpu_rows = np.array([np.asarray(mm[order[j]], dtype=np.complex128).reshape(-1) for j in g])
        pdiff, sin_max = subspace_projector_diff(gpu_rows, cpu_rows)
        diffs.append({"group": [int(j) for j in g], "projector_frobenius_diff": pdiff,
                      "max_sin_principal_angle": sin_max})
    del mm
    out["groups"] = diffs
    out["projector_frobenius_diff_max"] = float(max(d["projector_frobenius_diff"] for d in diffs))
    return out


def mode_diagnostics(betas, modes, fiber, res, Lxy, Rc=None, offsets=(0.0, 5.0, 10.0, 20.0), frame=30.0):
    """Small per-mode diagnostics for design scans (written by --no-write-modes).

    Guided means beta < V_clad = k0 (n0^2 - n_clad^2) / (2 n0) with n_clad = fibers.n_clad(fiber, Rc=Rc), the
    threshold used everywhere in common/. Per mode: the power fraction inside r < R + offset for each offset, with
    R = the clip radius in use (the override, else the fiber's Rc, else its R0); the rms radius; the power fraction in
    the outer `frame` um of the window (max(|x|, |y|) > Lxy/2 - frame), a marker of box states; and the parity
    expectation values <F|F(-x, y)>, <F|F(x, -y)>, <F|F(y, x)> (the grid is symmetric under all three).
    """
    k0 = 2 * np.pi / WAVELENGTH
    prof = fibers_mod.PROFILES[fiber]
    ncl = fibers_mod.n_clad(fiber, N0, Rc=Rc)
    V_clad = k0 * (N0 ** 2 - ncl ** 2) / (2 * N0)
    R_ref = Rc if Rc is not None else prof.get("Rc", prof["R0"])
    x, y, dx, dy = fibers_mod.grid(res, Lxy)
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2)
    outer = np.maximum(np.abs(X), np.abs(Y)) > Lxy / 2 - frame
    P = modes ** 2
    tot = P.sum(axis=(1, 2))
    inside = {f"{off:g}": [float(v) for v in (P[:, r < R_ref + off].sum(axis=1) / tot)] for off in offsets}
    r_rms = np.sqrt((P * r[None] ** 2).sum(axis=(1, 2)) / tot)
    par_x = (modes * modes[:, ::-1, :]).sum(axis=(1, 2)) / tot
    par_y = (modes * modes[:, :, ::-1]).sum(axis=(1, 2)) / tot
    par_d = (modes * np.transpose(modes, (0, 2, 1))).sum(axis=(1, 2)) / tot
    guided = betas < V_clad
    return {"fiber": fiber, "Rc_override": Rc, "R_ref_um": float(R_ref), "n_clad": float(ncl),
            "V_clad": float(V_clad), "k0": float(k0), "guided_count": int(guided.sum()),
            "guided_contiguous": bool(np.all(guided[:int(guided.sum())])), "res": res, "Lxy": Lxy, "dx": float(dx),
            "betas": [float(b) for b in betas], "frac_inside_R_plus": inside, "r_rms_um": [float(v) for v in r_rms],
            "frame_um": frame, "frac_outer_frame": [float(v) for v in (P[:, outer].sum(axis=1) / tot)],
            "parity_x": [float(v) for v in par_x], "parity_y": [float(v) for v in par_y],
            "parity_diag": [float(v) for v in par_d]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fiber", choices=sorted(fibers_mod.PROFILES))
    ap.add_argument("--k", type=int, default=200, help="number of modes to keep (default 200)")
    ap.add_argument("--m", type=int, default=400, help="subspace size; must exceed k by a large margin, see the "
                                                       "docstring (default 400)")
    ap.add_argument("--deg", type=int, default=50, help="Chebyshev filter degree (default 50; see the docstring, a "
                                                        "high degree destroys the top of the wanted window)")
    ap.add_argument("--tol", type=float, default=1e-9, help="stop when max_j ||L F_j - b_j F_j|| / b_j < tol")
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--Lxy", type=float, default=300.0)
    ap.add_argument("--chunk", type=int, default=128, help="fields per FFT call (GPU memory knob)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=None, help="output directory (default ../fibers/<fiber>/)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--compare-to", default=None, help="directory with the CPU solver's files for the validation")
    ap.add_argument("--no-write", action="store_true", help="run and validate but write nothing")
    ap.add_argument("--Rc", type=float, default=None, help="override the clip radius (um) of the named fiber for "
                                                           "this solve only; requires --outdir")
    ap.add_argument("--no-write-modes", action="store_true", help="write the eigenvalues, the info json and a small "
                    "diagnostics json only, not the eigenmode file")
    args = ap.parse_args()
    if args.Rc is not None and args.outdir is None:
        sys.exit("--Rc requires --outdir (fibers/<fiber>/ holds the modes of the fiber's own clip only)")

    here = os.path.dirname(os.path.abspath(__file__))
    outdir = args.outdir or os.path.join(os.path.dirname(here), "fibers", args.fiber)
    val_path = os.path.join(outdir, f"eigenvalues1064_{args.k}_res{args.res}.npy")
    mod_path = os.path.join(outdir, f"eigenmodes1064_{args.k}_res{args.res}.npy")
    diag_path = os.path.join(outdir, f"diagnostics1064_{args.k}_res{args.res}.json")
    if not args.no_write:
        os.makedirs(outdir, exist_ok=True)
        if (os.path.exists(val_path) or (os.path.exists(mod_path) and not args.no_write_modes)) and not args.overwrite:
            sys.exit(f"refusing to overwrite existing {val_path} / {mod_path} (pass --overwrite)")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device visible")
    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    prof = fibers_mod.PROFILES[args.fiber]
    print(f"fiber {args.fiber} (q = {prof['q']}, R0 = {prof['R0']} um, delta = {prof['delta']}, p = {prof['p']}), "
          f"grid {args.res}^2 on {args.Lxy} um, k = {args.k}, m = {args.m}, deg = {args.deg}, tol = {args.tol}",
          flush=True)
    if args.Rc is not None:
        print(f"clip radius overridden for this solve: Rc = {args.Rc} um (fiber table value "
              f"{prof.get('Rc', 'none')}), n_clad = {fibers_mod.n_clad(args.fiber, N0, Rc=args.Rc):.10f}", flush=True)
    print(f"device {gpu}, torch {torch.__version__}", flush=True)

    t_all = time.time()
    betas, modes, info, op = solve_modes_gpu(args.fiber, args.k, args.m, args.deg, args.tol, args.maxiter,
                                             args.res, args.Lxy, args.device, args.seed, args.chunk, Rc=args.Rc)
    wall = time.time() - t_all

    # independent residual check on the returned arrays, computed the way build_fiber_bundle.py does it (numpy, FFT)
    k0 = 2 * np.pi / WAVELENGTH
    x, y, dx, dy = fibers_mod.grid(args.res, args.Lxy)
    V = (k0 / (2 * N0)) * (N0 ** 2 - op.nr ** 2)
    kx = np.fft.fftfreq(args.res, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(args.res, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    T_k = (KX ** 2 + KY ** 2) / (2 * N0 * k0)
    resid = np.empty(args.k)
    for a in range(0, args.k, 25):
        b = min(a + 25, args.k)
        F = modes[a:b].astype(np.complex128)
        LF = np.fft.ifft2(T_k[None] * np.fft.fft2(F, axes=(1, 2)), axes=(1, 2)) + V[None] * F
        resid[a:b] = np.linalg.norm((LF - betas[a:b, None, None] * F).reshape(b - a, -1), axis=1) / betas[a:b]
    norms = np.sum(modes ** 2, axis=(1, 2))
    imag_max = 0.0                                           # the iteration is real by construction

    print(f"\nfinished in {wall:.1f} s ({wall / 60:.2f} min), {info['n_iter']} outer iterations, "
          f"{info['operator_applications']} field-operator applications", flush=True)
    print(f"numpy operator residual ||LF - bF||/b: max {resid.max():.3e} (mode {int(np.argmax(resid))}), "
          f"first 15 max {resid[:15].max():.3e}, median {np.median(resid):.3e}", flush=True)
    print(f"pixel norms: min {norms.min():.15f} max {norms.max():.15f}; modes real by construction "
          f"(max |Im| = {imag_max:.1e})", flush=True)
    print(f"beta[0] = {betas[0]:.10f}, beta[{args.k-1}] = {betas[-1]:.10f} 1/um", flush=True)
    print("first 16 betas:", np.array2string(betas[:16], precision=8), flush=True)
    print("per-mode residual, every 10th mode:", flush=True)
    for a in range(0, args.k, 10):
        print("   m %3d  beta %.10f  resid %.3e" % (a, betas[a], resid[a]), flush=True)

    info["numpy_residual_max"] = float(resid.max())
    info["numpy_residual_first15_max"] = float(resid[:15].max())
    info["numpy_residual_per_mode"] = [float(v) for v in resid]
    info["pixel_norm_err_max"] = float(np.abs(norms - 1).max())
    info["wall_seconds"] = wall
    info["gpu"] = gpu
    info["torch"] = torch.__version__

    if args.compare_to:
        cmp = compare_to_cpu(betas, modes, args.compare_to, args.k, args.res)
        info["comparison"] = cmp
        print(f"\nvalidation against {args.compare_to}", flush=True)
        print(f"  beta: max relative difference over all {args.k} modes {cmp['beta_max_rel_diff']:.3e} "
              f"(mode {cmp['beta_argmax_rel_diff']}), max absolute {cmp['beta_max_abs_diff']:.3e}, "
              f"first 15 max relative {cmp['beta_max_rel_diff_first15']:.3e}", flush=True)
        for d in cmp["groups"]:
            print(f"  group {d['group']}: ||P_gpu - P_cpu||_F = {d['projector_frobenius_diff']:.3e}  "
                  f"(largest sin of a principal angle {d['max_sin_principal_angle']:.3e})", flush=True)
        print(f"  largest projector difference {cmp['projector_frobenius_diff_max']:.3e}", flush=True)

    if args.Rc is not None or args.no_write_modes:
        info["Rc_override"] = args.Rc
        info["command_line"] = " ".join(sys.argv)

    if not args.no_write:
        np.save(val_path + ".tmp.npy", betas)
        os.replace(val_path + ".tmp.npy", val_path)
        if not args.no_write_modes:
            np.save(mod_path + ".tmp.npy", modes.astype(np.complex128))
            os.replace(mod_path + ".tmp.npy", mod_path)
        with open(os.path.join(outdir, f"solver_gpu_info_{args.k}_res{args.res}.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        print("\nwrote", val_path, flush=True)
        if args.no_write_modes:
            diag = mode_diagnostics(betas, modes, args.fiber, args.res, args.Lxy, Rc=args.Rc)
            with open(diag_path, "w") as fh:
                json.dump(diag, fh, indent=1)
            print(f"wrote {diag_path} (guided count {diag['guided_count']}, V_clad = {diag['V_clad']:.10f} 1/um); "
                  f"eigenmodes not written (--no-write-modes)", flush=True)
        else:
            print("wrote", mod_path, flush=True)


if __name__ == "__main__":
    main()
