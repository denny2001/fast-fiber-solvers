#!/usr/bin/env python
"""nlse3d/modes/make_modes.py -- guided modes of the 256^2 grid at omega0 and their frequency dependence (phase 0a).

Grid: x = y = D's x512[128:384] (gp3d_solver.grid256), the base-fiber profile of D's fibers.py on it. The operator is

    L_w = -grad_perp^2 / (2 k(w)) + (w/c) V(x, y),    V = (n0^2 - n^2) / (2 n0),   k(w) = n_mat(w) w / c,

the frequency-dependent form of D's mode operator (at omega0, k(w0) = n0 k0 and w0/c = k0, so L_w0 is D's operator
T + V on this grid). Its eigenvalues lam_m(w) are D's "beta" convention (positive, the fundamental lowest), and the
propagation constant is beta_m(w) = k(w) - lam_m(w).

Solves, all by the Chebyshev-filtered subspace iteration of D's mode_solver_gpu.py (orthonormalize and
chebyshev_filter imported; the outer loop copied with the operator passed in):

    omega0             --k modes (default 160): betas, modes, guided set (lam < V_clad, D's run_3m.guided_indices),
                       Loewdin basis of the guided modes (D's run_3m.lowdin_of_modes), S tensor of the first 15
                       Loewdin modes (D's build_fiber_bundle.s_tensor, pixel convention), gamma_eff = k0 n2/(dx dy)
    omega0 +- dw       --k-small modes (default 24), dw = 2 pi x 1 THz: dlam_m/domega by central difference, hence
                       k_ref = n0 k0 - lam00, k1_ref = n0/c + omega0 n_SiO2'(omega0)/c - dlam0/domega, and the group
                       delays of modes m relative to mode 0, tau_m - tau_0 = -(dlam_m/dw - dlam_0/dw) (ps/m after x 1e6)
    test offsets       -100, -30, +10, +30, +100 THz (physical frequency omega0 + 2 pi f): lam_m(w) for the first
                       --k-small modes and the modes 0, 4, 10, 14 (test 0.3)

Writes <out> (default common3d/modes256_<fiber>.npz, about 100 MB, stays on the cluster) and <out stem>_summary.npz
(every key except the mode arrays, small, copied back). Usage (GPU):

    python common3d/modes256.py [--fiber wu-grin-squeezed] [--k 160] [--m 360] [--tol 1e-11] [--device cuda]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "lib"))   # model3d, model2d, fibers
import model3d as g3                                                     # noqa: E402
from model3d import D_COMMON, K0, N0, N2, OMEGA0, C_UM_PER_PS, TWO_PI       # noqa: E402
import fibers as fibersD                                                     # noqa: E402  (D)
from mode_solver_gpu import orthonormalize, chebyshev_filter                # noqa: E402  (D, unchanged)
import driver2d as run_3m                                                    # noqa: E402  (D: guided_indices, lowdin_of_modes)
import fiber_bundle as bfb                                                   # noqa: E402  (D: s_tensor)

TEST_OFFSETS_THZ = (-100.0, -30.0, 10.0, 30.0, 100.0)
TEST_MODES = (0, 4, 10, 14)
DW_THZ = 1.0


def operator_coeffs(Omega):
    """(k(w), w/c) at the FFT offset Omega (w = omega0 - Omega), the same formulas as gp3d_solver.freq_vectors."""
    kw = K0 - Omega / C_UM_PER_PS
    if Omega == 0.0:
        return N0 * kw, kw
    lam = TWO_PI * C_UM_PER_PS / (OMEGA0 - Omega)
    dn_mat = float(g3.n_silica(lam) - g3.n_silica(g3.LAMBDA0))
    return (N0 + dn_mat) * kw, kw


class OperatorW:
    """L_w = T_k / (2 k(w)) + (w/c) V on the 256^2 grid, applied to real blocks X[m, N].

    Copy of D's mode_solver_gpu.Operator (mode_solver_gpu.py lines 76 to 107) with two changes: the grid is given
    (x, y, nr) instead of built from fibers.grid, and the kinetic denominator 2 n0 k0 and the potential factor k0 are
    replaced by 2 k(w) and w/c.
    """

    def __init__(self, x, y, nr, kofw, kw, device, chunk=128):
        res = len(x)
        dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
        V = kw * (N0 ** 2 - nr ** 2) / (2 * N0)
        kx = np.fft.fftfreq(res, d=dx) * 2 * np.pi
        ky = np.fft.rfftfreq(res, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        T_k = (KX ** 2 + KY ** 2) / (2 * kofw)
        self.res, self.N, self.chunk, self.device = res, res * res, chunk, device
        self.V = torch.as_tensor(V.reshape(-1), dtype=torch.float64, device=device)
        self.T_k = torch.as_tensor(T_k, dtype=torch.float64, device=device)
        self.upper = float(T_k.max() + V.max())
        self.n_apply = 0

    def __call__(self, X, out=None):
        m = X.shape[0]
        out = torch.empty_like(X) if out is None else out
        for a in range(0, m, self.chunk):
            b = min(a + self.chunk, m)
            blk = X[a:b].view(-1, self.res, self.res)
            t = torch.fft.irfft2(self.T_k * torch.fft.rfft2(blk), s=(self.res, self.res))
            out[a:b] = t.view(b - a, self.N) + self.V * X[a:b]
        self.n_apply += m
        return out


def solve(op, k, m, deg, tol, maxiter, seed, verbose=True, label=""):
    """Lowest k eigenpairs of op. The outer loop of D's solve_modes_gpu (mode_solver_gpu.py lines 151 to 216), copied
    with the operator passed in. Returns (betas[k], modes[k, res, res] float64, info)."""
    dev = op.device
    a_hi = op.upper * 1.001
    g = torch.Generator(device=dev).manual_seed(seed)
    X = orthonormalize(torch.randn(m, op.N, generator=g, dtype=torch.float64, device=dev))
    Y = op(X)
    theta, C = torch.linalg.eigh(0.5 * (X @ Y.T + (X @ Y.T).T))
    X = (C.T @ X).contiguous()
    Y = (C.T @ Y).contiguous()
    b_cut = float(theta[-1])
    info = {"m": m, "deg": deg, "tol": tol, "iterations": []}
    t0 = time.time()
    res_max = float("inf")
    for it in range(1, maxiter + 1):
        b_cut = min(max(b_cut, float(theta[k - 1]) * (1.0 + 1e-9)), a_hi * 0.999)
        X = orthonormalize(chebyshev_filter(op, X, deg, b_cut, a_hi, 0.0))
        Y = op(X)
        H = X @ Y.T
        theta, C = torch.linalg.eigh(0.5 * (H + H.T))
        X = (C.T @ X).contiguous()
        Y = (C.T @ Y).contiguous()
        R = Y[:k] - theta[:k, None] * X[:k]
        rel = (torch.linalg.norm(R, dim=1) / theta[:k]).cpu().numpy()
        res_max = float(rel.max())
        b_cut = float(theta[-1])
        info["iterations"].append({"iter": it, "res_max": res_max, "seconds": time.time() - t0})
        if verbose and (it % 5 == 0 or res_max < tol):
            print(f"  [{label}] iter {it:3d}  max rel residual {res_max:.3e}  lam0 = {float(theta[0]):.12f}  "
                  f"lam[{k - 1}] = {float(theta[k - 1]):.10f}  {time.time() - t0:.1f} s", flush=True)
        if res_max < tol:
            break
    betas = theta[:k].cpu().numpy().astype(np.float64)
    modes = X[:k].reshape(k, op.res, op.res).cpu().numpy().astype(np.float64)
    for i in range(k):                                    # sign convention of D: largest-magnitude pixel positive
        j = np.unravel_index(np.argmax(np.abs(modes[i])), modes[i].shape)
        if modes[i][j] < 0:
            modes[i] = -modes[i]
    info.update(res_max=res_max, converged=bool(res_max < tol), n_iter=len(info["iterations"]),
                seconds=time.time() - t0, operator_applications=op.n_apply)
    return betas, modes, info


def numpy_residual(modes, betas, x, y, nr, kofw, kw):
    """||L_w F - lam F|| / lam per mode, with numpy FFTs (the independent check of D's mode_solver_gpu main)."""
    res = len(x)
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    V = kw * (N0 ** 2 - nr ** 2) / (2 * N0)
    KX, KY = np.meshgrid(np.fft.fftfreq(res, d=dx) * 2 * np.pi, np.fft.fftfreq(res, d=dy) * 2 * np.pi, indexing="ij")
    T_k = (KX ** 2 + KY ** 2) / (2 * kofw)
    out = np.empty(len(betas))
    for a in range(0, len(betas), 20):
        F = modes[a:a + 20].astype(np.complex128)
        LF = np.fft.ifft2(T_k[None] * np.fft.fft2(F, axes=(1, 2)), axes=(1, 2)) + V[None] * F
        out[a:a + 20] = (np.linalg.norm((LF - betas[a:a + 20, None, None] * F).reshape(len(F), -1), axis=1)
                         / betas[a:a + 20])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fiber", default="wu-grin-squeezed")
    ap.add_argument("--k", type=int, default=160)
    ap.add_argument("--m", type=int, default=360)
    ap.add_argument("--k-small", type=int, default=24)
    ap.add_argument("--m-small", type=int, default=96)
    ap.add_argument("--deg", type=int, default=50)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="local code-path check: allow a solve that stops inside the "
                                                         "guided set (the guided count is then not meaningful)")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(HERE), "data", f"modes256_{args.fiber}.npz")
    dev = torch.device(args.device)
    t_all = time.time()
    print(f"modes256: fiber {args.fiber}, device {dev} "
          f"({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}), torch {torch.__version__}", flush=True)

    x, y, dx, dy = g3.grid256()
    nr = fibersD.index_profile(x, y, N0, args.fiber)
    x512, y512, _, _ = fibersD.grid(512, 300.0)
    nr512 = fibersD.index_profile(x512, y512, N0, args.fiber)
    assert np.array_equal(nr, nr512[g3.CROP, g3.CROP]), "index profile of the crop differs from D's 512^2 profile"
    print(f"grid: 256^2, x = {x[0]:.6f} .. {x[-1]:.6f} um, dx = {dx:.12f} um (D's 300/511 = {300 / 511:.12f}); "
          f"index profile identical to the crop of D's 512^2 profile", flush=True)

    # ---------------------------------------------------------------------------------- omega0, all guided modes
    kofw0, kw0 = operator_coeffs(0.0)
    op0 = OperatorW(x, y, nr, kofw0, kw0, dev)
    betas, modes, info0 = solve(op0, args.k, args.m, args.deg, args.tol, args.maxiter, args.seed, label="omega0")
    resid = numpy_residual(modes, betas, x, y, nr, kofw0, kw0)
    print(f"omega0: {info0['n_iter']} iterations, {info0['seconds']:.1f} s, converged {info0['converged']}; numpy "
          f"residual max {resid.max():.3e}, first 15 max {resid[:15].max():.3e}", flush=True)
    guided_idx, V_clad = run_3m.guided_indices(betas, args.fiber)
    Ng = len(guided_idx)
    assert np.array_equal(guided_idx, np.arange(Ng)), "guided modes are not the lowest Ng (sorted solve)"
    print(f"guided modes on the 256^2 grid: {Ng} (V_clad = {V_clad:.10f} 1/um; D's 512^2 grid: 120); "
          f"lam[Ng-1] = {betas[Ng - 1]:.8f}, lam[Ng] = {betas[Ng] if Ng < len(betas) else float('nan'):.8f}",
          flush=True)
    if Ng >= args.k - 5 and not args.smoke:
        raise RuntimeError("the solve did not reach far enough above the guided set; raise --k")
    F = torch.as_tensor(modes[:Ng], dtype=torch.complex128, device=dev)
    U, F_L, gram_err = run_3m.lowdin_of_modes(F)
    print(f"Loewdin of the guided set: |Gram(F_L) - I|max = {gram_err:.3e}, |U - I|max = "
          f"{float((U - torch.eye(Ng, dtype=U.dtype, device=dev)).abs().max()):.3e}", flush=True)
    F15 = F_L[:15].cpu().numpy()
    S15 = np.asarray(bfb.s_tensor(F15), dtype=np.complex128)
    herm = float(np.abs(S15 - np.conj(np.transpose(S15, (2, 3, 0, 1)))).max())
    gamma_eff = K0 * N2 / (dx * dy)
    print(f"S15: max |S| = {np.abs(S15).max():.6e}, S_0000 = {S15[0, 0, 0, 0].real:.10e}, hermiticity {herm:.1e}; "
          f"gamma_eff = {gamma_eff:.9e} 1/(um W)", flush=True)

    # ---------------------------------------------------------------------------------- omega0 +- dw
    dw = TWO_PI * DW_THZ
    lam_pm = {}
    modes_pm = {}
    for sgn in (+1, -1):
        Omega = -sgn * dw                                   # physical omega = omega0 + sgn dw
        kofw, kw = operator_coeffs(Omega)
        op = OperatorW(x, y, nr, kofw, kw, dev)
        b, mo, inf = solve(op, args.k_small, args.m_small, args.deg, args.tol, args.maxiter, args.seed,
                           label=f"omega0{'+' if sgn > 0 else '-'}dw")
        lam_pm[sgn], modes_pm[sgn] = b, mo
        print(f"  omega0 {'+' if sgn > 0 else '-'} 2 pi {DW_THZ:g} THz: converged {inf['converged']} "
              f"(res {inf['res_max']:.2e})", flush=True)
    dlam_dw = (lam_pm[+1] - lam_pm[-1]) / (2 * dw)                    # um^-1 / (rad/ps) = ps/um
    lam00 = float(betas[0])
    nS_prime = float(g3.dn_silica_domega(OMEGA0))
    dk1 = OMEGA0 * nS_prime / C_UM_PER_PS - float(dlam_dw[0])
    k_ref = N0 * K0 - lam00
    k1_ref = N0 / C_UM_PER_PS + dk1
    gd = -(dlam_dw - dlam_dw[0]) * 1e6                               # ps/m, tau_m - tau_0
    ksm = args.k_small
    print(f"k_ref = {k_ref:.12f} 1/um, k1_ref = {k1_ref:.12e} ps/um (n0/c = {N0 / C_UM_PER_PS:.12e}, "
          f"dk1 = {dk1:.6e} ps/um), group index of the fundamental c k1_ref = {C_UM_PER_PS * k1_ref:.8f}", flush=True)
    for mm in TEST_MODES:
        print(f"  group delay of mode {mm:2d} relative to mode 0: {gd[mm]:+.6f} ps/m", flush=True)

    # ---------------------------------------------------------------------------------- test-0.3 frequencies
    betas_test = np.zeros((len(TEST_OFFSETS_THZ), ksm))
    modes_test = np.zeros((len(TEST_OFFSETS_THZ), len(TEST_MODES), 256, 256))
    overlap_test = np.zeros((len(TEST_OFFSETS_THZ), len(TEST_MODES)))
    for i, f in enumerate(TEST_OFFSETS_THZ):
        Omega = -TWO_PI * f
        kofw, kw = operator_coeffs(Omega)
        op = OperatorW(x, y, nr, kofw, kw, dev)
        b, mo, inf = solve(op, ksm, args.m_small, args.deg, args.tol, args.maxiter, args.seed, label=f"{f:+g} THz")
        betas_test[i] = b
        for j, mm in enumerate(TEST_MODES):
            modes_test[i, j] = mo[mm]
            overlap_test[i, j] = abs(np.sum(mo[mm] * modes[mm]))
        print(f"  {f:+6.1f} THz: converged {inf['converged']} (res {inf['res_max']:.2e}); |<F_m(w)|F_m(w0)>| for "
              f"m = {TEST_MODES}: {np.array2string(overlap_test[i], precision=6)}", flush=True)
    bulk = g3.bulk_dispersion()
    print(f"bulk silica at {g3.LAMBDA0} um: beta2 = {bulk['beta2_ps2_per_km']:.4f} ps^2/km "
          f"(h = 2: {bulk['beta2_h2']:.4f}), beta3 = {bulk['beta3_ps3_per_km']:.5f} ps^3/km "
          f"(h = 4: {bulk['beta3_h4']:.5f})", flush=True)

    wall = time.time() - t_all
    summary = dict(
        fiber=args.fiber, x=x, y=y, dx=dx, dy=dy, nr=nr, betas=betas, numpy_residual=resid, guided_count=np.int64(Ng),
        guided_idx=np.asarray(guided_idx, np.int64), V_clad=V_clad, lowdin_U_guided=U.cpu().numpy(),
        lowdin_gram_err=gram_err, S15=S15, betas15=betas[:15].copy(), gamma_eff=gamma_eff, lam00=lam00, dk1=dk1,
        k_ref=k_ref, k1_ref=k1_ref, nS_prime_omega0=nS_prime, omega0=OMEGA0, k0=K0, n0=N0, n2=N2, c_um_per_ps=C_UM_PER_PS,
        delta_omega=dw, lam_plus=lam_pm[+1], lam_minus=lam_pm[-1], dlam_domega=dlam_dw, group_delay_ps_per_m=gd,
        test_offsets_THz=np.asarray(TEST_OFFSETS_THZ), test_modes=np.asarray(TEST_MODES), betas_test=betas_test,
        overlap_test=overlap_test, beta2_bulk_ps2_per_km=bulk["beta2_ps2_per_km"],
        beta3_bulk_ps3_per_km=bulk["beta3_ps3_per_km"], bulk_json=json.dumps(bulk),
        solver_info=json.dumps({"omega0": info0}),
        meta=g3.provenance_json(dev, extra_files=[os.path.abspath(__file__), os.path.join(HERE, "mode_solver_gpu.py"),
                                                  os.path.join(HERE, "driver2d.py"),
                                                  os.path.join(HERE, "fiber_bundle.py")],
                                run_seconds=wall, params=vars(args)))
    np.savez(out, modes=modes, modes_test=modes_test, **summary)
    stem = out[:-4] if out.endswith(".npz") else out
    np.savez(stem + "_summary.npz", **summary)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) and {stem}_summary.npz; wall {wall:.1f} s", flush=True)


if __name__ == "__main__":
    main()
