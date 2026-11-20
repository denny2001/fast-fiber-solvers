"""Build the M-mode fiber bundle of one fiber (PLAN_LEVEL_1 sections 3.2 and 4.2); M = 15 unless the fiber says otherwise.

A bundle is the small file (about 1 MB) that every later script needs in order to work in the Loewdin-orthogonalized
first-M-mode basis of a fiber: the propagation constants, the Loewdin matrix, the four-mode overlap tensor S, the
Kerr coefficient, and a record of the validations that were run when it was built. The 840 MB raw mode files stay on
the cluster; nothing downstream of this script reads them.

Conventions (parent CLAUDE.md, section "Conventions"):
    raw modes            pixel-normalized, sum_xy |F_m|^2 = 1, kept in the eigsh file order (the 2025 base-fiber
                         file is NOT sorted by beta: modes 6 and 9, and 17 and 18, are swapped)
    Gram                 G_mn = sum_xy F_m^* F_n over the raw first M modes
    Loewdin matrix       U = G^(-1/2)  (Hermitian);  c_lowdin = U @ c_raw
    Loewdin modes        F_lowdin_m = sum_n conj(U)_mn F_raw_n     (the conjugate is essential, gotcha 1)
    S                    S_ijkl = sum_xy F_i^* F_j^* F_k F_l in the Loewdin basis, pixel convention
    gamma_eff            k0 n2 / (dx dy) with the solver's own dx = Lxy/(res-1)  (see the note in the validation JSON)
    modal coefficient    c_m = sqrt(dx dy) sum_xy F_m^* psi

Usage:
    python build_fiber_bundle.py wu-grin-squeezed [--modes-dir DIR] [--out PATH] [--ref-s PATH] [--ref-lowdin PATH]
                                 [--M M] [--fwm-table] [--fwm-power W]

Writes fibers/fiber_<name>_M<M>.npz with the keys of PLAN_LEVEL_1 section 3.2, plus the key `M`.

M (2026-09-28, ../../2026-09-27-few-mode-thermal/PLAN_LEVEL_1.md section 1.3). `--M` defaults to the fiber's
`M_basis` in fibers.PROFILES and to 15 when the fiber has none, so every existing fiber gets the bundle it had before
(same arrays, same `profile` string, same file name). M must be a shell edge of the parabolic ladder (1, 3, 6, 10, 15),
because the closure test and the shell blocks are defined on complete shells. When M equals the guided-mode count, the
closure test reports that nothing is truncated, with the gaps from the top basis beta to V_clad and to the lowest
non-basis beta. For M < 15, or with `--fwm-table`, the bundle also carries `fwm_table`: every index quadruple
(i <= j, k <= l) with shell(i) + shell(j) = shell(k) + shell(l), its detuning beta_i + beta_j - beta_k - beta_l and
its coupling gamma_eff S_ijkl P / M at the power `--fwm-power` (default 9e4 W).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import sqrtm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fibers as fibers_mod

WAVELENGTH = 1.064            # um
N2 = 3.2e-8                   # um^2 / W  (3.2e-20 m^2/W)
M_DEFAULT = 15                # the analysis basis size of every fiber without an M_basis key
K0 = 2.0 * np.pi / WAVELENGTH

# Reference value carried by every pre-2026-09-16 file of this project; it uses dx = Lxy/res rather than the solver's
# dx = Lxy/(res-1). The two differ by 0.39 %. See the "gamma_eff_note" entry of the validation JSON.
GAMMA_EFF_REF = 5.504091325531446e-07


def hermitian_inverse_sqrt(G):
    """U = G^(-1/2) by scipy.sqrtm followed by an inverse, cast to complex128 (parent CLAUDE.md gotcha 2)."""
    Gs = sqrtm(np.asarray(G, dtype=np.complex128))
    U = np.linalg.inv(np.asarray(Gs, dtype=np.complex128))
    U = np.asarray(U, dtype=np.complex128)
    return 0.5 * (U + U.conj().T)          # symmetrize away the sqrtm round-off; G^(-1/2) is Hermitian


def hermitian_inverse_sqrt_eigh(G):
    """U = G^(-1/2) from an eigendecomposition of the Hermitian G, cast to complex128.

    Used for the guided-mode block, where G can be a few hundred wide and `scipy.sqrtm` is both slower and less
    accurate than `eigh`. Returns U and the eigenvalue range of G (a tiny eigenvalue means the raw modes of that
    block are nearly linearly dependent and the orthogonalization is ill conditioned).
    """
    G = np.asarray(G, dtype=np.complex128)
    w, W = np.linalg.eigh(0.5 * (G + G.conj().T))
    U = (W * (w ** -0.5)) @ W.conj().T
    U = np.asarray(U, dtype=np.complex128)
    return 0.5 * (U + U.conj().T), float(w.min()), float(w.max())


def degenerate_groups(betas, rtol=1e-4):
    """Group the mode indices whose betas are equal within rtol.

    The grouping is by value, not by position: the 2025 base-fiber file is not sorted (modes 6 and 9 carry the same
    beta but are not adjacent), so a sequential scan would miss that pair.
    """
    order = np.argsort(betas, kind="stable")
    groups = [[int(order[0])]]
    for pos in order[1:]:
        ref = np.mean([betas[j] for j in groups[-1]])
        if abs(betas[pos] - ref) <= rtol * abs(ref):
            groups[-1].append(int(pos))
        else:
            groups.append([int(pos)])
    return [sorted(g) for g in groups]


# Cumulative mode-shell sizes of the cylindrically symmetric parabolic fiber (parent CLAUDE.md, "Wu-GRIN
# mode-shell-closure M values"): shell p holds p+1 modes, so the first 15 modes are the shells of sizes 1, 2, 3, 4, 5.
SHELL_EDGES = [0, 1, 3, 6, 10, 15]


def shell_edges(M):
    """SHELL_EDGES truncated at M; M must itself be an edge (1, 3, 6, 10, 15)."""
    if M not in SHELL_EDGES[1:]:
        raise ValueError(f"M = {M} is not a shell edge {SHELL_EDGES[1:]}: the basis must hold complete shells")
    return [e for e in SHELL_EDGES if e <= M]


def shell_blocks(betas, edges=SHELL_EDGES):
    """Spread of beta inside each parabolic mode shell among the first M modes (edges from `shell_edges`), in file order."""
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        vals = np.asarray(betas[a:b], float)
        out.append({"indices": list(range(a, b)), "size": b - a, "beta_min": float(vals.min()),
                    "beta_max": float(vals.max()), "spread": float(vals.max() - vals.min()),
                    "beta_mean": float(vals.mean())})
    return out


def s_tensor(F_low, method="blas"):
    """S_ijkl = sum_xy F_i^* F_j^* F_k F_l.

    `blas` forms the pair products A_(ij),xy = F_i^* F_j^* and B_(kl),xy = F_k F_l and contracts them with one matrix
    product; it needs about 2 GB of working memory and a few seconds. `einsum` is the literal
    np.einsum(..., optimize=False) of PLAN_LEVEL_1 section 4.2 and takes about 70 s at M = 15 on a 512^2 grid. The two
    agree to the last bits; `--s-cross-check` measures the difference.
    """
    M_ = F_low.shape[0]
    if method == "einsum":
        return np.einsum("ixy,jxy,kxy,lxy->ijkl", F_low.conj(), F_low.conj(), F_low, F_low, optimize=False)
    Fl = F_low.reshape(M_, -1)
    A = (Fl.conj()[:, None, :] * Fl.conj()[None, :, :]).reshape(M_ * M_, -1)
    B = (Fl[:, None, :] * Fl[None, :, :]).reshape(M_ * M_, -1)
    return (A @ B.T).reshape(M_, M_, M_, M_)


def operator_apply(F, V, T_k):
    """(T + V) F for a stack of modes F[m, x, y]; T applied by FFT exactly as in mode_solver.py."""
    return np.fft.ifft2(T_k[None] * np.fft.fft2(F, axes=(1, 2)), axes=(1, 2)) + V[None] * F


def launch_field(x, y, sigma=6.0, off_axis=10.0, power=1.0):
    """The launch of PLAN_LEVEL_1 section 2 with unit total power: Gaussian sigma um, displaced off_axis um in x."""
    X = x[:, None]
    Y = y[None, :]
    amp = np.sqrt(power / (2.0 * np.pi * sigma ** 2))
    return amp * np.exp(-((X - off_axis) ** 2 + Y ** 2) / (2.0 * sigma ** 2))


def subspace_power(c, G):
    """Power of psi inside the (possibly non-orthogonal) span of the modes whose coefficients are c, = c^dag G^-1 c."""
    return float(np.real(np.vdot(c, np.linalg.solve(G, c))))


def fwm_table(betas, S, gamma_eff, edges, power):
    """Four-wave-mixing detunings and couplings of the M-mode basis (PLAN_LEVEL_1 of 2026-09-27-few-mode-thermal, 1.3).

    Every quadruple (i, j, k, l) with i <= j, k <= l (S_ijkl is symmetric under i <-> j and k <-> l) whose shell
    numbers satisfy s_i + s_j = s_k + s_l, where s_m is the index of the parabolic shell that holds mode m. Columns:
    i, j, k, l, s_i + s_j, dbeta = beta_i + beta_j - beta_k - beta_l (1/um), Re and Im of gamma_eff S_ijkl P / M (1/um),
    and |dbeta| / |gamma_eff S_ijkl P / M| (inf where the coupling vanishes).
    """
    M_ = len(betas)
    shell_of = np.empty(M_, int)
    for s_, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        shell_of[a:b] = s_
    rows = []
    for i in range(M_):
        for j in range(i, M_):
            for k in range(M_):
                for l in range(k, M_):
                    if shell_of[i] + shell_of[j] != shell_of[k] + shell_of[l]:
                        continue
                    db = float(betas[i] + betas[j] - betas[k] - betas[l])
                    g = gamma_eff * S[i, j, k, l] * power / M_
                    ratio = abs(db) / abs(g) if abs(g) > 0 else np.inf
                    rows.append((i, j, k, l, shell_of[i] + shell_of[j], db, g.real, g.imag, ratio))
    return np.array(rows, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fiber", choices=sorted(fibers_mod.PROFILES))
    ap.add_argument("--modes-dir", default=None, help="directory holding eigenmodes/eigenvalues (default ../fibers/<fiber>)")
    ap.add_argument("--out", default=None, help="output npz (default ../fibers/fiber_<fiber>_M<M>.npz)")
    ap.add_argument("--M", type=int, default=None,
                    help="analysis basis size, a shell edge 1, 3, 6, 10 or 15 (default: the fiber's M_basis, else 15)")
    ap.add_argument("--fwm-table", action="store_true",
                    help="write the four-wave-mixing table also when M = 15 (it is always written for M < 15)")
    ap.add_argument("--fwm-power", type=float, default=9.0e4,
                    help="power P (W) of the coupling gamma_eff S_ijkl P / M in the four-wave-mixing table")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--Lxy", type=float, default=300.0)
    ap.add_argument("--nmodes-file", type=int, default=200, help="k in the mode file name")
    ap.add_argument("--ref-s", default=None, help="reference S_tensor_M15_res512.npz for the base fiber check (iv)")
    ap.add_argument("--ref-lowdin", default=None, help="reference npz carrying Lowdin_U for check (iv)")
    ap.add_argument("--sigma", type=float, default=6.0)
    ap.add_argument("--off-axis", type=float, default=10.0)
    ap.add_argument("--extra-launches", default="3.0:0.0,3.0:10.0",
                    help="comma-separated sigma:offset (um) launches whose capture is also recorded, in addition to "
                         "--sigma/--off-axis; PLAN_LEVEL_0 section 7 asks for the sigma = 3 um Gaussian at 0 and 10 um")
    ap.add_argument("--s-method", choices=["blas", "einsum"], default="blas",
                    help="how to contract S; 'blas' (default) is the pairwise matrix product, 'einsum' the literal "
                         "np.einsum(..., optimize=False) of the plan (about 15 min at M = 15)")
    ap.add_argument("--s-cross-check", action="store_true",
                    help="also compute S the other way and report the difference")
    ap.add_argument("--modes-file-label", default=None,
                    help="path to record in the bundle's modes_file key (use the canonical cluster path when the "
                         "bundle is built from a local copy of the same mode file)")
    args = ap.parse_args()
    M = int(args.M) if args.M is not None else int(fibers_mod.PROFILES[args.fiber].get("M_basis", M_DEFAULT))
    edges = shell_edges(M)

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    modes_dir = args.modes_dir or os.path.join(root, "fibers", args.fiber)
    out_path = args.out or os.path.join(root, "fibers", f"fiber_{args.fiber}_M{M}.npz")
    res, Lxy, K = args.res, args.Lxy, args.nmodes_file

    modes_file = os.path.join(modes_dir, f"eigenmodes1064_{K}_res{res}.npy")
    vals_file = os.path.join(modes_dir, f"eigenvalues1064_{K}_res{res}.npy")
    print(f"fiber {args.fiber}   M = {M}   modes {modes_file}", flush=True)

    betas200 = np.load(vals_file).astype(np.float64)
    assert betas200.shape == (K,), betas200.shape
    # The file order is kept exactly as written by eigsh, because the reference S tensor and Loewdin matrix of the base
    # fiber are tied to it. The 2025 base-fiber file is not sorted (modes 6 and 9, and 17 and 18, are out of order).
    sorted_file = bool(np.all(np.diff(betas200) >= -1e-14))
    n_inversions = int(np.sum(np.diff(betas200) < -1e-14))
    print(f"eigenvalue file sorted increasing: {sorted_file} ({n_inversions} inversions); file order is preserved",
          flush=True)

    # memory-map the big file and copy only the first M modes (gotcha: never materialize all 200 on a login node)
    mm = np.load(modes_file, mmap_mode="r")
    print(f"mode file shape {mm.shape} dtype {mm.dtype}", flush=True)
    F_raw = np.ascontiguousarray(np.array(mm[:M], dtype=np.complex128))
    del mm

    x, y, dx, dy = fibers_mod.grid(res, Lxy)
    betas = betas200[:M].copy()
    validation = {"eigenvalue_file_sorted": sorted_file, "eigenvalue_file_inversions": n_inversions}

    # ---- Gram, Loewdin ------------------------------------------------------------------------------------------
    Fl = F_raw.reshape(M, -1)
    G = Fl.conj() @ Fl.T
    G = np.asarray(G, dtype=np.complex128)
    U = hermitian_inverse_sqrt(G)
    F_low = np.einsum("mn,nxy->mxy", U.conj(), F_raw, optimize=False)

    raw_norms = np.real(np.diag(G))
    off_raw = np.abs(G - np.diag(np.diag(G))).max()
    Gl = F_low.reshape(M, -1)
    G_low = Gl.conj() @ Gl.T
    off_low = float(np.abs(G_low - np.diag(np.diag(G_low))).max())
    diag_low_err = float(np.abs(np.diag(G_low) - 1.0).max())
    validation["i_gram_lowdin_offdiag_max"] = off_low
    validation["i_gram_lowdin_diag_err_max"] = diag_low_err
    validation["i_gram_raw_offdiag_max"] = float(off_raw)
    validation["i_raw_pixel_norm_err_max"] = float(np.abs(raw_norms - 1.0).max())
    validation["i_pass"] = bool(off_low < 1e-10 and diag_low_err < 1e-10)
    print(f"(i)   Loewdin Gram: off-diag max {off_low:.3e}, diag err max {diag_low_err:.3e}  "
          f"(raw off-diag max was {off_raw:.3e})", flush=True)

    # ---- (ii) operator residual --------------------------------------------------------------------------------
    nr = fibers_mod.index_profile(x, y, fibers_mod.N0, args.fiber)
    V = (K0 / (2.0 * fibers_mod.N0)) * (fibers_mod.N0 ** 2 - nr ** 2)
    kx = np.fft.fftfreq(res, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(res, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    T_k = (KX ** 2 + KY ** 2) / (2.0 * fibers_mod.N0 * K0)

    LF = operator_apply(F_raw, V, T_k)
    resid = np.linalg.norm((LF - betas[:, None, None] * F_raw).reshape(M, -1), axis=1) / betas
    validation["ii_operator_residual_per_mode"] = [float(v) for v in resid]
    validation["ii_operator_residual_max"] = float(resid.max())
    validation["ii_pass"] = bool(resid.max() < 1e-6)
    print(f"(ii)  operator residual ||(T+V)F - bF||/b: max {resid.max():.3e} over the first {M} raw modes", flush=True)

    # ---- S tensor ----------------------------------------------------------------------------------------------
    t0 = time.time()
    S = np.asarray(s_tensor(F_low, args.s_method), dtype=np.complex128)
    print(f"      S contraction ({args.s_method}) in {time.time() - t0:.1f} s", flush=True)
    validation["S_method"] = args.s_method
    if args.s_cross_check:
        t1 = time.time()
        S_alt = np.asarray(s_tensor(F_low, "einsum" if args.s_method == "blas" else "blas"), dtype=np.complex128)
        d_alt = float(np.abs(S - S_alt).max())
        validation["S_method_cross_check_max_abs_diff"] = d_alt
        print(f"      S cross-check against the other contraction: max |diff| {d_alt:.3e} "
              f"({time.time() - t1:.1f} s)", flush=True)

    herm = float(np.abs(S - np.conj(np.transpose(S, (2, 3, 0, 1)))).max())
    pair_ij = float(np.abs(S - np.transpose(S, (1, 0, 2, 3))).max())
    pair_kl = float(np.abs(S - np.transpose(S, (0, 1, 3, 2))).max())
    validation["iii_S_hermiticity_max"] = herm
    validation["iii_S_pair_ij_max"] = pair_ij
    validation["iii_S_pair_kl_max"] = pair_kl
    validation["iii_pass"] = bool(max(herm, pair_ij, pair_kl) < 1e-12)
    print(f"(iii) S symmetries: hermiticity {herm:.3e}, ij-swap {pair_ij:.3e}, kl-swap {pair_kl:.3e}", flush=True)

    # ---- gamma_eff ---------------------------------------------------------------------------------------------
    gamma_eff = K0 * N2 / (dx * dy)
    gamma_ref_grid = K0 * N2 / (Lxy / res) ** 2
    validation["gamma_eff_solver_dx"] = float(gamma_eff)
    validation["gamma_eff_dx_used_um"] = float(dx)
    validation["gamma_eff_reference_value"] = float(GAMMA_EFF_REF)
    validation["gamma_eff_rel_diff_vs_reference"] = float(abs(gamma_eff - GAMMA_EFF_REF) / GAMMA_EFF_REF)
    validation["gamma_eff_with_Lxy_over_res"] = float(gamma_ref_grid)
    validation["gamma_eff_note"] = (
        "The bundle stores gamma_eff = k0 n2 / (dx dy) with the solver's own dx = Lxy/(res-1) = %.9f um, which is the "
        "spacing of np.linspace(-Lxy/2, Lxy/2, res) that gp_solver and mode_solver both use. Every pre-2026-09-16 file "
        "of this project stores GAMMA_EFF = %.6e, which is k0 n2 / (Lxy/res)^2 with Lxy/res = %.9f um. The two differ "
        "by %.3f %%. The value stored here is the one consistent with the propagation; a comparison with older numbers "
        "must account for the 0.39 %% offset." % (dx, GAMMA_EFF_REF, Lxy / res, 100 * abs(gamma_eff - GAMMA_EFF_REF) / GAMMA_EFF_REF)
    )
    print(f"      gamma_eff (solver dx {dx:.9f}) = {gamma_eff:.9e};  project reference {GAMMA_EFF_REF:.9e}; "
          f"relative difference {abs(gamma_eff - GAMMA_EFF_REF) / GAMMA_EFF_REF:.3e}", flush=True)

    # ---- (v)/(vi) group structure ------------------------------------------------------------------------------
    groups = degenerate_groups(betas, rtol=1e-4)
    group_sizes_by_value = [len(g) for g in groups]
    group_betas = [float(np.mean(betas[g])) for g in groups]
    group_betas_sorted = sorted(group_betas)
    intra_split = [float(betas[g].max() - betas[g].min()) for g in groups]
    max_intra_exact = float(max(intra_split))

    # The physically relevant "group" for a squeezed fiber is the parabolic mode shell that the squeezing splits, so
    # the closure test uses the spread inside the shells of sizes 1, 2, 3, 4, 5 rather than the exact-degeneracy groups.
    shells = shell_blocks(betas, edges)
    max_shell_spread = float(max(s["spread"] for s in shells))

    gap_index = float(betas200[M] - betas200[M - 1])                       # the literal beta_15 - beta_14 of the brief
    gap_robust = float(np.min(betas200[M:]) - np.max(betas200[:M]))        # order-independent separation of the sets
    closure = bool(gap_robust > max_shell_spread)
    spacings = list(np.diff(group_betas_sorted))
    spacing_rel_spread = float((max(spacings) - min(spacings)) / np.mean(spacings)) if len(spacings) > 1 else 0.0

    groups_info = {
        "rtol": 1e-4,
        "groups": [[int(i) for i in g] for g in groups],
        "group_sizes": group_sizes_by_value,
        "group_betas": group_betas,
        "intra_group_splitting": intra_split,
        "max_exact_degeneracy_splitting": max_intra_exact,
        "shells": shells,
        "max_shell_spread": max_shell_spread,
        "beta_15_minus_beta_14": gap_index,
        "gap_min_outside_minus_max_inside": gap_robust,
        "gap_over_max_shell_spread": float(gap_robust / max_shell_spread) if max_shell_spread > 0 else float("inf"),
        "closure": closure,
        "closure_meaning": ("True if every mode outside the first 15 lies above every mode inside it by more than the "
                            "largest spread inside a parabolic mode shell (sizes 1, 2, 3, 4, 5), i.e. the first 15 modes "
                            "are a complete set of shells and the truncation does not cut a shell in half."
                            if M == M_DEFAULT else
                            f"True if every mode outside the first {M} lies above every mode inside it by more than the "
                            f"largest spread inside a parabolic mode shell (sizes {', '.join(str(b - a) for a, b in zip(edges[:-1], edges[1:]))}), "
                            f"i.e. the first {M} modes are a complete set of shells and the truncation does not cut a "
                            f"shell in half."),
        "group_spacing_relative_spread": spacing_rel_spread,
        "note": "Groups are found by value, not by position: the base-fiber eigenvalue file is not sorted.",
    }
    validation["v_group_sizes"] = group_sizes_by_value
    validation["v_shell_sizes"] = [s["size"] for s in shells]
    validation["v_group_spacing_relative_spread"] = spacing_rel_spread
    if args.fiber == "wu-grin":
        validation["v_pass"] = bool(group_sizes_by_value == [1, 2, 3, 4, 5] and spacing_rel_spread < 1e-3)
    validation["vi_beta_15_minus_beta_14"] = gap_index
    validation["vi_gap_min_outside_minus_max_inside"] = gap_robust
    validation["vi_max_shell_spread"] = max_shell_spread
    validation["vi_max_exact_degeneracy_splitting"] = max_intra_exact
    validation["vi_gap_over_max_shell_spread"] = groups_info["gap_over_max_shell_spread"]
    validation["vi_closure"] = closure
    shell_spread_txt = ", ".join("%.3e" % s["spread"] for s in shells)
    print("(v)   exact-degeneracy group sizes %s; shell spreads [%s]; group spacing relative spread %.3e"
          % (group_sizes_by_value, shell_spread_txt, spacing_rel_spread), flush=True)
    print(f"(vi)  beta[{M}]-beta[{M - 1}] = {gap_index:.6e}, min outside - max inside = {gap_robust:.6e}, "
          f"largest shell spread = {max_shell_spread:.6e} (largest exact-degeneracy splitting {max_intra_exact:.3e}), "
          f"ratio {groups_info['gap_over_max_shell_spread']:.4g}, closure {closure}", flush=True)

    # ---- guided-mode count -------------------------------------------------------------------------------------
    # n_clad is n0 (1 - Delta) for a fiber without Rc (the same number as before 2026-09-28) and the raised cladding
    # level n(Rc) for a fiber with Rc (fibers.n_clad)
    nc = fibers_mod.n_clad(args.fiber, fibers_mod.N0)
    V_clad = K0 * (fibers_mod.N0 ** 2 - nc ** 2) / (2.0 * fibers_mod.N0)
    guided_idx = np.nonzero(betas200 < V_clad)[0].astype(np.int64)     # raw indices, in file order
    betas_guided = betas200[guided_idx].astype(np.float64)
    n_guided = int(guided_idx.size)
    validation["guided_cutoff_criterion"] = (
        "A mode counts as guided when its eigenvalue beta is below the cladding value of the potential, "
        "V_clad = k0 (n0^2 - nc^2) / (2 n0) with nc = n0 (1 - Delta): below that value the transverse motion is "
        "classically forbidden in the cladding and the mode decays there."
        + ("" if "Rc" not in fibers_mod.PROFILES[args.fiber] else
           " For this fiber the cladding index is the raised level n_clad = n(Rc) of fibers.n_clad, "
           "sqrt(n0^2 - 2 n0 nc Delta Rc^2/R0^2), and V_clad uses it in place of nc.")
    )
    validation["guided_V_clad"] = float(V_clad)
    validation["guided_count_of_200"] = n_guided
    validation["guided_beta_max_guided"] = float(betas_guided.max()) if n_guided else None
    print(f"      guided modes: {n_guided} of {K} have beta < V_clad = {V_clad:.6f} 1/um", flush=True)
    assert n_guided >= M and list(guided_idx[:M]) == list(range(M)), \
        f"the first {M} raw modes are not the first {M} guided ones (guided_idx[:M] = {guided_idx[:M]})"
    if n_guided == M:
        # closure of a fiber whose analysis basis is its whole guided set: nothing is truncated
        top = float(np.max(betas))
        gap_vclad = float(V_clad - top)
        gap_next = float(np.min(betas200[M:]) - top)
        validation["closure_no_truncation"] = True
        validation["closure_gap_top_basis_to_V_clad"] = gap_vclad
        validation["closure_gap_top_basis_to_lowest_nonbasis"] = gap_next
        validation["closure_margin_top_basis_index_units"] = gap_vclad / K0
        print(f"      closure: no truncation: every guided mode is in the basis (M = {M} = guided count); "
              f"top basis beta {top:.6e}, V_clad - beta_top = {gap_vclad:.6e} 1/um "
              f"({gap_vclad / K0:.3e} in index units), lowest non-basis beta - beta_top = {gap_next:.6e} 1/um",
              flush=True)

    # ---- fundamental-mode scales: A_eff (sets the nonlinear length) and the grid resolution of w0 ---------------
    # A_eff = (sum |F0|^2)^2 / sum |F0|^4 * dx dy; with the pixel normalization sum |F0|^2 = 1 this is dx dy / sum|F0|^4.
    f0 = np.abs(F_raw[0]) ** 2
    A_eff = float((f0.sum() ** 2) / np.sum(f0 ** 2) * dx * dy)
    prof_here = fibers_mod.PROFILES[args.fiber]
    w0_theory = float(np.sqrt(prof_here["R0"] / (K0 * fibers_mod.N0 * np.sqrt(2.0 * prof_here["delta"]))))
    validation["A_eff_fundamental_um2"] = A_eff
    validation["A_eff_note"] = ("(sum_xy |F_0|^2)^2 / sum_xy |F_0|^4 times dx dy, in um^2, for the raw fundamental "
                                "mode; the nonlinear length at power P is A_eff / (k0 n2 P).")
    validation["w0_theory_um"] = w0_theory
    validation["w0_theory_over_dx"] = w0_theory / dx
    validation["first_shell_spacing"] = float(np.sort(betas200)[1] - np.sort(betas200)[0])
    print(f"      A_eff(fundamental) = {A_eff:.4f} um^2;  w0 = sqrt(R0/(k0 n0 sqrt(2 delta))) = {w0_theory:.4f} um "
          f"= {w0_theory / dx:.2f} dx;  beta_1 - beta_0 = {validation['first_shell_spacing']:.6e} 1/um", flush=True)

    # ---- launch capture ----------------------------------------------------------------------------------------
    # The 2025 launch (sigma 6 um at 10 um) first, then the extra launches of PLAN_LEVEL_0 section 7 (a sigma = 3 um
    # Gaussian on axis and at 10 um, which excites many more modes). All of them share the same 200-mode Gram, so the
    # 840 MB mode file is streamed once.
    launches = [(float(args.sigma), float(args.off_axis))]
    for tok in (args.extra_launches or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        s_, o_ = tok.split(":")
        if (float(s_), float(o_)) not in launches:
            launches.append((float(s_), float(o_)))

    psis = [launch_field(x, y, s_, o_, 1.0).astype(np.complex128).ravel() for s_, o_ in launches]
    P_grids = [float(dx * dy * np.sum(np.abs(pp) ** 2)) for pp in psis]
    c15_raws = [np.sqrt(dx * dy) * (F_raw.reshape(M, -1).conj() @ pp) for pp in psis]
    p15s = [float(np.sum(np.abs(U @ cc) ** 2)) for cc in c15_raws]

    # all 200 modes: stream the memory-mapped file in chunks so the 840 MB array is never held whole
    mm = np.load(modes_file, mmap_mode="r")
    c200s = [np.empty(K, dtype=np.complex128) for _ in launches]
    Fall = np.empty((K, res * res), dtype=np.complex128)
    chunk = 25
    for a in range(0, K, chunk):
        b = min(a + chunk, K)
        Fall[a:b] = np.array(mm[a:b], dtype=np.complex128).reshape(b - a, -1)
        for cc, pp in zip(c200s, psis):
            cc[a:b] = np.sqrt(dx * dy) * (Fall[a:b].conj() @ pp)
    del mm
    G200 = np.empty((K, K), dtype=np.complex128)
    for a in range(0, K, chunk):
        b = min(a + chunk, K)
        G200[a:b] = Fall[a:b].conj() @ Fall.T

    # ---- guided-mode Gram and Loewdin matrix -------------------------------------------------------------------
    # The launch and evaluation code needs the orthogonalized basis of ALL guided modes, not only of the first 15.
    # The Gram is the corresponding sub-block of the 200-mode Gram already formed above, so it costs nothing extra.
    gram_guided = np.ascontiguousarray(G200[np.ix_(guided_idx, guided_idx)]).astype(np.complex128)
    U_guided, g_eig_min, g_eig_max = hermitian_inverse_sqrt_eigh(gram_guided)
    validation["guided_gram_eig_min"] = g_eig_min
    validation["guided_gram_eig_max"] = g_eig_max
    validation["guided_gram_offdiag_max"] = float(np.abs(gram_guided - np.diag(np.diag(gram_guided))).max())
    # explicit check on a subset: the Loewdin modes conj(U) F of the first 20 guided modes must be orthonormal
    n_sub = min(20, n_guided)
    F_sub = U_guided.conj()[:n_sub] @ Fall[guided_idx]
    G_sub = F_sub.conj() @ F_sub.T
    off_sub = float(np.abs(G_sub - np.eye(n_sub)).max())
    validation["guided_lowdin_gram_offdiag_max"] = off_sub
    validation["guided_lowdin_gram_subset_size"] = n_sub
    del F_sub, G_sub, Fall
    # the first M guided modes are the first M raw modes, and they are orthogonal to every other guided mode
    # (different eigenvalues), so the guided Gram and its Loewdin matrix must reproduce the M-mode blocks exactly
    d_gram15 = float(np.abs(gram_guided[:M, :M] - G).max())
    d_U15 = float(np.abs(U_guided[:M, :M] - U).max())
    validation["guided_gram_first15_vs_gram_raw_max_abs_diff"] = d_gram15
    validation["guided_lowdin_first15_vs_Lowdin_U_max_abs_diff"] = d_U15
    print(f"      guided Loewdin: N_g = {n_guided}, Gram eigenvalues in [{g_eig_min:.6f}, {g_eig_max:.6f}], "
          f"largest raw off-diagonal {validation['guided_gram_offdiag_max']:.3e}, "
          f"Loewdin Gram identity error on {n_sub} modes {off_sub:.3e}", flush=True)
    print(f"      guided blocks vs the M = {M} quantities: |gram_guided[:{M},:{M}] - gram_raw| {d_gram15:.3e}, "
          f"|Lowdin_U_guided[:{M},:{M}] - Lowdin_U| {d_U15:.3e}", flush=True)
    assert off_sub < 1e-10, f"guided Loewdin Gram identity error {off_sub:.3e} exceeds 1e-10"
    assert d_gram15 < 1e-12, f"gram_guided[:15,:15] differs from gram_raw by {d_gram15:.3e}"
    assert d_U15 < 1e-12, f"Lowdin_U_guided[:15,:15] differs from Lowdin_U by {d_U15:.3e}"

    p200s = [subspace_power(cc, G200) for cc in c200s]
    validation["gram_200_offdiag_max"] = float(np.abs(G200 - np.diag(np.diag(G200))).max())

    # ---- four-wave-mixing table (M < 15, or on request) --------------------------------------------------------
    fwm = None
    if M < M_DEFAULT or args.fwm_table:
        fwm = fwm_table(betas, S, gamma_eff, edges, float(args.fwm_power))
        nontrivial = fwm[np.abs(fwm[:, 5]) > 1e-12 * np.max(np.abs(betas))]
        print(f"      four-wave-mixing table: {len(fwm)} quadruples (i <= j, k <= l, shell sums equal), "
              f"{len(nontrivial)} with nonzero detuning; at P = {args.fwm_power:.3g} W the largest |gamma S P/M| is "
              f"{np.max(np.hypot(fwm[:, 6], fwm[:, 7])):.3e} 1/um", flush=True)

    captures = []
    for (s_, o_), Pg, c15r, p15_, c200_, p200_ in zip(launches, P_grids, c15_raws, p15s, c200s, p200s):
        captures.append({"sigma_um": s_, "off_axis_um": o_, "grid_power": Pg,
                         "fraction_first15": p15_ / Pg, "fraction_all200": p200_ / Pg,
                         "fraction_first15_naive_raw": float(np.sum(np.abs(c15r) ** 2)) / Pg,
                         "fraction_all200_naive_raw": float(np.sum(np.abs(c200_) ** 2)) / Pg})
        print(f"      launch capture (sigma {s_} um at {o_} um): first {M} modes {p15_ / Pg:.6f}, "
              f"all {K} modes {p200_ / Pg:.6f}  (grid power {Pg:.6f} of 1.0)", flush=True)

    P_grid, p15, p200, c15_raw, c200 = P_grids[0], p15s[0], p200s[0], c15_raws[0], c200s[0]
    validation["launch"] = {"sigma_um": args.sigma, "off_axis_um": args.off_axis, "power_W": 1.0,
                            "grid_power": P_grid}
    validation["launch_fraction_first15"] = p15 / P_grid
    validation["launch_fraction_all200"] = p200 / P_grid
    validation["launch_fraction_first15_naive_raw"] = float(np.sum(np.abs(c15_raw) ** 2)) / P_grid
    validation["launch_fraction_all200_naive_raw"] = float(np.sum(np.abs(c200) ** 2)) / P_grid
    validation["launch_captures"] = captures
    validation["launch_fraction_note"] = (
        "Fraction of the launched power inside the span of the modes, computed as c^dag G^-1 c / P with the raw Gram "
        "G, which is the basis-independent subspace power (for the first 15 it equals sum |c_lowdin|^2). The 'naive' "
        "entries are sum |c_raw|^2 / P and are smaller than the subspace power wherever the raw modes are not "
        "orthogonal. The top-level launch_fraction_* keys are the first entry of launch_captures, the 2025 launch."
    )

    # ---- (iv) base-fiber cross-checks --------------------------------------------------------------------------
    if args.ref_s:
        ref = np.load(args.ref_s)
        dbeta = float(np.abs(ref["eigenvalues"][:M] - betas).max())
        dS = float(np.abs(ref["S"] - S).max())
        validation["iv_ref_S_file"] = args.ref_s
        validation["iv_betas_vs_2025_max_abs_diff"] = dbeta
        validation["iv_S_vs_reference_max_abs_diff"] = dS
        validation["iv_S_pass"] = bool(dS < 1e-10)
        validation["iv_betas_pass"] = bool(dbeta < 1e-12)
        print(f"(iv)  betas vs 2025 file: max |diff| {dbeta:.3e};  S vs reference: max |diff| {dS:.3e}", flush=True)
    if args.ref_lowdin:
        refl = np.load(args.ref_lowdin, allow_pickle=True)
        dU = float(np.abs(refl["Lowdin_U"] - U).max())
        validation["iv_ref_lowdin_file"] = args.ref_lowdin
        validation["iv_Lowdin_U_max_abs_diff"] = dU
        validation["iv_Lowdin_U_pass"] = bool(dU < 1e-10)
        print(f"(iv)  Lowdin_U vs reference: max |diff| {dU:.3e}", flush=True)

    # ---- write -------------------------------------------------------------------------------------------------
    profile = fibers_mod.profile_meta(args.fiber)
    grid_meta = {"xy_res": res, "Lxy": Lxy, "dx": float(dx), "dy": float(dy),
                 "dx_convention": "Lxy/(xy_res-1), the spacing of np.linspace(-Lxy/2, Lxy/2, xy_res)"}
    validation["built_from_modes_file"] = os.path.abspath(modes_file)
    validation["built_on"] = os.uname().nodename
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        name=args.fiber,
        profile=json.dumps(profile),
        betas200=betas200.astype(np.float64),
        betas=betas.astype(np.float64),
        groups=json.dumps(groups_info),
        Lowdin_U=U.astype(np.complex128),
        gram_raw=G.astype(np.complex128),
        S=S.astype(np.complex128),
        guided_count=np.int64(n_guided),
        guided_idx=guided_idx.astype(np.int64),
        betas_guided=betas_guided.astype(np.float64),
        gram_guided=gram_guided.astype(np.complex128),
        Lowdin_U_guided=U_guided.astype(np.complex128),
        gamma_eff=np.float64(gamma_eff),
        grid=json.dumps(grid_meta),
        modes_file=args.modes_file_label or os.path.abspath(modes_file),
        validation=json.dumps(validation, indent=1),
        M=np.int64(M),
        **({} if fwm is None else dict(
            fwm_table=fwm,
            fwm_table_columns=json.dumps(["i", "j", "k", "l", "shell_sum", "dbeta_per_um", "coupling_re_per_um",
                                          "coupling_im_per_um", "abs_dbeta_over_abs_coupling"]),
            fwm_power_W=np.float64(args.fwm_power))),
    )
    os.replace(tmp, out_path)
    print("wrote", out_path, f"({os.path.getsize(out_path) / 1e6:.2f} MB)", flush=True)

    fails = [k for k, v in validation.items() if k.endswith("_pass") and not v]
    print("VALIDATION FAILURES:", fails if fails else "none", flush=True)


if __name__ == "__main__":
    main()
