"""Index profiles of the fibers compared in 2026-09-16-try-3m (PLAN_LEVEL_1 section 2, PLAN_LEVEL_0 section 7).

Every fiber is a graded-index profile with a radial exponent p, a core radius R0, an index contrast Delta and an
optional x^2 y^2 "squeezing" term of coefficient q:

    n(x, y)^2 = n0^2 - 2 n0 nc Delta [ (r^2 / R0^2)^(p/2) + q x^2 y^2 / R0^4 ],   clipped below at n_clad^2,
    nc = n0 (1 - Delta),   r^2 = x^2 + y^2,
    n_clad = nc                                                      (no Rc key: the six fibers of 2026-09-17)
    n_clad^2 = n0^2 - 2 n0 nc Delta (Rc / R0)^p                     (Rc key: the clip is moved to the radius Rc)

The optional key Rc (um, 2026-09-28) raises the cladding level to the core's own value at r = Rc on the axes: the
core expression is unchanged and only the clip moves, so the effective contrast 1 - n_clad/n0 and the cladding value
of the mode potential V_clad = k0 (n0^2 - n_clad^2) / (2 n0) both fall. Every guided-mode threshold in common/ uses
`n_clad` (build_fiber_bundle.py, run_3m.guided_indices, the diagnostic below). The optional key M_basis (default 15)
is the size of the analysis basis of that fiber, i.e. the M of its bundle fibers/fiber_<name>_M<M_basis>.npz.

p = 2 is the parabola of every run before 2026-09-17; p = 3 removes the equidistant mode-shell ladder of the
parabola (and with it the exact four-wave phase matching between shells). q = 0.5 with R0 = 25 um and
Delta = 0.0103 is the base fiber, identical to `mode_solver_2025_baseline.index_profile`; the __main__ block asserts
that identity bit for bit for the three fibers that existed before the generalization.

    name                       q      R0/um   Delta     p     what it varies
    wu-grin-squeezed          0.5     25      0.0103    2     base fiber (all runs so far)
    wu-grin                   0       25      0.0103    2     no squeezing: cylindrical, exact shell degeneracies
    wu-grin-larger-squeezed   10      25      0.0103    2     strong squeezing: shells split by their own spacing
    wu-grin-small             0.5     12.5    0.0103    2     half the core: shorter beat and nonlinear lengths
    wu-grin-p3                0.5     25      0.0103    3     non-parabolic radial profile: unequal shell spacings
    wu-grin-highdelta         0.5     25      0.02      2     twice the contrast: tighter modes, more of them
    wu-grin-fm10              0.5     25      0.0103    2     base core, clip at Rc = 13.50 um: 10 guided modes
                                                                (Rc from the 2D scan of ../2026-09-27-few-mode-thermal/)

Usage: nr = index_profile(x, y, n0, fiber="wu-grin-squeezed")  with x, y 1-D numpy arrays (meshgrid 'ij' inside).
"""
import numpy as np

DELTA = 0.0103     # Delta of the six original fibers; per-fiber values live in PROFILES
R0 = 25.0          # um; ditto
N0 = 1.472         # on-axis index, the same for every fiber

# name -> {"q": squeezing coefficient, "R0": core radius in um, "delta": index contrast, "p": radial exponent,
#          optional "Rc": clip radius in um (absent = clip at nc), optional "M_basis": analysis basis size (absent = 15)}
PROFILES = {
    "wu-grin-squeezed":        {"q": 0.5, "R0": 25.0, "delta": 0.0103, "p": 2},
    "wu-grin":                 {"q": 0.0, "R0": 25.0, "delta": 0.0103, "p": 2},
    "wu-grin-larger-squeezed": {"q": 10.0, "R0": 25.0, "delta": 0.0103, "p": 2},
    "wu-grin-small":           {"q": 0.5, "R0": 12.5, "delta": 0.0103, "p": 2},
    "wu-grin-p3":              {"q": 0.5, "R0": 25.0, "delta": 0.0103, "p": 3},
    "wu-grin-highdelta":       {"q": 0.5, "R0": 25.0, "delta": 0.02, "p": 2},
    # 2026-09-28, ../../2026-09-27-few-mode-thermal/PLAN_LEVEL_0.md: the base fiber with the clip moved inward so that
    # only the first four parabolic shells (10 modes) are guided. Rc = 13.50 um, chosen from the 2D scan
    # 0.3fiber_design (10-mode interval 12.60 to 13.63 um in the 300 um window): smallest shell-4 index margin 5.1e-4,
    # every non-guided state of the 300 um window below 5 % of its power inside r < Rc + 5 um.
    "wu-grin-fm10":            {"q": 0.5, "R0": 25.0, "delta": 0.0103, "p": 2, "Rc": 13.50, "M_basis": 10},
}


def n_clad(fiber, n0=N0, delta=None, R0=None, p=None, Rc=None):
    """Cladding index of the named fiber: the level at which `index_profile` clips n.

    Without an `Rc` key it is nc = n0 (1 - delta), computed by the same expression as before 2026-09-28, so every
    threshold derived from it is bit for bit the old one. With `Rc` it is sqrt(n0^2 - 2 n0 nc delta (Rc/R0)^p), the
    core expression evaluated at r = Rc on an axis (for p = 2 the radial factor is Rc^2 / R0^2). delta, R0 and p
    default to the fiber's own values and follow the same overrides as `index_profile`. The argument Rc (um,
    2026-09-28, default None) overrides the fiber's own `Rc` key in the same way (it also applies to a fiber without
    the key); with Rc=None the result is exactly that of the version without the argument.
    """
    prof = PROFILES[fiber]
    delta = prof["delta"] if delta is None else delta
    R0 = prof["R0"] if R0 is None else R0
    p = prof["p"] if p is None else p
    nc = n0 * (1.0 - delta)
    Rc = prof.get("Rc") if Rc is None else Rc
    if Rc is None:
        return nc
    radial = Rc ** 2 / R0 ** 2 if p == 2 else (Rc / R0) ** p
    return float(np.sqrt(n0 ** 2 - 2.0 * n0 * nc * delta * radial))


def m_basis(fiber):
    """Analysis basis size of the named fiber (the M of its bundle): PROFILES key M_basis, 15 when absent."""
    return int(PROFILES[fiber].get("M_basis", 15))


def index_profile(x, y, n0=N0, fiber="wu-grin-squeezed", delta=None, R0=None, p=None, Rc=None):
    """Refractive index nr[x, y] of the named fiber on the grid x (axis 0) by y (axis 1).

    delta, R0, p and Rc default to the named fiber's own values; pass them only to override the table (Rc: the clip
    radius in um, see `n_clad`; None keeps the fiber's own clip). The clip level is n_clad(...)**2 (see `n_clad`); for
    a fiber without `Rc` that is nc**2 with nc = n0 (1 - delta), the expression of the pre-2026-09-28 version.

    The radial term is evaluated as r^2 (r^2/R0^2)^(p/2 - 1) / R0^2 rather than as (r^2/R0^2)^(p/2), which is the
    same number in exact arithmetic and, at p = 2, reduces to the literal expression of the pre-generalization
    version (the exponent is then exactly 0, the power is exactly 1.0, and the sum and division happen in the same
    order), so the three original fibers are reproduced bit for bit.
    """
    prof = PROFILES[fiber]
    q = prof["q"]
    delta = prof["delta"] if delta is None else delta
    R0 = prof["R0"] if R0 is None else R0
    p = prof["p"] if p is None else p
    nc = n0 * (1.0 - delta)
    X = np.asarray(x, float)[:, None]
    Y = np.asarray(y, float)[None, :]
    r2 = X ** 2 + Y ** 2
    radial = r2 * (r2 / R0 ** 2) ** (p / 2.0 - 1.0)      # = R0^2 (r/R0)^p; exactly r2 when p == 2
    squeeze = q * X ** 2 * Y ** 2 / R0 ** 2
    nr2 = n0 ** 2 - 2.0 * n0 * nc * delta * (radial + squeeze) / R0 ** 2
    nr2 = np.clip(nr2, n_clad(fiber, n0, delta, R0, p, Rc) ** 2, None)
    return np.sqrt(nr2)


def profile_meta(fiber):
    """The fiber's profile parameters plus n0, as a plain dict (what goes into a bundle's `profile` key).

    `Rc` and `M_basis` are appended only when the fiber has them, so the six fibers without them keep the exact
    `profile` string of their existing bundles.
    """
    prof = PROFILES[fiber]
    out = {"fiber": fiber, "q": prof["q"], "delta": prof["delta"], "R0": prof["R0"], "p": prof["p"], "n0": N0}
    for key in ("Rc", "M_basis"):
        if key in prof:
            out[key] = prof[key]
    return out


def grid(xy_res=512, Lxy=300.0):
    """The solver's grid: np.linspace(-Lxy/2, Lxy/2, xy_res); returns x, y, dx, dy (dx = Lxy/(xy_res-1))."""
    x = np.linspace(-Lxy / 2, Lxy / 2, xy_res)
    y = np.linspace(-Lxy / 2, Lxy / 2, xy_res)
    return x, y, x[1] - x[0], y[1] - y[0]


def _legacy_index_profile(x, y, n0, q, delta=DELTA, R0=R0):
    """The pre-2026-09-17 expression, kept only so that __main__ can assert bit-for-bit agreement."""
    nc = n0 * (1.0 - delta)
    X = np.asarray(x, float)[:, None]
    Y = np.asarray(y, float)[None, :]
    r2 = X ** 2 + Y ** 2
    r4 = q * X ** 2 * Y ** 2 / R0 ** 2
    nr2 = n0 ** 2 - 2.0 * n0 * nc * delta * (r2 + r4) / R0 ** 2
    nr2 = np.clip(nr2, nc ** 2, None)
    return np.sqrt(nr2)


if __name__ == "__main__":
    import argparse, importlib.util, os
    ap = argparse.ArgumentParser(description="bit-identity checks of the index profiles")
    ap.add_argument("--preedit-profiles", default=None,
                    help="npz of index_profile arrays written by the pre-2026-09-28 fibers.py (one key per fiber "
                         "name), e.g. ../../2026-09-27-few-mode-thermal/0.2regression/0.2preedit_index_profiles.npz; "
                         "every fiber in it must be reproduced bit for bit")
    cli = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ms25", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode_solver_2025_baseline.py"))
    ms25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms25)
    x, y, dx, dy = grid()

    # (a) the base fiber must equal the 2025 solver's own profile function, bit for bit
    ref = ms25.index_profile(x, y, N0)
    new = index_profile(x, y, N0, "wu-grin-squeezed")
    assert np.array_equal(new, ref), "wu-grin-squeezed no longer reproduces mode_solver_2025_baseline.index_profile"
    print("wu-grin-squeezed vs 2025 index_profile: bit identical (max |diff| =", np.abs(new - ref).max(), ")")

    # (b) every parabolic fiber without Rc must equal the pre-generalization expression (with its own delta and R0),
    # bit for bit; before 2026-09-28 this was asserted for the three original fibers only
    plain_p2 = [name for name, prof in PROFILES.items() if prof["p"] == 2 and "Rc" not in prof]
    for name in plain_p2:
        prof = PROFILES[name]
        old = _legacy_index_profile(x, y, N0, prof["q"], prof["delta"], prof["R0"])
        assert np.array_equal(index_profile(x, y, N0, name), old), f"{name} changed under the generalization"
    print(f"{' / '.join(plain_p2)} vs the pre-generalization expression: bit identical")

    # (c) without Rc the cladding index is the old nc = n0 (1 - delta), exactly
    for name, prof in PROFILES.items():
        if "Rc" not in prof:
            assert n_clad(name) == N0 * (1.0 - prof["delta"]), f"{name}: n_clad differs from n0 (1 - delta)"
    print("n_clad == n0 (1 - delta) exactly for every fiber without Rc")

    # (d) the pre-edit arrays saved by the regression script, when given
    if cli.preedit_profiles:
        pre = np.load(cli.preedit_profiles)
        for name in pre.files:
            same = np.array_equal(index_profile(x, y, N0, name), pre[name])
            assert same, f"{name}: index_profile differs from the pre-edit array in {cli.preedit_profiles}"
        print(f"{len(pre.files)} fibers vs the pre-edit arrays of {cli.preedit_profiles}: bit identical "
              f"({', '.join(pre.files)})")
    else:
        print("(no --preedit-profiles given: the comparison with the pre-edit arrays is skipped)")

    # (e) a fiber with Rc: inside the clip contour it is the same core as the fiber without Rc (bit for bit), and
    # outside it is flat at n_clad
    for name, prof in PROFILES.items():
        if "Rc" not in prof:
            continue
        twin = [t for t, pt in PROFILES.items() if "Rc" not in pt and all(pt[k] == prof[k] for k in ("q", "R0", "delta", "p"))]
        nr = index_profile(x, y, N0, name)
        ncl = n_clad(name)
        above = nr > ncl
        assert np.all(nr[~above] == ncl), f"{name}: the clipped region is not flat at n_clad"
        if twin:
            nr_t = index_profile(x, y, N0, twin[0])
            assert np.array_equal(nr[above], nr_t[above]), f"{name}: the core differs from {twin[0]} inside the clip"
        X_, Y_ = np.meshgrid(x, y, indexing="ij")
        r_edge = np.sqrt(X_ ** 2 + Y_ ** 2)[above].max()
        print(f"{name}: core identical to {twin[0] if twin else '(no twin)'} inside the clip, flat at n_clad = "
              f"{ncl:.9f} outside; Rc = {prof['Rc']} um, largest radius of a core pixel {r_edge:.3f} um")

    k0 = 2 * np.pi / 1.064
    for name, prof in PROFILES.items():
        nr = index_profile(x, y, N0, name)
        nc = n_clad(name)
        core = (nr > nc + 1e-12)
        w0 = np.sqrt(prof["R0"] / (k0 * N0 * np.sqrt(2 * prof["delta"])))
        V_clad = k0 * (N0 ** 2 - nc ** 2) / (2 * N0)
        print(f"{name:24s} q={prof['q']:5.1f} R0={prof['R0']:5.1f} d={prof['delta']:.4f} p={prof['p']}  "
              f"core pixels {core.sum():7d} ({core.sum() * dx * dy / (np.pi * prof['R0']**2):.3f} of pi R0^2)  "
              f"n(0,0)={nr[256, 256]:.6f}  w0={w0:.3f} um (w0/dx = {w0 / dx:.2f})  n_clad={nc:.6f}  "
              f"V_clad={V_clad:.7f} 1/um" + (f"  Rc={prof['Rc']} um  M_basis={m_basis(name)}" if "Rc" in prof else ""))
