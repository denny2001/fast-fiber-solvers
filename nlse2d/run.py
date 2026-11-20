#!/usr/bin/env python
"""Propagate one round of B trajectories through one fiber and write one round file (PLAN_LEVEL_1 sections 3.1, 3.4, 4.1).

    python run_3m.py --params <scheme>/params_P3e+05.yaml --out rounds/ --round 1 [--seed S] [--device cpu|cuda]
    python run_3m.py --params <scheme>/params_P3e+05.yaml --check-launch-2025      # launch regression, no propagation

Seed rule (PLAN_LEVEL_1 section 1): seed = 10000 k + 100 p + r, where k is the leading digit of the name of the
directory holding the params file (1wu-grin-squeezed -> 1), p = 0 for input_power 3e5 W and 1 for 1e6 W, and r is the
round number. `--seed` overrides the rule; the rule is used when `--round` is given and the directory name and the
power both fit it, and the YAML's own `seed:` is used otherwise (the stage-2 scan directories carry a manifest of
seeds instead of following the rule).

The launch field, the modal projection and the physics constants are those of `thermalization_mce_2025_reference.py`;
`--check-launch-2025` verifies that by building the launch twice with the same seed, once through this driver's code
and once through a literal transcription of the 2025 driver, and printing the largest difference.

Stage 2 (2026-09-17) adds two launch patterns and two disorder models, all switched from the YAML (defaults reproduce
the stage-1 behavior exactly; see `common/RUN_DRIVER.md` and `common/params_template.yaml`):

    launch: gaussian | shell | rj | mode   launch_M: guided | 15     launch_H_over_beta0P: 4.0    launch_s_frac: 0.5
    disorder_type: random | linear | bandlimited | none
    disorder_rms, disorder_lperp_um, disorder_lz_um, disorder_update_steps

2026-09-22 adds one physics knob, also switched from the YAML and also defaulting to the previous behavior:

    kerr_scale: 1.0     the solver's n2 is kerr_scale * N2; 0.0 is strictly linear propagation

2026-09-23 adds provenance only (no change to any array or to the physics): `meta` also carries the source text and
sha256 of this driver and of every module it imports from common/, the verbatim params yaml, the command line, the
modes file's size and mtime, the Python, numpy and PyYAML versions and the SEED / ROUND / SLURM environment, so that
a round file alone gives back the code and the parameters that produced it (`common/PROVENANCE.md`,
`common/extract_code_from_round.py`).

2026-09-28 (../../2026-09-27-few-mode-thermal/PLAN_LEVEL_1.md section 1.4) adds, all off by default:

    launch: gaussian_guided   the Gaussian projected on the Loewdin basis of the guided modes only, phases of the
                              modes above the fundamental randomized with numpy, re-synthesized from those modes
    absorber_width_um: 0.0    width of the absorbing layer at each window edge (0 = the one-pixel zero only)
    absorber_strength:        its peak attenuation rate a_max (1/um, on the field amplitude); needed when the width > 0

and, for a fiber with an Rc key only, the disorder log `disorder_sigma_core` / `disorder_annulus_max`. The guided-mode
threshold uses fibers.n_clad, and the bundle is fibers/fiber_<fiber>_M<M_basis>.npz (M_basis = 15 for every fiber
without the key, so every existing path is unchanged).

2026-10-04 (../../2026-10-04-coherence-agreement/PLAN_LEVEL_1.md section 1) adds, off by default:

    disorder_off_um: null     um like L; the disorder (any disorder_type) is switched off from the first step whose
                              start z_i >= disorder_off_um on, and the rest of the run is disorder-free (gp_solver module
                              docstring); null = never. Ignored, with a printed note, when disorder_type is none.

2026-10-06 (../../2026-10-04-coherence-agreement/PLAN_LEVEL_0.md "Ramp test") adds, off by default:

    disorder_ramp_um: null    [z1, z2] in um, 0 <= z1 <= z2; the disorder is full for z < z1, multiplied by
                              (z2 - z)/(z2 - z1) for z1 <= z < z2 (z of the step at which the potential is rebuilt), and
                              switched off from z2 on exactly as disorder_off_um = z2 (gp_solver module docstring, "Disorder
                              ramped down between z1 and z2"); null = no ramp. Cannot be combined with disorder_off_um.
                              Ignored, with a printed note, when disorder_type is none.

2026-11-18 (release) adds the step method B1-FG, off by default:

    step_method: strang       strang (default): the Strang step of solver.py at dz. B1-FG: the force-gradient step of
                              solver_fg.py at step_um, with the absorbing layer of the tests (docs/METHOD_2D.md).
    step_um: null             um; the B1-FG step h. Needed for B1-FG and refused for strang. h must divide the
                              disorder block disorder_update_steps dz, L, output_every_um and disorder_off_um.

Without the two keys, the run is the run of the previous version: the same solver call and the same arrays. With
B1-FG, dz and disorder_update_steps only set the disorder block, and L_pert is not used. The outputs of B1-FG are at
exactly z = j output_every_um and at L. The keys step_method and step_um then go into `params`, and `meta` gets
step_method, step_um and the record `solver_fg`. load_params refuses with ValueError each input that B1-FG does not
support (check_fg_params).
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import socket
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REF_COMMON = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
sys.path.insert(1, REF_COMMON)                                  # fibers and model2d (the reference solver D)
import fibers                                                   # noqa: E402
from solver import (split_step_pert_to_mode_torch_fast as split_step_pert_to_mode_torch,   # noqa: E402
                               output_z_coords, disorder_off_step, disorder_ramp_steps, SOLVER_IMPL)

HERE = os.path.dirname(os.path.abspath(__file__))


def _common_sources():
    """{name: (file name, source text, sha256)} for this driver and every module loaded from common/, read now.

    Called once at import time, right after the imports above, so the text is the one Python has just compiled
    (not whatever is on disk when the round file is written hours later). The driver itself is always stored under
    the name `run_3m`, which keeps the pre-existing key `sha256_run_3m`; its file name is kept in `code_files`.
    """
    here = os.path.realpath(HERE)
    paths = {"run_3m": os.path.realpath(os.path.abspath(__file__))}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        # absolute paths only: some extension modules (torch._classes) carry a bare relative __file__
        if (isinstance(f, str) and os.path.isabs(f) and f.endswith(".py") and os.path.isfile(f)
                and os.path.dirname(os.path.realpath(f)) in (here, REF_COMMON)
                and os.path.realpath(f) != paths["run_3m"] and name != "__main__"):
            paths[name] = os.path.realpath(f)
    out = {}
    for name, path in paths.items():
        with open(path, "rb") as fh:
            raw = fh.read()
        out[name] = (os.path.basename(path), raw.decode("utf-8"), hashlib.sha256(raw).hexdigest())
    return out


CODE_SOURCES = _common_sources()        # run_3m (this driver), solver, model2d, fibers
# The solver module. Its sha256 goes into the meta record (key solver_impl). docs/VALIDATION.md lists the tested md5.
SOLVER_MODULE = "solver"
DTYPES = {"complex128": torch.cdouble, "complex64": torch.cfloat}
POWER_INDEX = {3.0e5: 0, 1.0e6: 1}          # p of the seed rule
K0 = 2 * np.pi / 1.064                      # 1/um
N0 = 1.472
N2 = 3.2e-20 * 1e12                         # um^2/W, the physical Kerr coefficient of silica at 1064 nm
# kerr_scale (YAML, default 1.0) multiplies N2 at the solver call and nowhere else: the launch is built from the
# linear eigenmodes and the launch diagnostics are linear quantities, so neither reads N2 (grep confirms N2 appears
# only here and in the split_step_pert_to_mode_torch call). kerr_scale: 0 therefore gives a strictly linear
# propagation, because the solver's Kerr factor is exp(1j k0 n2 |psi|^2 dz) with the prefactor k0 n2 dz = 0 exactly.
# Disorder log of a fiber with an Rc key (2026-09-28): the annulus Rc < r < Rc + DISORDER_LOG_ANNULUS_UM.
DISORDER_LOG_ANNULUS_UM = 10.0
MODES_NAME = "eigenmodes1064_200_res512.npy"
EIGVALS_NAME = "eigenvalues1064_200_res512.npy"

# Launch amplitude convention. AMP_DENOM_FACTOR multiplies pi sigma^2 under the square root:
#   2.0 -> amp = sqrt(P / (2 pi sigma^2)), so the Gaussian carries P/2 (the spelling in the 2026-03 reference file)
#   1.0 -> amp = sqrt(P / (pi sigma^2)),   so the Gaussian carries P
# Settled 2026-09-16 against the measured z = 0 values of the 2025 production runs (seed 45, nominal 3e5 W, 20
# trajectories, common/smoke/ref2025_z0_P3e+05_seed45.npz): factor 2.0 reproduces those runs at exactly half the
# power on every trajectory, factor 1.0 reproduces them to 2e-15. The 2025 runs therefore used sqrt(P/(pi sigma^2)),
# and the spelling in thermalization_mce_2025_reference.py (dated 2026-03-16, after the runs) is NOT the one the runs
# used. See common/RUN_DRIVER.md, "The launch amplitude convention".
AMP_DENOM_FACTOR = 1.0
AMPLITUDE_NOTE = f"sqrt(P / ({AMP_DENOM_FACTOR:g} pi sigma^2)), Gaussian power = P / {AMP_DENOM_FACTOR:g}"


# --------------------------------------------------------------------------------------------- parameters and seed

FLOAT_KEYS = ("input_power", "sigma", "off_axis", "L", "dz", "max_delta_n", "L_pert", "Lxy", "output_every_um")
INT_KEYS = ("nrun", "xy_res", "n_modes_save")
LAUNCH_KINDS = ("gaussian", "shell", "rj", "mode", "gaussian_guided")
# Stage-2 keys (2026-09-17). Every default reproduces the stage-1 behavior: the 2025 Gaussian launch and the 2025
# `random` disorder, for which the disorder_* keys are ignored.
LAUNCH_DEFAULTS = {
    "launch": "gaussian",             # gaussian | shell | rj
    "launch_M": "guided",             # "guided" (all guided modes) or 15 (the bundle's first-15 Lowdin basis)
    "launch_H_over_beta0P": 4.0,      # H = launch_H_over_beta0P * beta_0 * P, for launch shell and rj
    "launch_s_frac": 0.5,             # only for launch: shell with launch_M: 15; s = launch_s_frac (beta_1-beta_0) P
    "launch_mode_index": None,        # launch: mode; raw index of the single eigenmode (None = guided mode with beta closest to launch_H_over_beta0P * beta_0)
    "launch_mode_group": False,       # launch: mode; True = spread P over the whole degenerate group of that mode with random complex amplitudes
    "disorder_rms": None,             # linear and bandlimited disorder: rms of dn (at r = R0 for linear)
    "disorder_lperp_um": None,        # bandlimited: transverse cutoff wavelength
    "disorder_lz_um": None,           # linear and bandlimited: longitudinal correlation length ("static" = infinite)
    "disorder_update_steps": 10,      # linear and bandlimited: steps between two rebuilds of the potential
}
# Physics knobs added after stage 2 (2026-09-22, the 8kerr-scan question). The default 1.0 is the physical Kerr
# coefficient, so every run made before this key existed is reproduced bit for bit.
PHYSICS_DEFAULTS = {
    "kerr_scale": 1.0,                # n2 used by the solver = kerr_scale * N2; 0.0 = strictly linear propagation
}
# Boundary knobs added 2026-09-28 (2026-09-27-few-mode-thermal). The default width 0.0 is the pre-existing boundary (the
# one-pixel zero at the window edge), and the solver's code path is then untouched.
BOUNDARY_DEFAULTS = {
    "absorber_width_um": 0.0,         # width w of the absorbing layer at each edge; 0 = off
    "absorber_strength": None,        # a_max in 1/um: a(x, y) = a_max max((d_x/w)^2, (d_y/w)^2); required when w > 0
}
# Disorder switch-off added 2026-10-04 (2026-10-04-coherence-agreement). The default None never switches the disorder off,
# and the solver is then called exactly as before (the keyword is passed only when it is set).
QUENCH_DEFAULTS = {
    "disorder_off_um": None,          # um; the disorder is zero for every step starting at z >= disorder_off_um; None = never
    # 2026-10-06: [z1, z2] in um; full disorder before z1, scaled by (z2 - z)/(z2 - z1) up to z2, zero from z2 on; None = no ramp
    "disorder_ramp_um": None,
}


def load_params(path):
    with open(path) as f:
        p = yaml.safe_load(f)
    for key in ("fiber", "input_power", "sigma", "off_axis", "L", "dz", "nrun", "disorder_type", "max_delta_n",
                "L_pert", "xy_res", "Lxy", "output_every_um", "n_modes_save", "dtype", "solver", "save_psi_final"):
        if key not in p:
            raise KeyError(f"{path}: missing parameter '{key}' (see common/params_template.yaml)")
    for key, default in LAUNCH_DEFAULTS.items():
        p.setdefault(key, default)
    for key, default in PHYSICS_DEFAULTS.items():
        p.setdefault(key, default)
    for key, default in BOUNDARY_DEFAULTS.items():
        p.setdefault(key, default)
    for key, default in QUENCH_DEFAULTS.items():
        p.setdefault(key, default)
    # PyYAML follows YAML 1.1, where an exponent needs a sign: "3.0e5" parses as a string and only "3.0e+5" as a
    # float. Coerce every numeric parameter here so both spellings work and the stored params JSON carries numbers.
    for key in FLOAT_KEYS:
        p[key] = float(p[key])
    for key in INT_KEYS:
        p[key] = int(p[key])
    for key in ("launch_H_over_beta0P", "launch_s_frac", "disorder_rms", "disorder_lperp_um"):
        if p[key] is not None and not isinstance(p[key], str):
            p[key] = float(p[key])
    if p["disorder_lz_um"] is not None and not isinstance(p["disorder_lz_um"], str):
        p["disorder_lz_um"] = float(p["disorder_lz_um"])
    p["disorder_update_steps"] = int(p["disorder_update_steps"])
    p["kerr_scale"] = float(p["kerr_scale"])
    p["absorber_width_um"] = float(p["absorber_width_um"] or 0.0)
    if p["absorber_strength"] is not None:
        p["absorber_strength"] = float(p["absorber_strength"])
    p["disorder_off_um"] = parse_disorder_off(p["disorder_off_um"], path)
    p["disorder_ramp_um"] = parse_disorder_ramp(p["disorder_ramp_um"], path)
    if p["disorder_ramp_um"] is not None and p["disorder_off_um"] is not None:
        raise ValueError(f"{path}: disorder_ramp_um and disorder_off_um are mutually exclusive (the ramp [z1, z2] "
                         f"already switches the disorder off at z2); set one of them to null")
    p["seed"] = int(p["seed"])
    p["save_psi_final"] = bool(p["save_psi_final"])
    if p["disorder_type"] in ("none", "None"):
        p["disorder_type"] = None
    if p["dtype"] not in DTYPES:
        raise ValueError(f"{path}: dtype must be one of {sorted(DTYPES)}, got {p['dtype']!r}")
    if p["fiber"] not in fibers.PROFILES:
        raise ValueError(f"{path}: fiber must be one of {sorted(fibers.PROFILES)}, got {p['fiber']!r}")
    if p["launch"] not in LAUNCH_KINDS:
        raise ValueError(f"{path}: launch must be one of {LAUNCH_KINDS}, got {p['launch']!r}")
    if str(p["launch_M"]) not in ("guided", "15"):
        raise ValueError(f"{path}: launch_M must be 'guided' or 15, got {p['launch_M']!r}")
    if p["disorder_type"] in ("linear", "bandlimited") and p["disorder_rms"] is None:
        raise ValueError(f"{path}: disorder_type {p['disorder_type']!r} needs disorder_rms")
    if p["disorder_type"] == "bandlimited" and p["disorder_lperp_um"] is None:
        raise ValueError(f"{path}: disorder_type 'bandlimited' needs disorder_lperp_um")
    if p["kerr_scale"] < 0.0:
        raise ValueError(f"{path}: kerr_scale must be >= 0, got {p['kerr_scale']!r}")
    if p["absorber_width_um"] < 0.0:
        raise ValueError(f"{path}: absorber_width_um must be >= 0, got {p['absorber_width_um']!r}")
    if p["absorber_width_um"] > 0.0 and not (p["absorber_strength"] is not None and p["absorber_strength"] > 0.0):
        raise ValueError(f"{path}: absorber_width_um > 0 needs a positive absorber_strength (1/um)")
    if p["launch"] == "gaussian_guided" and str(p["launch_M"]) != "guided":
        raise ValueError(f"{path}: launch gaussian_guided projects on the guided modes; set launch_M: guided")
    check_fg_params(p, path)
    return p


STEP_METHODS = ("strang", "B1-FG")
FG_ABSORBER = {"absorber_width_um": 40.0, "absorber_strength": 5.0e-3}     # = solver_fg.TESTED_ABSORBER


def step_method_of(p):
    """The step method of a params dict: the key step_method, or "strang" when the key is absent or null."""
    v = p.get("step_method")
    return "strang" if v is None else v


def _multiple_of(value, h):
    """True if the float value is an exact integer multiple of h."""
    q = float(value) / h
    return q == math.floor(q) and int(q) * h == float(value)


def check_fg_params(p, path="params"):
    """Check the keys step_method and step_um (2026-11-18). Without both keys this function changes nothing.

    For B1-FG it converts step_um to float and raises ValueError for each input that solver_fg.py does not support:
    the absorbing layer must be the tested one (FG_ABSORBER), dtype complex128, solver fused_compile, disorder none or
    bandlimited without a disorder log, no ramp, and h must divide the block, L, the output spacing and the switch-off
    z."""
    method = step_method_of(p)
    if method not in STEP_METHODS:
        raise ValueError(f"{path}: step_method must be one of {STEP_METHODS}, got {method!r}")
    if method == "strang":
        if p.get("step_um") is not None:
            raise ValueError(f"{path}: step_um is the step of B1-FG only, and the strang step is dz. Remove step_um "
                             f"or set step_method: B1-FG")
        return
    if p.get("step_um") is None:
        raise ValueError(f"{path}: step_method B1-FG needs step_um (um), for example 10")
    try:
        h = float(p["step_um"])
    except (TypeError, ValueError):
        raise ValueError(f"{path}: step_um must be a number (um), got {p['step_um']!r}")
    if not (h > 0.0 and math.isfinite(h)):
        raise ValueError(f"{path}: step_um must be a positive number (um), got {p['step_um']!r}")
    p["step_um"] = h
    if (p["absorber_width_um"] != FG_ABSORBER["absorber_width_um"]
            or p["absorber_strength"] != FG_ABSORBER["absorber_strength"]):
        raise ValueError(f"{path}: B1-FG is tested only with absorber_width_um: 40 and absorber_strength: 5.0e-3 "
                         f"(docs/METHOD_2D.md), got {p['absorber_width_um']!r} and {p['absorber_strength']!r}")
    if p["dtype"] != "complex128" or p["solver"] != "fused_compile":
        raise ValueError(f"{path}: B1-FG needs dtype: complex128 and solver: fused_compile")
    if p["disorder_type"] not in (None, "bandlimited"):
        raise ValueError(f"{path}: B1-FG supports disorder_type none and bandlimited only, got {p['disorder_type']!r}")
    if p["disorder_ramp_um"] is not None:
        raise ValueError(f"{path}: B1-FG does not support disorder_ramp_um. Use disorder_off_um")
    if p["disorder_type"] is not None and fibers.PROFILES[p["fiber"]].get("Rc") is not None:
        raise ValueError(f"{path}: B1-FG does not write the disorder log of a fiber with an Rc key "
                         f"({p['fiber']}). Use step_method: strang")
    block = int(p["disorder_update_steps"]) * float(p["dz"])
    for name, value in (("the disorder block disorder_update_steps dz", block), ("L", p["L"]),
                        ("output_every_um", p["output_every_um"])):
        if not _multiple_of(value, h):
            raise ValueError(f"{path}: step_um = {h:g} um must divide {name} = {float(value):g} um")
    if (p["disorder_type"] is not None and p["disorder_off_um"] is not None
            and p["disorder_off_um"] < float(p["L"]) and not _multiple_of(p["disorder_off_um"], h)):
        raise ValueError(f"{path}: disorder_off_um = {p['disorder_off_um']:g} um must be a multiple of "
                         f"step_um = {h:g} um")
    if h > 10.0:
        print(f"run_3m: NOTE B1-FG at step_um = {h:g} um: in the 2+1D tests, B1-FG changed the mode-group statistics "
              f"too much above 10 um (docs/METHOD_2D.md)", flush=True)


def parse_disorder_off(v, path="params"):
    """disorder_off_um as None or a float >= 0. None, the YAML null and the strings none / null / never mean never;
    a numeric string ("1.0e6", which YAML 1.1 reads as a string) is converted."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "none", "null", "never"):
            return None
        v = s
    try:
        z = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{path}: disorder_off_um must be null or a number >= 0 (um), got {v!r}")
    if not (z >= 0.0):                                      # also rejects NaN
        raise ValueError(f"{path}: disorder_off_um must be null or a number >= 0 (um), got {v!r}")
    return z


def parse_disorder_ramp(v, path="params"):
    """disorder_ramp_um as None or a list [z1, z2] of two floats with 0 <= z1 <= z2. None, the YAML null and the
    strings none / null / never mean no ramp; numeric strings ("1.0e6", which YAML 1.1 reads as a string) are converted."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "none", "null", "never"):
            return None
        raise ValueError(f"{path}: disorder_ramp_um must be null or a list [z1, z2] of two numbers (um), got {v!r}")
    msg = f"{path}: disorder_ramp_um must be null or a list [z1, z2] of two numbers with 0 <= z1 <= z2 (um), got {v!r}"
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ValueError(msg)
    try:
        z1, z2 = (float(u.strip()) if isinstance(u, str) else float(u) for u in v)
    except (TypeError, ValueError, AttributeError):
        raise ValueError(msg)
    if not (0.0 <= z1 <= z2 < float("inf")):                # also rejects NaN and an infinite z2
        raise ValueError(msg)
    return [z1, z2]


def fiber_geometry(fiber):
    """(R0, delta) of the fiber, from `fibers.profile_meta` when it exists and from `fibers.PROFILES` otherwise.

    `common/fibers.py` was generalized on 2026-09-17 so that PROFILES[name] is a dict (q, R0, delta, p); before that
    it was the squeezing coefficient q alone, with R0 and Delta as module constants. Both are accepted here.
    """
    meta = fibers.profile_meta(fiber) if hasattr(fibers, "profile_meta") else {}
    prof = fibers.PROFILES[fiber]
    R0 = meta.get("R0", prof["R0"] if isinstance(prof, dict) else getattr(fibers, "R0", 25.0))
    delta = meta.get("delta", prof["delta"] if isinstance(prof, dict) else getattr(fibers, "DELTA", 0.0103))
    return float(R0), float(delta)


def scheme_number(params_path):
    """k of the seed rule: the leading digit of the name of the directory containing the params file."""
    name = os.path.basename(os.path.dirname(os.path.abspath(params_path)))
    if not name[:1].isdigit():
        raise ValueError(f"cannot read a scheme number from directory name {name!r}; pass --seed explicitly")
    return int(name[0])


def power_index(input_power):
    for p_val, idx in POWER_INDEX.items():
        if abs(float(input_power) - p_val) <= 1e-6 * p_val:
            return idx
    raise ValueError(f"input_power {input_power:g} W has no power index in the seed rule "
                     f"({sorted(POWER_INDEX)}); pass --seed explicitly")


def derive_seed(params_path, params, round_r):
    return 10000 * scheme_number(params_path) + 100 * power_index(params["input_power"]) + int(round_r)


def _json_default(o):
    """numpy scalars in `meta` (an acceptance rate, a chemical potential) become plain numbers in the JSON."""
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def file_stat(path):
    """(size in bytes, mtime as an ISO string) of a file."""
    st = os.stat(path)
    return int(st.st_size), datetime.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")


PROVENANCE_ENV = ("SEED", "ROUND", "PARAMS", "SLURM_JOB_PARTITION", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")


def provenance_meta(params_path, modes_realpath, fiber):
    """The provenance keys of `meta` (2026-09-23): code, parameter file, inputs, versions, environment.

    For every module in CODE_SOURCES: `source_<name>` (text) and `sha256_<name>` (of the bytes read at import time),
    and `code_files` {name: file name}. `source_changed_during_run` lists the modules whose file on disk no longer has
    that sha256 when the round file is written (the embedded text is still the one that ran).
    """
    with open(params_path, "rb") as f:
        yaml_raw = f.read()
    m = {"code_files": {name: v[0] for name, v in CODE_SOURCES.items()},
         "driver_file": os.path.realpath(os.path.abspath(__file__)),
         "params_yaml_text": yaml_raw.decode("utf-8"),
         "sha256_params_yaml": hashlib.sha256(yaml_raw).hexdigest(),
         "command_line": list(sys.argv),
         "cwd": os.getcwd(),
         "python_version": sys.version,
         "numpy_version": np.__version__,
         "yaml_version": getattr(yaml, "__version__", ""),
         "environment": {k: os.environ[k] for k in PROVENANCE_ENV if k in os.environ}}
    changed = []
    for name, (fname, text, h) in CODE_SOURCES.items():
        m[f"source_{name}"] = text
        m[f"sha256_{name}"] = h
        path = m["driver_file"] if name == "run_3m" else os.path.join(HERE if os.path.exists(os.path.join(HERE, fname)) else REF_COMMON, fname)
        if not os.path.exists(path) or sha256_of(path) != h:
            changed.append(name)
    m["source_changed_during_run"] = changed
    m["modes_file_size_bytes"], m["modes_file_mtime"] = file_stat(modes_realpath)
    efile = os.path.realpath(os.path.join(modes_dir(fiber), EIGVALS_NAME))
    m["eigvals_file"] = efile
    m["eigvals_file_sha256"] = sha256_of(efile)
    bpath = bundle_path(fiber)
    if os.path.exists(bpath):
        m["bundle_file"] = os.path.realpath(bpath)
        m["bundle_file_sha256"] = sha256_of(bpath)
        m["bundle_file_size_bytes"], m["bundle_file_mtime"] = file_stat(bpath)
    return m


# ------------------------------------------------------------------------------------------------------- the launch

def build_launch(modes_t, X, Y, input_power, sigma, off_axis, dx, dy, num_runs, device,
                 float_dtype=torch.double, complex_dtype=torch.cdouble):
    """Launch field and its raw-basis coefficients, exactly as in the 2025 driver.

    Gaussian of amplitude sqrt(P / (AMP_DENOM_FACTOR pi sigma^2)) centered at (off_axis, 0), projected on all 200 raw
    modes, the phases of modes 1..M-1 randomized uniformly per trajectory (mode 0 keeps phase 0), then re-synthesized.
    Always built in double precision so the random-number stream does not depend on the solver's working dtype.
    """
    amp = np.sqrt(input_power / (AMP_DENOM_FACTOR * np.pi * sigma ** 2))
    gauss = amp * np.exp(-((X - off_axis) ** 2 + Y ** 2) / (2 * sigma ** 2))
    psi_gauss = torch.tensor(np.tile(gauss[None], (num_runs, 1, 1)), dtype=complex_dtype, device=device)
    c_initial = torch.einsum('bxy,mxy->bm', psi_gauss, modes_t.conj()) * (dx * dy) ** 0.5
    c_initial[:, 1:] *= torch.exp(1j * 2 * np.pi * torch.rand(
        num_runs, c_initial.shape[1] - 1, dtype=float_dtype, device=device))
    psi_initial = torch.einsum('mxy,bm->bxy', modes_t, c_initial) / (dx * dy) ** 0.5
    return psi_initial, c_initial


# ----------------------------------------------------------------------------- the stage-2 launches (2026-09-17)

def guided_indices(betas200, fiber, n0=N0, k0=K0):
    """Raw-mode indices of the guided modes, in the eigenvalue file's own order.

    A mode is guided when its eigenvalue is below the cladding value of the potential,
    V_clad = k0 (n0^2 - nc^2) / (2 n0) with nc = fibers.n_clad(fiber, n0): above that value the transverse motion is
    allowed in the cladding and the mode is not confined. For a fiber without an Rc key nc = n0 (1 - delta), the same
    number as before 2026-09-28; with Rc it is the raised cladding level n(Rc). Same criterion (and the same number,
    120 of 200 for the base fiber) as `guided_V_clad` / `guided_count_of_200` in the fiber bundle's validation record.
    """
    nc = fibers.n_clad(fiber, n0)
    V_clad = k0 * (n0 ** 2 - nc ** 2) / (2 * n0)
    idx = np.flatnonzero(np.asarray(betas200, float) < V_clad)
    return idx, float(V_clad)


def lowdin_of_modes(F):
    """Löwdin orthogonalization of a set of raw modes F [M, ny, nx] (pixel convention, on the device).

    Returns (U, F_L, gram_err) with G_mn = sum_xy conj(F_m) F_n, U = G^(-1/2) (Hermitian), and the Löwdin modes
    F_L,m = sum_n conj(U)_mn F_n. The conjugate is essential: with G defined from conj(F_m) F_n it is (U)* and not U
    that orthogonalizes the fields (parent CLAUDE.md gotcha 1). `gram_err` is the largest deviation of the Gram matrix
    of F_L from the identity, measured on the fields themselves rather than algebraically.
    """
    M = F.shape[0]
    Fm = F.reshape(M, -1)
    G = Fm.conj() @ Fm.transpose(0, 1)
    G = 0.5 * (G + G.conj().T)                                   # symmetrize the rounding
    evals, evecs = torch.linalg.eigh(G)
    if float(evals.min()) <= 0:
        raise RuntimeError(f"the Gram matrix of the launch basis is not positive definite (min eigenvalue "
                           f"{float(evals.min()):.3e}); the mode set cannot be orthogonalized")
    U = (evecs * evals.rsqrt().to(evecs.dtype)) @ evecs.conj().T
    U = 0.5 * (U + U.conj().T)
    F_L = torch.einsum('mn,nxy->mxy', U.conj(), F)
    FLm = F_L.reshape(M, -1)
    G_L = FLm.conj() @ FLm.transpose(0, 1)
    gram_err = float((G_L - torch.eye(M, dtype=G_L.dtype, device=G_L.device)).abs().max())
    return U, F_L, gram_err


def solve_rj(betas, P, H):
    """Rayleigh-Jeans (T, mu) from sum_m T/(beta_m - mu) = P and sum_m beta_m T/(beta_m - mu) = H.

    The ratio R(mu) = sum beta_m/(beta_m - mu) / sum 1/(beta_m - mu) is the mean beta of the RJ spectrum; it decreases
    monotonically from the mean of the betas (mu -> -inf) to beta_min (mu -> beta_min^-) on the positive-temperature
    branch mu < beta_min, so H/P must lie between beta_min and the mean beta there. When H/P exceeds the mean beta the
    state is a negative-temperature one and the root lies on mu > beta_max, where R rises from beta_max back to the
    mean; that branch is used as a fallback and reported. Solved by bisection (200 halvings, no scipy dependency).

    Returns (T, mu, branch) with branch "positive" or "negative".
    """
    b = np.asarray(betas, float)
    h = float(H) / float(P)
    bmin, bmax, bmean = b.min(), b.max(), b.mean()

    def R(mu):
        w = 1.0 / (b - mu)
        return float((b * w).sum() / w.sum())

    if h < bmean:
        branch = "positive"
        hi = bmin - 1e-12 * max(abs(bmin), 1.0)
        lo = bmin - (bmax - bmin + abs(bmin))
        for _ in range(200):
            if R(lo) > h:
                break
            lo -= (bmax - bmin + abs(bmin))
        else:
            raise RuntimeError("cannot bracket the RJ chemical potential on the positive-temperature branch")
    else:
        branch = "negative"
        lo = bmax + 1e-12 * max(abs(bmax), 1.0)
        hi = bmax + (bmax - bmin + abs(bmax))
        for _ in range(200):
            if R(hi) < h:
                break
            hi += (bmax - bmin + abs(bmax))
        else:
            raise RuntimeError("cannot bracket the RJ chemical potential on the negative-temperature branch")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (R(mid) > h) == (branch == "positive"):
            lo = mid
        else:
            hi = mid
    mu = float(0.5 * (lo + hi))
    T = float(P) / float((1.0 / (b - mu)).sum())
    return T, mu, branch


def draw_shell_occupations(betas, P, H, num_runs, rng, max_tries=1000):
    """Uniform draw on the linear (P, H) shell in budget coordinates: d ~ Dirichlet(1^(N-1)) over the modes above the
    fundamental, f_m = s d_m / (beta_m - beta_0) with s = H - beta_0 P, and f_0 = P - sum_m f_m.

    beta_0 is the smallest of `betas` (the fundamental); draws with f_0 < 0 are off the shell's positive orthant and
    are rejected and redrawn trajectory by trajectory. Returns (f [B, N], acceptance_rate).
    """
    b = np.asarray(betas, float)
    N = b.size
    i0 = int(np.argmin(b))
    others = np.array([m for m in range(N) if m != i0])
    s = float(H) - b[i0] * float(P)
    if s <= 0:
        raise ValueError(f"the budget s = H - beta_0 P = {s:.6g} is not positive; raise launch_H_over_beta0P")
    w = s / (b[others] - b[i0])
    f = np.zeros((num_runs, N))
    drawn = 0
    for t in range(num_runs):
        for _ in range(max_tries):
            d = rng.dirichlet(np.ones(N - 1))
            drawn += 1
            fm = w * d
            f0 = float(P) - fm.sum()
            if f0 >= 0.0:
                f[t, others] = fm
                f[t, i0] = f0
                break
        else:
            raise RuntimeError(f"no draw with f_0 >= 0 in {max_tries} tries; H/(beta_0 P) is too large for this fiber")
    return f, num_runs / drawn


def build_launch_modal(kind, modes_t, betas200, params, dx, dy, num_runs, device, seed, bundle=None):
    """Launch field for `launch: shell`, `rj`, `mode` and `gaussian_guided`, and the record for the round file.

    The basis is the Löwdin orthogonalization of the guided modes (`launch_M: guided`, the default) or the bundle's
    first-15 Löwdin basis (`launch_M: 15`). The occupations are a uniform draw on the linear (P, H) shell (`shell`) or
    the exact Rayleigh-Jeans spectrum of the same (P, H) (`rj`); the phases are uniform and independent in both cases.
    All random numbers come from numpy seeded with the round seed, so the launch does not depend on the GPU model.

    `gaussian_guided` (2026-09-28): the Gaussian of `launch: gaussian` (amplitude sqrt(P / (pi sigma^2)), centered at
    (off_axis, 0), complex128) is projected on the guided raw modes, c_raw,g = sqrt(dx dy) sum_xy conj(F_g) psi, and
    transformed to the Löwdin basis, c_L = U_g c_raw,g, with the same U_g that `shell` uses. Every c_L,m with m >= 1
    is multiplied by exp(i phi_m), phi drawn from numpy.random.RandomState(seed); mode 0 keeps its phase. The field is
    re-synthesized from the Löwdin modes by the code path of `shell`. The launched power is the guided power of the
    Gaussian (the rest of the Gaussian is dropped), and because only phases are drawn, every trajectory has the same
    guided power P_g and the same linear energy H_lin = sum_m beta_m |c_L,m|^2 at z = 0.

    Returns (psi [B, ny, nx], record) where record holds the Löwdin coefficients, the guided index set, the Löwdin
    matrix, the intended raw coefficients and the diagnostics.
    """
    P = float(params["input_power"])
    n0 = N0
    rng = np.random.RandomState(seed)

    if str(params["launch_M"]) == "15":
        if bundle is None:
            raise RuntimeError("launch_M: 15 needs the fiber bundle (fibers/fiber_<fiber>_M15.npz)")
        if np.asarray(bundle["Lowdin_U"]).shape != (15, 15):
            raise RuntimeError(f"launch_M: 15 needs a bundle with M = 15; {params['fiber']} has "
                               f"M = {np.asarray(bundle['Lowdin_U']).shape[0]}")
        idx = np.arange(15)
        U = torch.as_tensor(bundle["Lowdin_U"], dtype=torch.cdouble, device=device)
        F_L = torch.einsum('mn,nxy->mxy', U.conj(), modes_t[:15])
        FLm = F_L.reshape(15, -1)
        gram_err = float((FLm.conj() @ FLm.transpose(0, 1)
                          - torch.eye(15, dtype=torch.cdouble, device=device)).abs().max())
        V_clad = float("nan")
    else:
        idx, V_clad = guided_indices(betas200, params["fiber"], n0)
        U, F_L, gram_err = lowdin_of_modes(modes_t[idx])
    if gram_err > 1e-10:
        raise RuntimeError(f"the Löwdin basis of the launch is not orthonormal: max |Gram - I| = {gram_err:.3e}")
    betas = np.asarray(betas200, float)[idx]
    b0 = float(betas.min())
    Ng = len(idx)

    info = {"launch_kind": kind, "launch_M": str(params["launch_M"]), "N_launch_modes": Ng,
            "V_clad": V_clad, "gram_err": gram_err, "beta_0": b0}
    if kind == "shell" and str(params["launch_M"]) == "15":
        s = float(params["launch_s_frac"]) * (float(np.sort(betas)[1]) - b0) * P
        H = s + b0 * P
        f, acc = draw_shell_occupations(betas, P, H, num_runs, rng)
        info.update(H_over_beta0P=H / (b0 * P), s=s, acceptance=acc, launch_s_frac=float(params["launch_s_frac"]))
    elif kind == "shell":
        H = float(params["launch_H_over_beta0P"]) * b0 * P
        f, acc = draw_shell_occupations(betas, P, H, num_runs, rng)
        info.update(H_over_beta0P=float(params["launch_H_over_beta0P"]), s=H - b0 * P, acceptance=acc)
    elif kind == "rj":
        H = float(params["launch_H_over_beta0P"]) * b0 * P
        T, mu, branch = solve_rj(betas, P, H)
        f = np.tile((T / (betas - mu))[None, :], (num_runs, 1))
        info.update(H_over_beta0P=float(params["launch_H_over_beta0P"]), s=H - b0 * P, acceptance=1.0,
                    rj_T=T, rj_mu=mu, rj_branch=branch)
        if branch == "negative":
            print(f"build_launch_modal: H/P = {H / P:.6g} exceeds the mean beta of the launch modes "
                  f"({betas.mean():.6g}); the RJ solution is on the NEGATIVE-temperature branch (T = {T:.6g}, "
                  f"mu = {mu:.6g} > beta_max = {betas.max():.6g})", flush=True)
    elif kind == "gaussian_guided":
        # the Gaussian of `launch: gaussian`, built on the solver's grid exactly as in run() / build_launch
        x_np, y_np, _, _ = fibers.grid(int(params["xy_res"]), float(params["Lxy"]))
        X, Y = np.meshgrid(x_np, y_np, indexing="ij")
        sigma, off_axis = float(params["sigma"]), float(params["off_axis"])
        amp = np.sqrt(P / (AMP_DENOM_FACTOR * np.pi * sigma ** 2))
        gauss = torch.tensor(amp * np.exp(-((X - off_axis) ** 2 + Y ** 2) / (2 * sigma ** 2)), dtype=torch.cdouble,
                             device=device)
        P_gauss_grid = float((gauss.abs() ** 2).sum(dtype=torch.float64) * (dx * dy))
        idx_t = torch.as_tensor(idx, device=device)
        c_raw_g = (dx * dy) ** 0.5 * torch.einsum('mxy,xy->m', modes_t[idx_t].conj(), gauss)
        c_L0 = (U @ c_raw_g).cpu().numpy()                       # Löwdin coefficients of the Gaussian, [Ng]
        del gauss, c_raw_g
        phi = rng.uniform(0.0, 2 * np.pi, size=(num_runs, Ng - 1))
        c_lowdin_gg = np.tile(c_L0[None, :], (num_runs, 1))
        c_lowdin_gg[:, 1:] = c_lowdin_gg[:, 1:] * np.exp(1j * phi)
        f = np.abs(c_lowdin_gg) ** 2
        P_g = float(np.sum(np.abs(c_L0) ** 2))
        H_meas = float(np.sum(betas * np.abs(c_L0) ** 2))
        info.update(H_over_beta0P=H_meas / (b0 * P_g), s=H_meas - b0 * P_g, acceptance=1.0,
                    launch_guided_capture=P_g / P, launch_H_over_beta0P_measured=H_meas / (b0 * P_g),
                    P_guided=P_g, P_gauss_grid=P_gauss_grid, P_nominal=P, sigma=sigma, off_axis=off_axis,
                    fundamental_is_index0=bool(int(np.argmin(betas)) == 0))
        print(f"build_launch_modal: gaussian_guided (sigma {sigma:g} um at {off_axis:g} um): guided capture "
              f"P_g/P = {P_g / P:.6f} (Gaussian on the grid {P_gauss_grid / P:.6f} P), "
              f"H_lin/(beta_0 P_g) = {H_meas / (b0 * P_g):.6f}, f_0/P_g = {abs(c_L0[0]) ** 2 / P_g:.6f}", flush=True)
    elif kind == "mode":
        # a single eigenmode (H/P = beta_m exactly), or its whole degenerate group with random complex amplitudes
        target = float(params["launch_H_over_beta0P"]) * b0
        if params.get("launch_mode_index") is None:
            m_raw = int(np.asarray(idx)[np.argmin(np.abs(betas - target))])
        else:
            m_raw = int(params["launch_mode_index"])
        pos = int(np.where(np.asarray(idx) == m_raw)[0][0])
        beta_m = float(betas[pos])
        group = np.where(np.abs(betas - beta_m) <= 1e-4 * abs(beta_m))[0]
        f = np.zeros((num_runs, Ng))
        if bool(params.get("launch_mode_group", False)):
            a = rng.normal(size=(num_runs, len(group))) + 1j * rng.normal(size=(num_runs, len(group)))
            w = np.abs(a) ** 2; w /= w.sum(axis=1, keepdims=True)
            f[:, group] = P * w
        else:
            f[:, pos] = P
        H = float((f * betas[None, :]).sum(axis=1).mean())
        info.update(H_over_beta0P=H / (b0 * P), s=H - b0 * P, acceptance=1.0, launch_mode_index=m_raw,
                    launch_mode_beta_over_beta0=beta_m / b0, launch_mode_group=bool(params.get("launch_mode_group", False)),
                    launch_group_indices=[int(np.asarray(idx)[g]) for g in group])
        print(f"build_launch_modal: single-mode launch on raw mode {m_raw} (beta/beta_0 = {beta_m / b0:.4f}, "
              f"group of {len(group)}: raw {[int(np.asarray(idx)[g]) for g in group]}), H/(beta_0 P) = {H / (b0 * P):.4f}", flush=True)
    else:
        raise ValueError(f"build_launch_modal does not handle launch {kind!r}")

    if kind == "gaussian_guided":
        c_lowdin = c_lowdin_gg                  # phases already drawn above (mode 0 keeps the Gaussian's phase)
        P = P_g                                 # the launched power is the guided power of the Gaussian
    else:
        phases = rng.uniform(0.0, 2 * np.pi, size=(num_runs, Ng))
        c_lowdin = np.sqrt(f) * np.exp(1j * phases)
    i0 = int(np.argmin(betas))
    info["f0_frac"] = float(f[:, i0].mean() / P)
    info["H_guided_over_beta0P"] = float((f * betas[None, :]).sum(axis=1).mean() / (b0 * P))
    info["P_modal"] = float(f.sum(axis=1).mean())

    c_L = torch.as_tensor(c_lowdin, dtype=torch.cdouble, device=device)
    psi = torch.einsum('mxy,bm->bxy', F_L, c_L) / (dx * dy) ** 0.5
    c_raw_guided = torch.linalg.solve(U, c_L.transpose(0, 1)).transpose(0, 1)      # inv(U) c_L = G^(1/2) c_L
    c_raw = torch.zeros(num_runs, modes_t.shape[0], dtype=torch.cdouble, device=device)
    c_raw[:, torch.as_tensor(idx, device=device)] = c_raw_guided
    del F_L
    if device.type == "cuda":
        torch.cuda.empty_cache()
    record = {"c_lowdin": c_lowdin, "idx": np.asarray(idx, dtype=np.int64), "U": U.cpu().numpy(),
              "c_raw": c_raw.cpu().numpy(), "f": f, "info": info}
    return psi, record


def _launch_2025_reference(modes_t, X, Y, input_power, sigma, off_axis, dx, dy, num_runs, device):
    """Literal transcription of the launch block of `thermalization_mce_2025_reference.py`, for the regression check.

    That file is dated 2026-03-16, after the 2025 production runs, and its amplitude `sqrt(P/(2 pi sigma^2))` is half
    (in power) the one the runs actually used. It is kept here only to show the difference; the authoritative
    reference is `common/smoke/ref2025_z0_P3e+05_seed45.npz`, the measured z = 0 values of the runs themselves.
    """
    complex_dtype = torch.cdouble
    float_dtype = torch.double
    amp = np.sqrt(input_power / (2 * np.pi * sigma ** 2))
    gauss = amp * np.exp(-((X - off_axis) ** 2 + Y ** 2) / (2 * sigma ** 2))
    psi_gauss = torch.tensor(np.tile(gauss[None], (num_runs, 1, 1)), dtype=complex_dtype, device=device)
    c_initial = torch.einsum('bxy,mxy->bm', psi_gauss, modes_t.conj()) * (dx * dy) ** 0.5
    c_initial[:, 1:] *= torch.exp(1j * 2 * np.pi * torch.rand(
        num_runs, c_initial.shape[1] - 1, dtype=float_dtype, device=device))
    psi_initial = torch.einsum('mxy,bm->bxy', modes_t, c_initial) / (dx * dy) ** 0.5
    return psi_initial, c_initial


# ------------------------------------------------------------------------------------------------------------ files

def modes_dir(fiber):
    return os.path.join(HERE, "fibers", fiber)


def bundle_path(fiber):
    """fibers/fiber_<fiber>_M<M_basis>.npz; M_basis is 15 for every fiber without that key in fibers.PROFILES."""
    return os.path.join(HERE, "fibers", f"fiber_{fiber}_M{fibers.m_basis(fiber)}.npz")


def load_bundle(fiber, required=False):
    """The fiber bundle (Löwdin matrix, betas, S) if it exists; None otherwise (a launch that needs it says so)."""
    path = bundle_path(fiber)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"the launch needs the fiber bundle {path}")
        print(f"run_3m: NOTE no fiber bundle at {path}; the first-15 launch diagnostics are skipped", flush=True)
        return None
    return np.load(path, allow_pickle=True)


def launch_diagnostics(psi, modes_t, bundle, dx, dy):
    """Field power on the grid, the Löwdin M-mode power, the fraction of power outside the first M modes, and the
    double-precision projection of the field on all the raw modes that are kept (M = 15 unless the bundle is smaller;
    it is read from the bundle's Löwdin matrix)."""
    P_field = (psi.abs() ** 2).sum(dim=(-2, -1), dtype=torch.float64) * (dx * dy)
    c_proj = (dx * dy) ** 0.5 * torch.einsum('mxy,bxy->bm', modes_t.conj(), psi)
    P15 = frac_out = None
    if bundle is not None:
        U15 = torch.as_tensor(bundle["Lowdin_U"], dtype=torch.cdouble, device=psi.device)
        M_b = U15.shape[0]
        c15 = torch.einsum('mn,bn->bm', U15, c_proj[:, :M_b])
        P15 = (c15.abs() ** 2).sum(dim=-1)
        frac_out = 1.0 - P15 / P_field
    return P_field, c_proj, P15, frac_out


def load_modes(fiber, device, complex_dtype=torch.cdouble):
    """All 200 raw modes on `device` (memory-mapped from disk, then copied), and the eigenvalues as a numpy array."""
    mfile = os.path.join(modes_dir(fiber), MODES_NAME)
    efile = os.path.join(modes_dir(fiber), EIGVALS_NAME)
    modes_np = np.load(mfile, mmap_mode="r")
    modes_t = torch.tensor(np.ascontiguousarray(modes_np), dtype=complex_dtype, device=device)
    betas = np.load(efile)
    return modes_t, betas, os.path.realpath(mfile)


# ------------------------------------------------------------------------------------------------------------- main

def params_tag(params_path):
    """The params file's tag: its basename without the leading 'params_' and the '.yaml' suffix."""
    name = os.path.basename(params_path)
    if name.endswith(".yaml"):
        name = name[:-len(".yaml")]
    elif name.endswith(".yml"):
        name = name[:-len(".yml")]
    if name.startswith("params_"):
        name = name[len("params_"):]
    return name


def round_file_name(params_path, params, round_r, seed):
    """`round<RR>_<tag>_seed<S>_P<power>.npz`, with the tag left out when it is already the power part of the name.

    For the stage-1 files `params_P3e+05.yaml` the tag is `P3e+05`, which is exactly the trailing `P<power>` field, so
    the name is the stage-1 one, `round01_seed10001_P3e+05.npz`. Every stage-2 condition file carries its own tag
    (`params_shell_bandlimited_1e-3.yaml` -> `round01_shell_bandlimited_1e-3_seed<S>_P1e+05.npz`), which keeps the
    round files of one scan directory apart.
    """
    tag = params_tag(params_path)
    power = f"P{float(params['input_power']):.0e}"
    stem = f"round{round_r:02d}_" + ("" if tag == power else f"{tag}_") + f"seed{seed}_{power}"
    return stem + ".npz"


def resolve_seed(args, params):
    """--seed, else the seed rule 10000 k + 100 p + r when --round is given and the rule applies, else the YAML seed."""
    if args.seed is not None:
        return int(args.seed), "--seed"
    if args.round is not None:
        try:
            return derive_seed(args.params, params, args.round), "the seed rule 10000 k + 100 p + r"
        except ValueError as exc:
            print(f"run_3m: the seed rule does not apply ({exc}); using the YAML seed {int(params['seed'])}",
                  flush=True)
    return int(params["seed"]), "the params file"


def propagate_fg(psi_initial, x_t, y_t, nr_t, n2_used, params, R0_um, modes_out, device, dx, dy, extra_kw):
    """Run B1-FG (solver_fg.FGSolver2D) and return (evolution, psi_final, P_field, z_coords, record).

    evolution [B, nz, M] and P_field [B, nz] are cpu tensors (complex128, float64) at z = 0, at every multiple of
    output_every_um and at L. Each value has the expression of the strang path: the projection
    sqrt(dx dy) sum conj(mode) psi and the power dx dy sum |psi|^2. The import of solver_fg happens here, so a strang
    run loads no B1-FG code. The source and sha256 of solver_fg.py go into CODE_SOURCES for the meta record."""
    import solver_fg
    path = os.path.realpath(solver_fg.__file__)
    with open(path, "rb") as fh:
        raw = fh.read()
    CODE_SOURCES["solver_fg"] = (os.path.basename(path), raw.decode("utf-8"), hashlib.sha256(raw).hexdigest())
    h = float(params["step_um"])
    L = float(params["L"])
    kw = dict(extra_kw)
    if "absorber_width_um" not in kw:
        raise ValueError("step_method B1-FG needs the absorbing layer (absorber_width_um, absorber_strength)")
    s = solver_fg.FGSolver2D(
        h, x_t, y_t, nr_t, K0, N0, n2_used, float(params["dz"]), L, device, psi_initial.shape[0],
        eigenmodes=modes_out, disorder_type=params["disorder_type"], disorder_rms=params["disorder_rms"],
        disorder_lperp_um=params["disorder_lperp_um"], disorder_lz_um=params["disorder_lz_um"],
        disorder_update_steps=params["disorder_update_steps"], R0_um=R0_um, eps=0.0, **kw)
    evo, power, zs = [], [], []

    def record(z, psi):
        evo.append(s.project(psi).cpu())
        power.append((dx * dy * psi.real.square().add_(psi.imag.square()).sum(dim=(-2, -1))).cpu())
        zs.append(float(z))

    psi_final = s.run(psi_initial, field_every_um=float(params["output_every_um"]), on_field=record,
                      desc=f"nlse2d B1-FG h={h:g} um")
    if zs[-1] != L:                                     # L is not a multiple of output_every_um: add the last field
        record(L, psi_final)
    rec = {"n_steps": s.N, "i_off": s.i_off, "impl": solver_fg.SOLVER_FG_IMPL, "describe": s.describe()}
    return (torch.stack(evo, dim=1), psi_final, torch.stack(power, dim=1), np.asarray(zs, dtype=np.float64), rec)


def run(args):
    params = load_params(args.params)
    seed, seed_source = resolve_seed(args, params)
    round_r = int(args.round) if args.round is not None else 0

    fiber = params["fiber"]
    B = int(params["nrun"])
    xy_res, Lxy = int(params["xy_res"]), float(params["Lxy"])
    L, dz = float(params["L"]), float(params["dz"])
    n_modes_save = int(params["n_modes_save"])
    cdtype = DTYPES[params["dtype"]]
    variant = params["solver"]
    output_every = int(round(float(params["output_every_um"]) / dz))
    index_point_every_steps = int(round(float(params["L_pert"]) / dz))
    N_steps = int(L / dz)

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    fname = round_file_name(args.params, params, round_r, seed)
    fpath = os.path.join(out_dir, fname)
    if os.path.exists(fpath):
        sys.exit(f"run_3m.py: refusing to overwrite an existing round file: {fpath}\n"
                 f"Delete it or choose another --round / --out if you really want to rerun this round.")
    tmp_path = os.path.join(out_dir, "." + fname + ".tmp.npz")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"run_3m: fiber={fiber} P={float(params['input_power']):.3g} W B={B} L={L/1e6:.4g} m dz={dz:g} um "
          f"N_steps={N_steps} output_every={output_every} steps L_pert={index_point_every_steps} steps "
          f"dtype={params['dtype']} variant={variant} seed={seed} ({seed_source}) device={device}\n"
          f"        launch={params['launch']} launch_M={params['launch_M']} "
          f"H/(beta0 P)={params['launch_H_over_beta0P']} | disorder={params['disorder_type']} "
          f"rms={params['disorder_rms']} lperp={params['disorder_lperp_um']} um lz={params['disorder_lz_um']} um "
          f"update_every={params['disorder_update_steps']} steps off_from={params['disorder_off_um']} um"
          + (f" ramp={params['disorder_ramp_um']} um" if params["disorder_ramp_um"] is not None else "")
          + (f" | absorber width {params['absorber_width_um']:g} um, strength {params['absorber_strength']:g} 1/um"
             if params["absorber_width_um"] > 0 else ""), flush=True)
    method = step_method_of(params)
    if method == "B1-FG":
        if device.type != "cuda":
            raise ValueError(f"step_method B1-FG needs a CUDA device, got {device}")
        h_fg = float(params["step_um"])
        print(f"run_3m: step_method B1-FG at step_um = {h_fg:g} um: {int(round(L / h_fg))} steps, outputs every "
              f"{int(round(float(params['output_every_um']) / h_fg))} steps, disorder block "
              f"{int(params['disorder_update_steps']) * dz:g} um, no one-pixel zero (dz, N_steps and L_pert above "
              f"are not used for the step)", flush=True)

    x_np, y_np, dx, dy = fibers.grid(xy_res, Lxy)
    X, Y = np.meshgrid(x_np, y_np, indexing="ij")
    x_t = torch.tensor(x_np, dtype=torch.double, device=device)
    y_t = torch.tensor(y_np, dtype=torch.double, device=device)
    nr_t = torch.tensor(fibers.index_profile(x_np, y_np, N0, fiber), dtype=torch.double, device=device)

    np.random.seed(seed)
    torch.manual_seed(seed)

    modes_t, betas, modes_realpath = load_modes(fiber, device)   # betas are not stored in the round file; the
    meta_betas = {"beta0": float(betas[0]), "beta14": float(betas[14])}   # evaluation reads them from the bundle
    bundle = load_bundle(fiber, required=(params["launch"] != "gaussian" and str(params["launch_M"]) == "15"))
    launch_record = None
    if params["launch"] == "gaussian":
        psi_initial, c_initial = build_launch(modes_t, X, Y, float(params["input_power"]), float(params["sigma"]),
                                              float(params["off_axis"]), dx, dy, B, device)
    else:
        psi_initial, launch_record = build_launch_modal(params["launch"], modes_t, betas, params, dx, dy, B,
                                                        device, seed, bundle=bundle)

    # Launch diagnostics, printed for every launch kind (no random numbers are drawn here, so the stream that the
    # solver's disorder uses is the same as before this block existed).
    P_launch, c_proj, P15, frac_out15 = launch_diagnostics(psi_initial, modes_t, bundle, dx, dy)
    msg = (f"run_3m: launch {params['launch']}: field power on the grid mean {P_launch.mean().item():.8g} W "
           f"(min {P_launch.min().item():.8g}, max {P_launch.max().item():.8g})")
    if P15 is not None:
        M_b = int(np.asarray(bundle["Lowdin_U"]).shape[0])
        msg += (f"\n        Lowdin P{M_b} mean {P15.mean().item():.8g} W, fraction of the power outside the first {M_b} "
                f"modes mean {frac_out15.mean().item():.6g} (max {frac_out15.max().item():.6g})")
    if launch_record is not None:
        info = launch_record["info"]
        idx_t = torch.as_tensor(launch_record["idx"], device=device)
        U_t = torch.as_tensor(launch_record["U"], dtype=torch.cdouble, device=device)
        c_L_proj = torch.einsum('mn,bn->bm', U_t, c_proj[:, idx_t])
        c_L_want = torch.as_tensor(launch_record["c_lowdin"], dtype=torch.cdouble, device=device)
        info["proj_vs_intended_max_rel"] = float((c_L_proj - c_L_want).abs().max() / c_L_want.abs().max())
        info["P_field_over_input"] = float(P_launch.mean() / float(params["input_power"]))
        msg += (f"\n        {info['N_launch_modes']} launch modes (launch_M={info['launch_M']}), "
                f"|Gram(F_Lowdin) - I|max = {info['gram_err']:.2e}, "
                f"double-precision z = 0 projection vs the intended Lowdin coefficients: "
                f"max rel {info['proj_vs_intended_max_rel']:.2e}"
                f"\n        H/(beta_0 P) = {info['H_guided_over_beta0P']:.6f} (requested "
                f"{info.get('H_over_beta0P', float('nan')):.6f}), mean f_0/P = {info['f0_frac']:.6f}, "
                f"modal power {info['P_modal']:.8g} W, shell-draw acceptance {info['acceptance']:.4f}")
        if "rj_T" in info:
            msg += f"\n        RJ fit: T = {info['rj_T']:.6g} W/um, mu = {info['rj_mu']:.8g} 1/um ({info['rj_branch']})"
    print(msg, flush=True)

    modes_out = modes_t[:n_modes_save].contiguous()
    del modes_t, c_proj
    if device.type == "cuda":
        torch.cuda.empty_cache()

    R0_um, _delta = fiber_geometry(fiber)
    # The only place N2 is used. kerr_scale 1.0 (the default) passes the physical coefficient unchanged; 0.0 makes the
    # solver's Kerr prefactor k0 n2 dz exactly zero, i.e. strictly linear propagation with the same launch, the same
    # disorder realizations and the same random stream as the nonlinear run at the same seed.
    n2_used = N2 * float(params["kerr_scale"])
    if float(params["kerr_scale"]) != 1.0:
        print(f"run_3m: kerr_scale = {float(params['kerr_scale']):g}, so the solver uses n2 = {n2_used:.6g} um^2/W "
              f"instead of the physical {N2:.6g} um^2/W"
              + (" (strictly linear propagation)" if float(params["kerr_scale"]) == 0.0 else ""), flush=True)
    # 2026-09-28 keyword arguments, passed only when they are switched on, so that a run without them calls the solver
    # exactly as before: the absorbing layer (absorber_width_um > 0), and the disorder log of a fiber with an Rc key
    # (sigma_core and the annulus maximum of every disorder knot; it reads the maps and draws no random numbers).
    extra_kw = {}
    if params["absorber_width_um"] > 0.0:
        extra_kw.update(absorber_width_um=params["absorber_width_um"], absorber_strength=params["absorber_strength"])
    # 2026-10-04: the disorder switched off from z = disorder_off_um on (passed only when set and there is a disorder)
    disorder_off = None
    if params["disorder_off_um"] is not None:
        if params["disorder_type"] is None:
            print(f"run_3m: NOTE disorder_off_um = {params['disorder_off_um']:g} um is ignored: disorder_type is none",
                  flush=True)
        else:
            i_off = disorder_off_step(params["disorder_off_um"], dz, N_steps)
            extra_kw.update(disorder_off_um=params["disorder_off_um"])
            disorder_off = {"disorder_off_um": params["disorder_off_um"], "first_disorder_free_step": i_off,
                            "z_first_disorder_free_step_um": i_off * dz, "never": bool(i_off >= N_steps),
                            "rule": "every step whose start z_i = i dz >= disorder_off_um uses the disorder-free "
                                    "potential; the rest of the run is a disorder_type=None run started from the "
                                    "field at z_i (gp_solver module docstring)"}
            print(f"run_3m: disorder {params['disorder_type']} switched off from step {i_off} (z = {i_off * dz:.10g} um)"
                  + (" = never within L" if i_off >= N_steps else ""), flush=True)
    # 2026-10-06: the disorder ramped down over [z1, z2] and off from z2 on (passed only when set and there is a disorder)
    disorder_ramp = None
    if params["disorder_ramp_um"] is not None:
        if params["disorder_type"] is None:
            print(f"run_3m: NOTE disorder_ramp_um = {params['disorder_ramp_um']} um is ignored: disorder_type is none",
                  flush=True)
        else:
            i1, i2 = disorder_ramp_steps(params["disorder_ramp_um"], dz, N_steps)
            extra_kw.update(disorder_ramp_um=list(params["disorder_ramp_um"]))
            disorder_ramp = {"disorder_ramp_um": list(params["disorder_ramp_um"]), "first_ramp_step": i1,
                             "first_disorder_free_step": i2, "z_first_ramp_step_um": i1 * dz,
                             "z_first_disorder_free_step_um": i2 * dz, "n_ramp_steps": i2 - i1,
                             "never_off": bool(i2 >= N_steps),
                             "rule": "steps with start z_i < z1 use the full disorder; for z1 <= z_i < z2 the disorder "
                                     "dn of the full-disorder run (same draws) is multiplied by (z2 - z_b)/(z2 - z1), "
                                     "z_b the start of the step at which the potential was rebuilt (the "
                                     "disorder_update_steps cadence, and step i1); from the first step with z_i >= z2 "
                                     "on the run is a disorder_type=None run started from the field at z_i, as "
                                     "disorder_off_um = z2 (gp_solver module docstring)"}
            print(f"run_3m: disorder {params['disorder_type']} ramped down from step {i1} (z = {i1 * dz:.10g} um) and "
                  f"switched off from step {i2} (z = {i2 * dz:.10g} um), {i2 - i1} ramp steps"
                  + (" (never switched off within L)" if i2 >= N_steps else ""), flush=True)
    Rc_um = fibers.PROFILES[fiber].get("Rc")
    disorder_log = None
    if Rc_um is not None and params["disorder_type"] in ("linear", "bandlimited"):
        disorder_log = {}
        extra_kw.update(disorder_log=disorder_log, disorder_log_Rc_um=float(Rc_um),
                        disorder_log_annulus_um=DISORDER_LOG_ANNULUS_UM)
    fg_record = None
    if method == "strang":
        t0 = time.time()
        evolution, psi_final, P_field = split_step_pert_to_mode_torch(
            psi_initial, x_t, y_t, dz, nr_t, K0, N0, n2_used, L, output_every, eps=0.0,
            index_point_every_steps=index_point_every_steps, skip_first=0, device=device,
            eigenmodes=modes_out, disorder_type=params["disorder_type"], max_delta_n=float(params["max_delta_n"]),
            dtype=cdtype, variant=variant, return_power=True,
            disorder_rms=params["disorder_rms"], disorder_lperp_um=params["disorder_lperp_um"],
            disorder_lz_um=params["disorder_lz_um"], disorder_update_steps=params["disorder_update_steps"],
            R0_um=R0_um, **extra_kw)
        wall = time.time() - t0
        z_coords = output_z_coords(L, dz, output_every)
    else:
        # B1-FG (2026-11-18): the solver is built here, at the point where solver D builds its disorder object, so
        # that the disorder draws are those of the strang run with the same seed.
        t0 = time.time()
        evolution, psi_final, P_field, z_coords, fg_record = propagate_fg(
            psi_initial, x_t, y_t, nr_t, n2_used, params, R0_um, modes_out, device, dx, dy, extra_kw)
        wall = time.time() - t0
        N_steps = fg_record["n_steps"]
        output_every = int(round(float(params["output_every_um"]) / float(params["step_um"])))
        if disorder_off is not None:
            disorder_off.update(step_method="B1-FG", first_disorder_free_step=fg_record["i_off"],
                                z_first_disorder_free_step_um=fg_record["i_off"] * float(params["step_um"]),
                                never=bool(fg_record["i_off"] >= N_steps),
                                rule="B1-FG: from the step that starts at z = disorder_off_um (a multiple of step_um) "
                                     "on, the potential is disorder-free (solver_fg.py module docstring)")

    evolution = evolution.numpy().astype(np.complex64)
    P_field = P_field.numpy().astype(np.float64)
    if len(z_coords) != evolution.shape[1] or len(z_coords) != P_field.shape[1]:
        raise RuntimeError(f"z grid length {len(z_coords)} does not match evolution {evolution.shape[1]} / "
                           f"P_field {P_field.shape[1]}")
    if z_coords[0] != 0.0 or abs(z_coords[-1] - L) > 1e-9 * L:
        raise RuntimeError(f"z grid must start at 0 and end at L = {L:g} um, got {z_coords[0]} .. {z_coords[-1]}")

    meta = {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "dtype": params["dtype"],
        "variant": variant,
        "steps_per_s": N_steps / wall,
        "traj_steps_per_s": B * N_steps / wall,
        "wall_seconds": wall,
        "modes_file": modes_realpath,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "round": round_r,
        "params_file": os.path.abspath(args.params),
        "output_every_steps": output_every,
        "n_steps": N_steps,
        "betas_check": meta_betas,
        "launch_kind": params["launch"],
        "R0_um": R0_um,
        "kerr_scale": float(params["kerr_scale"]),
        "n2_um2_per_W": n2_used,
        "n2_physical_um2_per_W": N2,
        "solver_impl": {"name": SOLVER_IMPL, "sha256": CODE_SOURCES[SOLVER_MODULE][2]},
    }
    if params["absorber_width_um"] > 0.0:
        meta["absorber"] = {"width_um": params["absorber_width_um"], "strength_per_um": params["absorber_strength"],
                            "profile": "a(x, y) = strength max((d_x/w)^2, (d_y/w)^2), field amplitude times "
                                       "exp(-dz a) once per step, folded into the boundary mask"}
    if fg_record is not None:
        meta["step_method"] = "B1-FG"
        meta["step_um"] = float(params["step_um"])
        meta["solver_impl"] = {"name": fg_record["impl"], "sha256": CODE_SOURCES["solver_fg"][2]}
        meta["solver_fg"] = fg_record["describe"]
        meta["absorber"]["profile"] = ("a(x, y) = strength max((d_x/w)^2, (d_y/w)^2), field amplitude times "
                                       "exp(-step_um a) once per step, no one-pixel zero (solver_fg.py)")
    # sha256_run_3m, sha256_gp_solver (the keys of every earlier round file) and the new provenance keys; the two
    # hashes are now of the bytes read at import time, so that they match the embedded source_<name> text exactly.
    meta.update(provenance_meta(args.params, modes_realpath, fiber))
    arrays = dict(evolution=evolution, z_coords=z_coords, P_field=P_field, seed=np.int64(seed), fiber=fiber)
    if launch_record is not None:
        info = launch_record["info"]
        meta["launch"] = info
        meta["launch_H_over_beta0P"] = info.get("H_over_beta0P")
        arrays.update(launch_kind=params["launch"],
                      launch_H_over_beta0P=np.float64(info.get("H_over_beta0P", np.nan)),
                      launch_guided_idx=launch_record["idx"],
                      launch_c_lowdin=launch_record["c_lowdin"].astype(np.complex128),
                      launch_lowdin_U=launch_record["U"].astype(np.complex128),
                      launch_c_raw=launch_record["c_raw"].astype(np.complex128),
                      launch_f0_frac=np.float64(info["f0_frac"]))
        if params["launch"] == "gaussian_guided":
            arrays.update(launch_guided_capture=np.float64(info["launch_guided_capture"]),
                          launch_H_over_beta0P_measured=np.float64(info["launch_H_over_beta0P_measured"]))
    if disorder_off is not None:
        meta["disorder_off"] = disorder_off
    if disorder_ramp is not None:
        meta["disorder_ramp"] = disorder_ramp
    if disorder_log is not None:
        # [B, n_knots] in the order the knots were drawn (knot j sits at z = j * knot spacing; the last one may lie
        # beyond L, since the solver holds the next knot ahead of the current z)
        arrays.update(disorder_sigma_core=np.asarray(disorder_log["sigma_core"], np.float32),
                      disorder_annulus_max=np.asarray(disorder_log["annulus_max"], np.float32),
                      disorder_knot_z_um=np.asarray(disorder_log["knot_z_um"], np.float64))
        meta["disorder_log"] = {"Rc_um": float(Rc_um), "annulus_um": DISORDER_LOG_ANNULUS_UM,
                                "definition": disorder_log["definition"]}
    arrays.update(params=json.dumps(params, sort_keys=True, default=_json_default),
                  meta=json.dumps(meta, sort_keys=True, default=_json_default))
    if params["save_psi_final"]:
        arrays["psi_final"] = psi_final.cpu().numpy().astype(np.complex64)
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, fpath)

    p0 = P_field[:, 0].mean()
    print(f"run_3m: wrote {fpath} | {meta['steps_per_s']:.1f} steps/s ({meta['traj_steps_per_s']:.3g} traj-steps/s), "
          f"wall {wall:.1f} s | P_field[:,0].mean = {p0:.6g} W, P_field[:,-1].mean/P_field[:,0].mean = "
          f"{P_field[:, -1].mean()/p0:.6f} | nz = {len(z_coords)} (z = 0 .. {z_coords[-1]:.6g} um)", flush=True)


def check_launch_2025(args):
    """Build the launch with this driver and with the 2025 transcription at the same seed; print max |difference|."""
    params = load_params(args.params) if args.params else {
        "fiber": "wu-grin-squeezed", "input_power": 3.0e5, "sigma": 6.0, "off_axis": 10.0, "nrun": 5,
        "xy_res": 512, "Lxy": 300.0}
    seed = int(args.seed) if args.seed is not None else 45
    B = int(args.nrun_check if args.nrun_check else params["nrun"])
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_np, y_np, dx, dy = fibers.grid(int(params["xy_res"]), float(params["Lxy"]))
    X, Y = np.meshgrid(x_np, y_np, indexing="ij")
    modes_t, _, _ = load_modes(params["fiber"], device)
    kw = dict(input_power=float(params["input_power"]), sigma=float(params["sigma"]),
              off_axis=float(params["off_axis"]), dx=dx, dy=dy, num_runs=B, device=device)

    np.random.seed(seed); torch.manual_seed(seed)
    psi_a, c_a = build_launch(modes_t, X, Y, **kw)
    np.random.seed(seed); torch.manual_seed(seed)
    psi_b, c_b = _launch_2025_reference(modes_t, X, Y, **kw)
    dc = (c_a - c_b).abs().max().item()
    dpsi = (psi_a - psi_b).abs().max().item()
    amp_ratio = (c_a.abs().max() / c_b.abs().max()).item()
    scaled = (c_a / amp_ratio - c_b).abs().max().item()
    print(f"check-launch-2025: fiber={params['fiber']} seed={seed} B={B} device={device}")
    print(f"  this driver's amplitude: {AMPLITUDE_NOTE}")
    print(f"  max |c_this - c_2025|     = {dc:.3e}   (scale max|c| = {c_a.abs().max().item():.6g})")
    print(f"  max |psi_this - psi_2025| = {dpsi:.3e}   (scale max|psi| = {psi_a.abs().max().item():.6g})")
    print(f"  amplitude ratio this/2026-03-file = {amp_ratio:.10f} (power ratio {amp_ratio**2:.10f});"
          f" after removing it, max |difference| = {scaled:.3e}")
    print(f"  sum_m |c_0m|^2 = {(c_a[0].abs()**2).sum().item():.8g} W over 200 modes; "
          f"P_field(psi_0) = {((psi_a[0].abs()**2).sum(dtype=torch.float64)*dx*dy).item():.8g} W")
    if dc == 0.0 and dpsi == 0.0:
        print("  identical (0 exactly)")
    elif scaled <= 1e-12 * c_a.abs().max().item():
        print("  identical up to the amplitude factor only. NOTE: thermalization_mce_2025_reference.py is dated "
              "2026-03-16, after the 2025 runs, and its amplitude is NOT the one the runs used; the authoritative "
              "reference is common/smoke/ref2025_z0_P3e+05_seed45.npz. This driver follows the runs.")
    else:
        sys.exit("check-launch-2025: FAILED, the launches differ by more than a global amplitude factor")


def launch_only(args):
    """Build the launch, save the z = 0 coefficients and P_field, and exit without propagating.

    Writes `c_launch` (the coefficients the launch is synthesized from), `c_proj` (the same field projected back on the
    200 raw modes, which is what `evolution[:, 0]` of a round file holds) and `P_field`, so that the launch convention
    can be regressed against the z = 0 values of the 2025 production runs.
    """
    params = load_params(args.params)
    seed = int(args.seed) if args.seed is not None else int(params["seed"])
    B = int(args.nrun_check) if args.nrun_check else int(params["nrun"])
    extra_launch = {}
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_np, y_np, dx, dy = fibers.grid(int(params["xy_res"]), float(params["Lxy"]))
    X, Y = np.meshgrid(x_np, y_np, indexing="ij")

    np.random.seed(seed)
    torch.manual_seed(seed)
    modes_t, betas, modes_realpath = load_modes(params["fiber"], device)
    if params["launch"] == "gaussian":
        psi, c_launch = build_launch(modes_t, X, Y, float(params["input_power"]), float(params["sigma"]),
                                     float(params["off_axis"]), dx, dy, B, device)
    else:
        bundle = load_bundle(params["fiber"], required=(str(params["launch_M"]) == "15"))
        psi, rec = build_launch_modal(params["launch"], modes_t, betas, params, dx, dy, B, device, seed,
                                      bundle=bundle)
        c_launch = torch.as_tensor(rec["c_raw"], dtype=torch.cdouble, device=device)
        print(f"launch-only: {params['launch']} launch on {rec['info']['N_launch_modes']} modes, "
              f"mean f_0/P = {rec['info']['f0_frac']:.6f}, "
              f"H/(beta_0 P) = {rec['info']['H_guided_over_beta0P']:.6f}", flush=True)
        if params["launch"] == "gaussian_guided":
            # the launch check of 2026-09-27-few-mode-thermal (PLAN_LEVEL_1 2.4) reads the Löwdin coefficients here
            extra_launch = {"launch_c_lowdin": rec["c_lowdin"].astype(np.complex128), "launch_guided_idx": rec["idx"],
                            "launch_lowdin_U": rec["U"].astype(np.complex128), "launch_info": json.dumps(
                                rec["info"], sort_keys=True, default=_json_default)}
    c_proj = (dx * dy) ** 0.5 * torch.einsum('mxy,bxy->bm', modes_t.conj(), psi)
    P_field = (psi.abs() ** 2).sum(dim=(-2, -1), dtype=torch.float64) * (dx * dy)

    meta = {"hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__, "device": device.type, "seed": seed, "nrun": B,
            "amplitude": AMPLITUDE_NOTE, "modes_file": modes_realpath,
            "sha256_run_3m": sha256_of(os.path.realpath(os.path.abspath(__file__))),
            "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    out = args.out if args.out.endswith(".npz") else os.path.join(args.out, f"launch_seed{seed}_"
                                                                  f"P{float(params['input_power']):.0e}.npz")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, c_launch=c_launch.cpu().numpy(), c_proj=c_proj.cpu().numpy(), P_field=P_field.cpu().numpy(),
             seed=np.int64(seed), fiber=params["fiber"], params=json.dumps(params, sort_keys=True),
             meta=json.dumps(meta, sort_keys=True), **extra_launch)
    p200 = (c_proj.abs() ** 2).sum(-1).double()
    print(f"launch-only: fiber={params['fiber']} P_nominal={float(params['input_power']):.3g} W seed={seed} B={B} "
          f"device={device}\n  amplitude = {AMPLITUDE_NOTE}\n"
          f"  P_field mean {P_field.mean().item():.8g} W (min {P_field.min().item():.8g}, max {P_field.max().item():.8g})\n"
          f"  sum_m |c_proj|^2 mean {p200.mean().item():.8g} W (min {p200.min().item():.8g}, max {p200.max().item():.8g})\n"
          f"  sum_m |c_launch|^2 = {(c_launch[0].abs()**2).sum().item():.8g} W (phase independent)\n"
          f"  wrote {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True, help="YAML parameter file (see common/params_template.yaml)")
    ap.add_argument("--out", default="rounds/", help="directory for the round file")
    ap.add_argument("--seed", type=int, default=None, help="override the seed rule")
    ap.add_argument("--round", type=int, default=None, help="round number r of the seed rule")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="default: cuda if available")
    ap.add_argument("--check-launch-2025", action="store_true",
                    help="compare the launch against the 2026-03 reference driver's code and exit")
    ap.add_argument("--launch-only", action="store_true",
                    help="build the launch, write its z = 0 coefficients and P_field, and exit without propagating")
    ap.add_argument("--nrun-check", type=int, default=None,
                    help="batch size for --check-launch-2025 and --launch-only")
    args = ap.parse_args()
    if args.check_launch_2025:
        check_launch_2025(args)
    elif args.launch_only:
        launch_only(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
