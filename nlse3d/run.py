#!/usr/bin/env python
"""nlse3d/run.py -- run one (x, y, t) propagation with THE solver (scheme B1-FG, dz = 25 um).

Use:
    python nlse3d/run.py --params <yaml> --out <dir> [--device cuda] [--resume] [--L <um>]

The arguments are those of the driver lib/driver.py. Every driver option works, also --resume and --L.

The step scheme is B1-FG (scheme 4A of S. A. Chin with the force-gradient term, docs/METHOD_3D.md) at dz = 25 um.
The solution differs from that of the Strang step at 5 um of the reference solver. docs/VALIDATION.md gives the
infidelity against a converged reference.

Step length. The task file must hold dz: 25.0 and disorder_update_steps: 10, so that one disorder block is 250 um as
in the reference (50 steps of 5 um). The runner refuses any other values. It does not change dz itself. Thus the
parameters in run_<tag>.npz, in the checkpoint and in the resume check are the parameters of the run.

What this runner does:
    1. It puts nlse3d/lib first on sys.path and imports model3d as g3 (the module name that driver.py uses).
    2. If the environment variable FAST3D_ALLOW_FALLBACK is 1, it raises an exception.
    3. It records the md5 of solver.py, lib/passes.py and lib/kernels.py (docs/VALIDATION.md lists the tested values).
    4. It imports kernels, passes and solver, and it asserts that they use the same model3d module as the driver.
    5. It sets g3.Solver3D to a subclass of ComposedSolver3D with scheme B1-FG. The subclass records each instance
       and the steps of each run() call, and it changes the checkpoint format (below). It changes no arithmetic.
    6. It wraps driver.load_params and checks dz = 25 um and disorder_update_steps * dz = 250 um.
    7. It adds the key "bfast" to the meta JSON of run_<tag>.npz (g3.provenance_json is wrapped).
    8. It calls driver.main(). After the run, it asserts that each instance reports fast_steps equal to the steps
       that run() ran, scheme B1-FG and dz 25 um. It writes <out>/run_<tag>.solver.json.

Checkpoint format. The carried field of B1-FG is phi = K(h/2) psi with h = 25 um. A field of another scheme must not
load. The runner stores the field under the key "phi_composed" and leaves out the key "phi". Thus:
    - The reference driver stops with KeyError 'phi' on a checkpoint of this runner.
    - This runner stops with a ValueError on a checkpoint without "phi_composed" (Strang step at 5 um).
    - ComposedSolver3D.load_state also refuses a state of another scheme, dz or coefficient table.

The exit status is that of the driver: 0 done, 3 edge rule.
"""
import hashlib
import hashlib
import json
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
SCHEME = "B1-FG"
DZ_UM = 25.0
BLOCK_UM = 250.0
PACKAGE_FILES = {
    "solver": os.path.join(HERE, "solver.py"),
    "passes": os.path.join(LIB, "passes.py"),
    "kernels": os.path.join(LIB, "kernels.py"),
}
RUNNER_VERSION = "nlse3d run.py 1"
FIELD_KEY = "phi_composed"


def md5_of(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


for _p in (LIB, HERE):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, LIB)                          # model3d, driver, kernels, passes, model2d, fibers
sys.path.insert(1, HERE)                         # solver

if os.environ.get("FAST3D_ALLOW_FALLBACK", "") == "1":
    raise RuntimeError("nlse3d/run.py: FAST3D_ALLOW_FALLBACK=1 is not allowed in production runs; unset it")
MD5_CHECKED = {_name: md5_of(_path) for _name, _path in PACKAGE_FILES.items()}

import torch                                                                 # noqa: E402
import model3d as g3                                                         # noqa: E402  (the name driver.py uses)
import kernels                                                               # noqa: E402
import passes                                                                # noqa: E402
import solver as solver_mod                                                  # noqa: E402

if not (kernels.g3 is g3 and passes.g3 is g3 and solver_mod.g3 is g3):
    raise RuntimeError("nlse3d/run.py: the solver files imported another model3d module than the driver")
if solver_mod.f1 is not kernels or solver_mod.f2 is not passes:
    raise RuntimeError("nlse3d/run.py: solver.py did not import lib/kernels.py and lib/passes.py")

ComposedSolver3D = solver_mod.ComposedSolver3D
INSTANCES = []                   # every solver that run3d builds in this process
RUNS = []                        # (instance index, start step, last step) of each run() call


class SolverTracked(ComposedSolver3D):
    """ComposedSolver3D with scheme B1-FG. It records its instances and the steps of each run() call, and it stores
    the carried field under FIELD_KEY in a checkpoint. No arithmetic changes."""

    def __init__(self, **kwargs):
        if float(kwargs["dz"]) != DZ_UM:
            raise ValueError(f"nlse3d/run.py: dz must be {DZ_UM} um, got {kwargs['dz']}")
        super().__init__(scheme=SCHEME, block_um=BLOCK_UM, **kwargs)
        INSTANCES.append(self)

    def run(self, phi, n_steps, start_step=0, **kwargs):
        steps_before = self.fast_steps
        phi, last, status = super().run(phi, n_steps, start_step=start_step, **kwargs)
        RUNS.append({"instance": INSTANCES.index(self), "start_step": int(start_step), "last_step": int(last),
                     "steps_run": int(last) - int(start_step), "fast_steps_in_run": self.fast_steps - steps_before,
                     "status": status})
        return phi, last, status

    def state(self, phi, step):
        st = super().state(phi, step)
        st[FIELD_KEY] = st.pop("phi")
        st["runner"] = RUNNER_VERSION
        return st

    def load_state(self, st):
        if FIELD_KEY not in st:
            raise ValueError(f"nlse3d/run.py: this checkpoint has no key {FIELD_KEY!r}. It was written by the reference "
                             f"driver (Strang step, scheme {st.get('scheme')!r}). Its carried "
                             f"field is K(dz/2) psi of another step, so it cannot resume a {SCHEME} run at dz = "
                             f"{DZ_UM} um. Start the {SCHEME} run from z = 0.")
        if st.get("scheme") != SCHEME or float(st.get("composed_dz", -1.0)) != DZ_UM:
            raise ValueError(f"nlse3d/run.py: checkpoint of scheme {st.get('scheme')!r} at dz {st.get('composed_dz')} um, "
                             f"not {SCHEME} at {DZ_UM} um")
        st = dict(st)
        st["phi"] = st.pop(FIELD_KEY)
        return super().load_state(st)


SolverTracked.__name__ = ComposedSolver3D.__name__
SolverTracked.__qualname__ = ComposedSolver3D.__qualname__
SolverTracked.__module__ = ComposedSolver3D.__module__
g3.Solver3D = SolverTracked                      # driver.build reads g3.Solver3D at call time

import driver as run3d                                                       # noqa: E402

if run3d.g3 is not g3:
    raise RuntimeError("nlse3d/run.py: driver.py imported another model3d module")

_load_params = run3d.load_params


def load_params_bfg(path, L_override=None):
    """run3d.load_params with the step rule of this runner: dz = 25 um and one disorder block of 250 um."""
    p = _load_params(path, L_override)
    if p["dz"] != DZ_UM:
        raise ValueError(f"nlse3d/run.py: {path} has dz = {p['dz']} um. The {SCHEME} runner needs dz: {DZ_UM}. Set "
                         f"dz: {DZ_UM} and disorder_update_steps: {int(BLOCK_UM / DZ_UM)} in a copy of the task file.")
    if p["disorder_update_steps"] * p["dz"] != BLOCK_UM:
        raise ValueError(f"nlse3d/run.py: {path} has disorder_update_steps = {p['disorder_update_steps']}, a block of "
                         f"{p['disorder_update_steps'] * p['dz']} um. Set disorder_update_steps: "
                         f"{int(BLOCK_UM / DZ_UM)} (block {BLOCK_UM} um, as in the reference).")
    return p


run3d.load_params = load_params_bfg              # run3d.run calls load_params through the module name


def versions():
    import triton
    return {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
            "python": platform.python_version()}


def scheme_record():
    """Scheme, step, coefficients and pinned files of the solver (the same for every instance)."""
    s = INSTANCES[0] if INSTANCES else None
    rec = {"scheme": SCHEME, "dz_um": DZ_UM, "block_um": BLOCK_UM, "field_key": FIELD_KEY,
           "package_files": {k: {"file": v, "md5": MD5_CHECKED[k]} for k, v in PACKAGE_FILES.items()},
           "runner": RUNNER_VERSION, "runner_file": os.path.abspath(__file__), "runner_md5": md5_of(__file__),
           "solver_class": f"{ComposedSolver3D.__module__}.{ComposedSolver3D.__qualname__}",
           "solver_path_expected": solver_mod.SOLVER_PATH,
           "ffts_per_step": solver_mod.FFTS_PER_STEP[SCHEME],
           "absorbers": "spatial mask exp(-dz a(x, y)) once per composed step in the boundary Kerr pass, spectral "
                        "factor exp(-dz a_k) once per composed step in the first potential pass, dz = 25 um"}
    if s is not None:
        rec.update(table=s.table, table_sha=s.table_sha, fit=s.fit, carry_coef=s.carry_coef,
                   boundary_coef=s.boundary_coef, update_every=s.update_every,
                   Omega_k_min=float(s.Omega_k.min()), Omega_k_max=float(s.Omega_k.max()))
    return rec


def solver_identity():
    ident = scheme_record()
    ident.update({"run3d_file": os.path.abspath(run3d.__file__), "run3d_md5": md5_of(run3d.__file__),
                  "gp3d_solver_md5": md5_of(g3.__file__), "host": socket.gethostname(),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""), "argv": list(sys.argv)})
    ident.update(versions())
    ident["fast_steps"] = [getattr(s, "fast_steps", None) for s in INSTANCES]
    ident["solver_path"] = [getattr(s, "solver_path", None) for s in INSTANCES]
    ident["instance_scheme"] = [getattr(s, "scheme", None) for s in INSTANCES]
    ident["instance_dz"] = [getattr(s, "dz", None) for s in INSTANCES]
    ident["runs"] = list(RUNS)
    return ident


_provenance_json = g3.provenance_json


def provenance_json_bfg(device, extra_files=(), **kwargs):
    """g3.provenance_json with the pinned solver files and this runner in the code hashes, plus the key bfast."""
    files = list(extra_files) + list(PACKAGE_FILES.values()) + [os.path.abspath(__file__)]
    meta = json.loads(_provenance_json(device, extra_files=files, **kwargs))
    meta["bfast"] = solver_identity()
    return json.dumps(meta, sort_keys=True, default=str)


g3.provenance_json = provenance_json_bfg       # run3d.write_result calls g3.provenance_json at call time

_ARGS = []
_run = run3d.run


def run_recording_args(args):
    _ARGS.append(args)
    return _run(args)


run3d.run = run_recording_args                 # run3d.main calls run(args) through the module name


def check_and_record(t_start, rc):
    """Assert fast_steps, scheme and dz of every instance and write the record file next to the output."""
    bad = [r for r in RUNS if r["fast_steps_in_run"] != r["steps_run"]]
    for s in INSTANCES:
        if s.solver_path != solver_mod.SOLVER_PATH or s.scheme != SCHEME or s.dz != DZ_UM:
            bad.append({"solver_path": s.solver_path, "scheme": s.scheme, "dz": s.dz})
    ident = solver_identity()
    ident.update(exit_status=rc, wall_s=time.time() - t_start, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 check_fast_steps="PASS" if not bad and RUNS else "FAIL")
    if _ARGS and INSTANCES:
        a = _ARGS[0]
        path = os.path.join(a.out, f"run_{run3d.params_tag(a.params)}.solver.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(ident, fh, indent=1, sort_keys=True, default=str)
        os.replace(tmp, path)
        print(f"nlse3d/run.py: solver record -> {path}", flush=True)
    print(f"nlse3d/run.py: scheme {SCHEME} dz {DZ_UM} um, md5 {MD5_CHECKED}, runs {RUNS}, fast_steps "
          f"{ident['fast_steps']}: {ident['check_fast_steps']}", flush=True)
    if bad or not RUNS:
        raise RuntimeError(f"nlse3d/run.py: check failed (fast_steps, scheme or dz): {bad or RUNS}")


def main():
    t_start = time.time()
    rc = 0
    try:
        run3d.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    check_and_record(t_start, rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
