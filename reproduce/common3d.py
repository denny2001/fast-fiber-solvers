"""reproduce/common3d.py -- shared code of the 3+1D checks (time_step_3d.py, roundoff_3d.py, accuracy_3d.py).

Solvers that the checks build, all on the same task, launch, noise and disorder seed:
    reference  model3d.Solver3D (lib/model3d.py): Strang step with compiled kernels, the reference solver.
    F1         kernels.FastSolver3D (lib/kernels.py): Triton passes, bitwise equal to the reference.
    F2         passes.FastSolver3DTL (lib/passes.py): F1 with the time-last layout, equal to round-off.
    solver     solver.ComposedSolver3D (nlse3d/solver.py), scheme B1-FG: THE solver of nlse3d/run.py.

Each solver has its own disorder object with the seed of the task. The disorder draws use the global generator of
the device, so the class Run keeps one generator state for each solver (lock-step runs do not share draws).
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NLSE3D = os.path.join(os.path.dirname(HERE), "nlse3d")
for _p in (os.path.join(NLSE3D, "lib"), NLSE3D):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model3d as g3                                                         # noqa: E402
import driver                                                                # noqa: E402
import kernels                                                               # noqa: E402
import passes                                                                # noqa: E402
import solver as solver_mod                                                  # noqa: E402

TASKDIR = os.path.join(HERE, "tasks3d")
TASKS = {"T1": "T1_null_nt256.yaml", "T2": "T2_cw_nt2048.yaml", "T3": "T3_pulse_35kW_nt10240.yaml",
         "T4": "T4_pulse_70kW_nt10240.yaml"}
BLOCK_UM = 250.0


def task_params(task, L_um=None, nt=None, modes_file=None):
    """Parameters of a task of reproduce/tasks3d/ (or a yaml path), with optional length, nt and modes file."""
    path = os.path.join(TASKDIR, TASKS[task]) if task in TASKS else task
    p = driver.load_params(path, L_override=L_um)
    if nt is not None:
        p["nt"] = int(nt)
    if modes_file:
        p["modes_file"] = modes_file
    return p


def build_start(p, dev):
    """(md, psi0) exactly as the driver builds them (launch, noise)."""
    s_tmp, md, psi0, launch = driver.build(p, dev)
    del s_tmp
    torch.cuda.empty_cache()
    return md, psi0


def make(kind, p, md, dev, dz=None):
    """A solver of the given kind (module docstring) with its own disorder object. dz: step in um."""
    h = float(dz if dz is not None else (25.0 if kind == "solver" else p["dz"]))
    if kind == "solver":
        return solver_mod.make_composed("B1-FG", p, md, dev, dz=h)
    cls = {"reference": g3.Solver3D, "F1": kernels.FastSolver3D, "F2": passes.FastSolver3DTL}[kind]
    R0_um = float(g3.fibersD.PROFILES[p["fiber"]]["R0"])
    disorder = None
    if p["disorder_type"] is not None:
        disorder = g3.Disorder3D(p["disorder_type"], p["disorder_rms"], p["disorder_lperp_um"], p["disorder_lz_um"],
                                 R0_um, dev, seed=p["seed"])
    ue = int(round(BLOCK_UM / h)) if h != float(p["dz"]) else p["disorder_update_steps"]
    dispersion = p["dispersion"] if p["time_coupling"] else "uncoupled"
    return cls(nt=p["nt"], dt=p["dt_ps"], dz=h, x=md["x"], y=md["y"], nr=md["nr"], lam00=float(md["lam00"]),
               dk1=float(md["dk1"]), device=dev, dispersion=dispersion, kerr_scale=p["kerr_scale"],
               disorder=disorder, disorder_update_steps=ue, absorber_width_um=p["absorber_width_um"],
               absorber_strength=p["absorber_strength"], compile=p["compile"],
               sellmeier_range_check=p["sellmeier_range_check"], spectral_absorber_THz=p["spectral_absorber_THz"],
               spectral_absorber_strength=p["spectral_absorber_strength"])


class Run:
    """One solver, its carried field and its own generator state."""

    def __init__(self, name, s, psi0, dev):
        self.name, self.s, self.dev = name, s, dev
        self.rng = torch.cuda.get_rng_state(dev)
        self.i = 0
        self._rebuild(0)
        self.phi = s.carried(psi0)

    def _rebuild(self, i):
        torch.cuda.set_rng_state(self.rng, self.dev)
        self.s.rebuild(i)
        self.rng = torch.cuda.get_rng_state(self.dev)

    def advance(self, n):
        """n steps, with a new disorder map at each block start (as Solver3D.run)."""
        ue = self.s.update_every
        for i in range(self.i, self.i + n):
            if self.s.disorder is not None and i > 0 and i % ue == 0:
                self._rebuild(i)
            phi, self.phi = self.phi, None
            self.phi = self.s.step(phi)
        self.i += n

    def physical(self):
        return self.s.physical(self.phi)


def compare(a, b):
    """(I, rel L2) of two fields. I = 1 - |<a, b>| / (|a| |b|), computed as |a^ - e b^|^2 / 2 for accuracy near 0."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    ov = torch.vdot(a, b) / (na * nb)
    e = ov.conj() / ov.abs() if float(ov.abs()) > 0 else torch.ones_like(ov)   # a^ ~ e b^ needs e = conj(<a, b>) / |<a, b>|
    infid = 0.5 * float(torch.linalg.vector_norm(a / na - e * (b / nb)) ** 2)
    rel = float(torch.linalg.vector_norm(a - b) / na)
    return infid, rel


def nbits(a, b):
    """Number of float64 values whose bits differ (a and b in the same index order)."""
    ra = torch.view_as_real(a.contiguous()).contiguous().view(torch.int64)
    rb = torch.view_as_real(b.contiguous()).contiguous().view(torch.int64)
    return int((ra != rb).sum())


def gpu_name(dev):
    return torch.cuda.get_device_name(dev)


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3e}"
