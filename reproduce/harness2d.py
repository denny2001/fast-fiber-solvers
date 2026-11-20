"""reproduce/harness2d.py -- shared code of bitwise_2d.py and time_step_2d.py (the 2+1D checks).

The class Ctx builds a task exactly as nlse2d/run.py builds a round before it calls the solver: the same
seeds, the same launch, the same keyword arguments (absorber, switch-off, ramp, disorder log). Ctx.call runs the
reference function or the fast function from the same generator state. The bit comparison uses int64 views of the
complex128 data, so -0 and +0 count as different. Nothing in this module changes a file under nlse2d/.
"""
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "nlse2d")
REF = os.path.join(PROJ, "lib")
TASKDIR = os.path.join(HERE, "tasks2d")
for p in (REF, PROJ):
    if p not in sys.path:
        sys.path.insert(0, p)
import solver as gf                         # noqa: E402  (nlse2d/solver.py)
import model2d as gp                         # noqa: E402  (nlse2d/lib/model2d.py, the reference solver D)
import fibers                                # noqa: E402

_RUN3M = None


def run3m():
    """The driver module nlse2d/run.py (imported on first use)."""
    global _RUN3M
    if _RUN3M is None:
        import run as r
        _RUN3M = r
    return _RUN3M


# Mode files: nlse2d/fibers/<fiber>/ (docs/REPRODUCE.md says how to make them).
MODE_FALLBACK = {}

# Benchmark tasks T1 to T4 (reproduce/tasks2d/, lengths and changed keys already set).
TASKS = {
    "T1": ("params_T1_shell_1.5e5.yaml", {}),
    "T2": ("params_T2_disorder_off_1.5e5.yaml", {}),
    "T3": ("params_T3_shell_3e5.yaml", {}),
    "T4": ("params_T4_3e5.yaml", {}),
}


def modes_dir(fiber):
    d = os.path.join(PROJ, "fibers", fiber)
    if os.path.exists(os.path.join(d, "eigenmodes1064_200_res512.npy")):
        return d
    return MODE_FALLBACK.get(fiber, d)


_MODES = {}


def load_modes(fiber, dev):
    """(modes [200, 512, 512] complex128 on dev, betas) as run_3m.load_modes reads them."""
    if fiber not in _MODES:
        d = modes_dir(fiber)
        m = np.load(os.path.join(d, "eigenmodes1064_200_res512.npy"), mmap_mode="r")
        _MODES.clear()
        _MODES[fiber] = (torch.tensor(np.ascontiguousarray(m), dtype=torch.cdouble, device=dev),
                         np.load(os.path.join(d, "eigenvalues1064_200_res512.npy")))
    return _MODES[fiber]


def write_variant(src, changes, workdir, tag):
    """A copy of reproduce/tasks2d/<src> with the keys of `changes` replaced, written to workdir/<tag>_<src>."""
    with open(os.path.join(TASKDIR, src)) as fh:
        raw = yaml.safe_load(fh)
    raw.update(changes)
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, f"{tag}_{os.path.splitext(src)[0]}.yaml")
    with open(path, "w") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False)
    return path


class Ctx:
    """Everything nlse2d/run.py builds before the solver call, in the same order (seeds, launch, keyword arguments)."""

    def __init__(self, yaml_path, dev, B=None, seed=None):
        r = run3m()
        p = r.load_params(yaml_path)
        if B is not None:
            p["nrun"] = int(B)
        self.p = p
        self.B = int(p["nrun"])
        self.dev = dev
        self.seed = int(p["seed"]) if seed is None else int(seed)
        self.L = float(p["L"])
        self.dz = float(p["dz"])
        self.N_steps = int(self.L / self.dz)
        self.dtype = r.DTYPES[p["dtype"]]
        self.variant = p["solver"]
        self.output_every = int(round(float(p["output_every_um"]) / self.dz))
        self.index_every = int(round(float(p["L_pert"]) / self.dz))
        x_np, y_np, self.dx, self.dy = fibers.grid(int(p["xy_res"]), float(p["Lxy"]))
        X, Y = np.meshgrid(x_np, y_np, indexing="ij")
        self.x_t = torch.tensor(x_np, dtype=torch.double, device=dev)
        self.y_t = torch.tensor(y_np, dtype=torch.double, device=dev)
        self.nr_t = torch.tensor(fibers.index_profile(x_np, y_np, r.N0, p["fiber"]), dtype=torch.double, device=dev)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        modes_t, betas = load_modes(p["fiber"], dev)
        bundle = r.load_bundle(p["fiber"], required=(p["launch"] != "gaussian" and str(p["launch_M"]) == "15"))
        if p["launch"] == "gaussian":
            self.psi0, _ = r.build_launch(modes_t, X, Y, float(p["input_power"]), float(p["sigma"]),
                                          float(p["off_axis"]), self.dx, self.dy, self.B, dev)
        else:
            self.psi0, _ = r.build_launch_modal(p["launch"], modes_t, betas, p, self.dx, self.dy, self.B, dev,
                                                self.seed, bundle=bundle)
        n_save = int(p["n_modes_save"])
        self.modes_out = modes_t[:n_save].contiguous() if n_save < modes_t.shape[0] else modes_t
        self.R0_um, _ = r.fiber_geometry(p["fiber"])
        self.n2 = r.N2 * float(p["kerr_scale"])
        kw = {}
        if p["absorber_width_um"] > 0.0:
            kw.update(absorber_width_um=p["absorber_width_um"], absorber_strength=p["absorber_strength"])
        if p["disorder_off_um"] is not None and p["disorder_type"] is not None:
            kw.update(disorder_off_um=p["disorder_off_um"])
        if p["disorder_ramp_um"] is not None and p["disorder_type"] is not None:
            kw.update(disorder_ramp_um=list(p["disorder_ramp_um"]))
        self.kw = kw
        self.rc_um = fibers.PROFILES[p["fiber"]].get("Rc")
        self.use_log = self.rc_um is not None and p["disorder_type"] in ("linear", "bandlimited")
        self.rng_cuda = torch.cuda.get_rng_state(dev)
        self.rng_cpu = torch.get_rng_state()

    def call(self, fn, n_steps=None, output_every=None, progress=True):
        """fn(...) exactly as nlse2d/run.py calls the solver, from the generator state after the launch.

        Returns dict(evolution, psi, power, log, rng_cuda, rng_cpu, wall)."""
        torch.cuda.set_rng_state(self.rng_cuda, self.dev)
        torch.set_rng_state(self.rng_cpu)
        p = self.p
        n = self.N_steps if n_steps is None else int(n_steps)
        kw = dict(self.kw)
        log = None
        if self.use_log:
            log = {}
            kw.update(disorder_log=log, disorder_log_Rc_um=float(self.rc_um),
                      disorder_log_annulus_um=run3m().DISORDER_LOG_ANNULUS_UM)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ev, psi, pw = fn(
            self.psi0, self.x_t, self.y_t, self.dz, self.nr_t, run3m().K0, run3m().N0, self.n2, n * self.dz,
            self.output_every if output_every is None else int(output_every), eps=0.0,
            index_point_every_steps=self.index_every, skip_first=0, device=self.dev, eigenmodes=self.modes_out,
            disorder_type=p["disorder_type"], max_delta_n=float(p["max_delta_n"]), dtype=self.dtype,
            variant=self.variant, return_power=True, disorder_rms=p["disorder_rms"],
            disorder_lperp_um=p["disorder_lperp_um"], disorder_lz_um=p["disorder_lz_um"],
            disorder_update_steps=p["disorder_update_steps"], R0_um=self.R0_um, progress=progress, **kw)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        return dict(evolution=ev, psi=psi, power=pw, log=log, rng_cuda=torch.cuda.get_rng_state(self.dev),
                    rng_cpu=torch.get_rng_state(), wall=wall, n_steps=n)


def bits(t):
    """int64 view of a complex128 or float64 tensor (contiguous copy)."""
    if t.is_complex():
        t = torch.view_as_real(t)
    return t.contiguous().view(torch.int64)


def ndiff(a, b):
    """Number of float64 values whose bits differ; -1 if the shapes differ."""
    if not torch.is_tensor(a):
        a = torch.as_tensor(np.asarray(a))
        b = torch.as_tensor(np.asarray(b))
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return -1
    if a.device != b.device:
        b = b.to(a.device)
    return int((bits(a) != bits(b)).sum())


def maxrel(a, b):
    a = a.to(torch.complex128) if a.is_complex() else a.double()
    b = b.to(a.device).to(a.dtype)
    s = float(a.abs().max())
    return float((a - b).abs().max()) / s if s > 0 else float((a - b).abs().max())


def compare(r1, r2):
    """Bit comparison of two Ctx.call results. Returns a dict of differing-value counts and a verdict."""
    out = {"n_evolution": ndiff(r1["evolution"], r2["evolution"]), "n_psi": ndiff(r1["psi"], r2["psi"]),
           "n_power": ndiff(r1["power"], r2["power"]),
           "rng_cuda_equal": bool(torch.equal(r1["rng_cuda"], r2["rng_cuda"])),
           "rng_cpu_equal": bool(torch.equal(r1["rng_cpu"], r2["rng_cpu"]))}
    nlog = 0
    if r1["log"] is not None or r2["log"] is not None:
        for k in ("sigma_core", "annulus_max", "knot_z_um"):
            a, b = np.asarray(r1["log"][k]), np.asarray(r2["log"][k])
            nlog += int(np.sum(a.view(np.int64) != b.view(np.int64))) if a.shape == b.shape else 10 ** 9
        out["log_definition_equal"] = r1["log"]["definition"] == r2["log"]["definition"]
    else:
        out["log_definition_equal"] = True
    out["n_log"] = nlog
    out["values"] = int(r1["evolution"].numel() * 2 + r1["psi"].numel() * 2 + r1["power"].numel())
    out["bitwise"] = (out["n_evolution"] == 0 and out["n_psi"] == 0 and out["n_power"] == 0 and nlog == 0
                      and out["rng_cuda_equal"] and out["rng_cpu_equal"] and out["log_definition_equal"])
    out["maxrel_evolution"] = maxrel(r1["evolution"], r2["evolution"]) if out["n_evolution"] > 0 else 0.0
    return out


def first_diff_step(ctx, fn_a, fn_b, n_steps, every=10):
    """Rerun both with outputs every `every` steps; return the first step index i whose output differs (or -1)."""
    ra = ctx.call(fn_a, n_steps, output_every=every, progress=False)
    rb = ctx.call(fn_b, n_steps, output_every=every, progress=False)
    idx = [0] + [i + 1 for i in gp.output_step_indices(n_steps * ctx.dz, ctx.dz, every)]   # field after step i
    ea, eb = bits(ra["evolution"]), bits(rb["evolution"])
    d = (ea != eb).reshape(ea.shape[0], ea.shape[1], -1).any(dim=2).any(dim=0)
    pa, pb = bits(ra["power"]), bits(rb["power"])
    d |= (pa != pb).any(dim=0)
    hit = torch.nonzero(d).flatten()
    if hit.numel() == 0:
        return -1, every
    return int(idx[int(hit[0])]), every


def time_call(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def cuda_ms(fn, n=50, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def raise_compile_limits():
    """Raise the dynamo recompile limits, so that a test with many shapes never falls back to eager code."""
    import torch._dynamo
    for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit",
                 "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 4096)


def env_meta():
    import triton
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "cufft_plan_cache_max": torch.backends.cuda.cufft_plan_cache[0].max_size,
            "host": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "block": gf.BLOCK, "num_warps": gf.NUM_WARPS,
            "forms": gf.FORMS}
