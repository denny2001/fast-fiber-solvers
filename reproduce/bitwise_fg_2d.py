#!/usr/bin/env python
"""reproduce/bitwise_fg_2d.py -- bit comparison of nlse2d/solver_fg.py with the original code of the tests of B1-FG,
the fourth-order force-gradient (FG) step.

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/bitwise_fg_2d.py [--steps_um 10 5] [--B 50] [--orig <folder>]

This is a provenance check. The original code is bfast2d/composed2d.py of the project folder
2026-11-02-2+1d-simulation (md5 MD5_ORIG). That code produced the published 2+1D B1-FG numbers of docs/METHOD_2D.md.
The script looks for the folder at --orig, at ../../2026-11-02-2+1d-simulation and at
~/workspace/stat_fiber/2026-11-02-2+1d-simulation. If no folder holds a file with that md5, the script prints SKIP and
ends with exit status 0. The release does not ship the original code.

Tasks (reproduce/tasks2d/, with the absorbing layer w = 40 um, a_max = 5e-3 per um):
    NODIS  T3: shell launch at 300 kW, no disorder, L = 1000 um.
    DIS    T2: Gaussian launch at 150 kW, band-limited disorder, 4 blocks of 250 um, switch-off at 1000 um, L = 2000 um.
For each task and each step h, the script builds the launch as nlse2d/run.py does. It runs the original solver
(make_solver of composed2d, scheme B1-FG, edge_zero False, as the published tests did) and FGSolver2D from the same
generator state. It compares the physical field at every output (every 250 um) and at the end bit for bit.
The comparison uses int64 views, so -0 and +0 count as different. It also compares the z values of the disorder calls and the generator states
after the run. It prints one line per case and PASS if all values are equal.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness2d as H                                                        # noqa: E402
import solver_fg as F                                                        # noqa: E402  (nlse2d/solver_fg.py)

MD5_ORIG = "a1e3c75a59bcf4f3e15c8b77e431ece5"
OUT_EVERY = 250.0
TASKS = {
    "NODIS": ("params_T3_shell_3e5.yaml", {"L": 1000.0}),
    "DIS": ("params_T2_disorder_off_1.5e5.yaml", {"L": 2000.0, "disorder_off_um": 1000.0}),
}


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def find_orig(arg):
    """The folder 2026-11-02-2+1d-simulation with bfast2d/composed2d.py of md5 MD5_ORIG, or None."""
    cands = [arg] if arg else []
    cands += [os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-11-02-2+1d-simulation"),
              os.path.expanduser("~/workspace/stat_fiber/2026-11-02-2+1d-simulation")]
    for c in cands:
        p = os.path.join(c, "bfast2d", "composed2d.py")
        if c and os.path.exists(p) and md5(p) == MD5_ORIG:
            return c
    return None


def collect(solver, psi0, L):
    """Run the solver to L. Returns ({z: field clone}, final field, generator states)."""
    fields = {}
    psi = solver.run(psi0, field_every_um=OUT_EVERY, on_field=lambda z, f: fields.__setitem__(z, f.clone()),
                     progress=False)
    return fields, psi, torch.cuda.get_rng_state(), torch.get_rng_state()


def build_release(ctx, h, L):
    """FGSolver2D with the arguments that nlse2d/run.py (propagate_fg) passes."""
    r = H.run3m()
    p = ctx.p
    kw = dict(ctx.kw)
    return F.FGSolver2D(h, ctx.x_t, ctx.y_t, ctx.nr_t, r.K0, r.N0, ctx.n2, ctx.dz, L, ctx.dev, ctx.B,
                        eigenmodes=ctx.modes_out, disorder_type=p["disorder_type"], disorder_rms=p["disorder_rms"],
                        disorder_lperp_um=p["disorder_lperp_um"], disorder_lz_um=p["disorder_lz_um"],
                        disorder_update_steps=p["disorder_update_steps"], R0_um=ctx.R0_um, eps=0.0, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps_um", type=float, nargs="*", default=[10.0, 5.0])
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--B", type=int, default=None, help="trajectories (default: nrun of the task file, 50)")
    ap.add_argument("--orig", default=None, help="folder 2026-11-02-2+1d-simulation")
    args = ap.parse_args()
    orig = find_orig(args.orig)
    if orig is None:
        print(f"bitwise_fg_2d: SKIP: no folder 2026-11-02-2+1d-simulation with bfast2d/composed2d.py of md5 "
              f"{MD5_ORIG}. This provenance check needs the original project code (docs/VALIDATION.md has the result).")
        return 0
    for p in (os.path.join(orig, "fast2d"), os.path.join(orig, "bfast2d")):
        sys.path.append(p)
    import composed2d as C
    print(f"original code: {os.path.join(orig, 'bfast2d', 'composed2d.py')} (md5 {MD5_ORIG})", flush=True)
    dev = torch.device("cuda")
    work = tempfile.mkdtemp(prefix="bitwise_fg_2d_")
    ok_all = True
    rows = []
    for task in args.tasks:
        src, ch = TASKS[task]
        ch = dict(ch, **F.TESTED_ABSORBER)
        ctx = H.Ctx(H.write_variant(src, ch, work, task), dev, B=args.B)
        L = ctx.L
        for h in args.steps_um:
            s_o = C.make_solver(ctx, "B1-FG", h, L=L, edge_zero=False)          # restores the generator state
            fo, po, rc_o, rp_o = collect(s_o, ctx.psi0, L)
            torch.cuda.set_rng_state(ctx.rng_cuda, ctx.dev)
            torch.set_rng_state(ctx.rng_cpu)
            s_n = build_release(ctx, h, L)
            fn, pn, rc_n, rp_n = collect(s_n, ctx.psi0, L)
            zs = sorted(fo)
            n_out = sum(H.ndiff(fo[z], fn[z]) if z in fn else 10 ** 9 for z in zs)
            n_fin = H.ndiff(po, pn)
            same_z = zs == sorted(fn)
            same_dn = s_o.dn_calls == s_n.dn_calls
            same_rng = bool(torch.equal(rc_o, rc_n) and torch.equal(rp_o, rp_n))
            ok = n_out == 0 and n_fin == 0 and same_z and same_dn and same_rng and s_o.fast_steps == s_n.fast_steps
            ok_all &= ok
            values = 2 * (len(zs) + 1) * po.numel()
            row = dict(task=task, step_um=h, L_um=L, B=ctx.B, steps=s_n.fast_steps, outputs=len(zs),
                       values=values, differing_outputs=n_out, differing_final=n_fin, disorder_calls=s_n.dn_calls,
                       same_disorder_calls=same_dn, same_generator_states=same_rng, i_off=s_n.i_off, ok=ok)
            rows.append(row)
            print(f"{task} h = {h:g} um: {s_n.fast_steps} steps, B = {ctx.B}, {len(zs)} outputs + final field, "
                  f"{values} values; differing: outputs {n_out}, final {n_fin}; disorder calls at "
                  f"{s_n.dn_calls} um (equal {same_dn}), switch-off step {s_n.i_off}; generator states equal "
                  f"{same_rng}; {'PASS' if ok else 'FAIL'}", flush=True)
            if n_fin:
                print(f"    max rel difference of the final field {H.maxrel(po, pn):.3e}", flush=True)
            del s_o, s_n, fo, fn, po, pn
            torch.cuda.empty_cache()
        del ctx
    print(json.dumps({"env": H.env_meta(), "md5_solver_fg": md5(F.__file__), "rows": rows}, default=str))
    print("bitwise_fg_2d:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
