#!/usr/bin/env python
"""reproduce/accuracy_2d.py -- accuracy self-check of the 2+1D step method B1-FG (nlse2d/solver_fg.py),
the fourth-order force-gradient (FG) step.

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/accuracy_2d.py [--task T3] [--power 1e4] [--steps 10 5] [--ref_step 1.25] [--L 1e5]
                                    [--every 2e4] [--B 50]

Method. The script builds the task as nlse2d/run.py does, with the absorbing layer of B1-FG (w = 40 um, a_max = 5e-3
per um). The task file is reproduce/tasks2d/params_<task>*.yaml, and --power replaces its input_power. The script runs
B1-FG at the reference step --ref_step and keeps the field at every multiple of --every. Then it runs B1-FG at each
candidate step from the same launch. At each output z it prints the infidelity
I_b = 1 - |<a_b, b_b>| / (|a_b| |b_b|) of each trajectory b against the reference. It prints the largest and the median
value. At the last z it prints, for each of the 15
guided mode groups, the relative change of the mean group power against the reference. It also prints the number of
standard errors of the mean (SEM) of the paired difference. The pass rule of docs/METHOD_2D.md for single fields is
max_b I_b <= 1e-3.

Published values. With the default arguments, the task is the 10 kW task of the low-power test (task file T3 with
input_power 1e4, seed 260601, 50 trajectories). Then the script also compares I_b and the group powers at z = 0.1 m
with the stored values of that test (reproduce/data/accuracy_2d_published.npz). These are B1-FG at 10 and 5 um
against 1.25 um on one H100. The script prints the number of values whose bits differ. The group powers use index_add_ on the GPU, which
does not fix the order of the sum. Thus they agree with the stored values to round-off, not bit for bit.

Cost on one H100 with the defaults: about 3 minutes (80 000 reference steps and 30 000 candidate steps at B = 50).
"""
import argparse
import math
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness2d as H                                                        # noqa: E402
import solver_fg as F                                                        # noqa: E402  (nlse2d/solver_fg.py)

PUBLISHED = os.path.join(HERE, "data", "accuracy_2d_published.npz")
TASK_FILES = {"T1": "params_T1_shell_1.5e5.yaml", "T2": "params_T2_disorder_off_1.5e5.yaml",
              "T3": "params_T3_shell_3e5.yaml"}
PASS_I = 1e-3


def infidelity_small(a, b, chunk=1 << 24):
    """(I, rel L2) of b against a, accurate for I near or below 1e-16.

    With d = b - a, the Lagrange identity gives |a|^2 |b|^2 - |<a, b>|^2 = |a|^2 |d|^2 - |<a, d>|^2. The sums
    |a|^2, |d|^2 and <a, d> are formed from d directly (float64, chunks), so no difference of two numbers near 1 is
    taken. I = (|a|^2 |d|^2 - |<a, d>|^2) / (|a| |b| (|a| |b| + |<a, b>|))."""
    fa = a.contiguous().reshape(-1)
    fb = b.contiguous().reshape(-1)
    na2 = nd2 = 0.0
    ad = 0j
    for s in range(0, fa.numel(), chunk):
        x = fa[s:s + chunk]
        d = fb[s:s + chunk] - x
        rx, rd = torch.view_as_real(x), torch.view_as_real(d)
        na2 += float((rx * rx).sum())
        nd2 += float((rd * rd).sum())
        ad += complex(float((rx[:, 0] * rd[:, 0] + rx[:, 1] * rd[:, 1]).sum()),
                      float((rx[:, 0] * rd[:, 1] - rx[:, 1] * rd[:, 0]).sum()))
    ab = na2 + ad
    nb2 = na2 + 2 * ad.real + nd2
    num = na2 * nd2 - abs(ad) ** 2
    den = math.sqrt(na2 * nb2) * (math.sqrt(na2 * nb2) + abs(ab))
    return num / den, math.sqrt(nd2 / na2)


def per_traj_infidelity(ref, psi):
    """(I [B], rel L2 [B]) of psi against ref, one trajectory at a time."""
    out = [infidelity_small(ref[b], psi[b]) for b in range(ref.shape[0])]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def mode_groups(n_modes=200):
    """Group index of each raw mode: 0..14 for the 15 guided groups (by eigenvalue), 15 for the other modes."""
    b = np.load(os.path.join(H.PROJ, "fibers", "fiber_wu-grin-squeezed_M15.npz"), allow_pickle=True)
    betas = np.asarray(b["betas200"], float)
    gidx = np.asarray(b["guided_idx"], int)
    order = gidx[np.argsort(betas[gidx])]
    grp = np.full(n_modes, -1, int)
    g = 0
    grp[order[0]] = 0
    for a, c in zip(order[:-1], order[1:]):
        if betas[c] - betas[a] > 2e-3:
            g += 1
        grp[c] = g
    n_g = g + 1
    grp[grp < 0] = n_g
    return grp, n_g


def build(ctx, h, L):
    """FGSolver2D with the arguments that nlse2d/run.py (propagate_fg) passes, from the generator state after the
    launch."""
    torch.cuda.set_rng_state(ctx.rng_cuda, ctx.dev)
    torch.set_rng_state(ctx.rng_cpu)
    r = H.run3m()
    p = ctx.p
    return F.FGSolver2D(h, ctx.x_t, ctx.y_t, ctx.nr_t, r.K0, r.N0, ctx.n2, ctx.dz, L, ctx.dev, ctx.B,
                        eigenmodes=ctx.modes_out, disorder_type=p["disorder_type"], disorder_rms=p["disorder_rms"],
                        disorder_lperp_um=p["disorder_lperp_um"], disorder_lz_um=p["disorder_lz_um"],
                        disorder_update_steps=p["disorder_update_steps"], R0_um=ctx.R0_um, eps=0.0, **ctx.kw)


def bits_differ(a, b):
    a, b = np.ascontiguousarray(a, np.float64), np.ascontiguousarray(b, np.float64)
    return int(np.sum(a.view(np.int64) != b.view(np.int64))) if a.shape == b.shape else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T3", choices=sorted(TASK_FILES))
    ap.add_argument("--power", type=float, default=1.0e4, help="input_power in W (default: the 10 kW test)")
    ap.add_argument("--steps", type=float, nargs="*", default=[10.0, 5.0], help="candidate B1-FG steps (um)")
    ap.add_argument("--ref_step", type=float, default=1.25, help="reference B1-FG step (um)")
    ap.add_argument("--L", type=float, default=1.0e5, help="length (um)")
    ap.add_argument("--every", type=float, default=2.0e4, help="output spacing (um)")
    ap.add_argument("--B", type=int, default=None, help="trajectories (default: nrun of the task file, 50)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ch = dict(F.TESTED_ABSORBER, L=args.L, input_power=args.power)
    work = tempfile.mkdtemp(prefix="accuracy_2d_")
    ctx = H.Ctx(H.write_variant(TASK_FILES[args.task], ch, work, args.task), dev, B=args.B)
    grp, n_g = mode_groups(ctx.modes_out.shape[0])
    grp_t = torch.as_tensor(grp, device=dev)
    env = H.env_meta()
    print(f"task {args.task} at {args.power:g} W, B = {ctx.B}, seed {ctx.seed}, L = {args.L:g} um, outputs every "
          f"{args.every:g} um, GPU {env['gpu']}, job {env['slurm_job_id']}", flush=True)

    def group_power(psi):
        """Power of each mode group [B, n_g + 1] (float64), as the low-power test computed it."""
        pw = s_cur[0].project(psi)
        pw = pw.real.square() + pw.imag.square()
        return torch.zeros(pw.shape[0], n_g + 1, dtype=torch.float64, device=dev).index_add_(1, grp_t, pw)

    # reference run
    s_cur = [build(ctx, args.ref_step, args.L)]
    ref, ref_gp = {}, {}

    def keep(z, psi):
        if z > 0:
            ref[z] = psi.clone()
            ref_gp[z] = group_power(psi).cpu().numpy()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    s_cur[0].run(ctx.psi0, field_every_um=args.every, on_field=keep, desc=f"reference B1-FG {args.ref_step:g} um")
    t1.record()
    t1.synchronize()
    print(f"reference B1-FG {args.ref_step:g} um: {s_cur[0].fast_steps} steps, {t0.elapsed_time(t1) / 1e3:.1f} s",
          flush=True)

    published = None
    if (args.task == "T3" and args.power == 1.0e4 and ctx.B == 50 and args.ref_step == 1.25 and args.L >= 1.0e5
            and 1.0e5 in ref and os.path.exists(PUBLISHED)):
        published = np.load(PUBLISHED, allow_pickle=False)
        n = bits_differ(ref_gp[1.0e5], published["ref_gp_0p1m"])
        mr = float(np.max(np.abs(ref_gp[1.0e5] - published["ref_gp_0p1m"]) / np.abs(published["ref_gp_0p1m"])))
        print(f"published check, reference group powers at 0.1 m: {n} of {ref_gp[1.0e5].size} values differ, max "
              f"relative difference {mr:.1e} (stored run: job {published['ref_job']}, {published['ref_gpu']})", flush=True)

    ok_all = True
    for h in args.steps:
        s_cur[0] = build(ctx, h, args.L)
        rows = {}

        def compare(z, psi):
            if z == 0:
                return
            I, rl = per_traj_infidelity(ref[z], psi)
            rows[z] = (I, rl, group_power(psi).cpu().numpy())
        s_cur[0].run(ctx.psi0, field_every_um=args.every, on_field=compare, desc=f"B1-FG {h:g} um")
        print(f"\nB1-FG {h:g} um against B1-FG {args.ref_step:g} um ({s_cur[0].fast_steps} steps):", flush=True)
        print("| z (m) | max I | median I | max rel L2 |")
        print("|---|---|---|---|")
        for z in sorted(rows):
            I, rl, _ = rows[z]
            print(f"| {z / 1e6:.3f} | {I.max():.3e} | {np.median(I):.3e} | {rl.max():.3e} |")
        zl = max(rows)
        I, rl, gp = rows[zl]
        ok = bool(I.max() <= PASS_I)
        ok_all &= ok
        print(f"single fields at z = {zl / 1e6:.3f} m: max I = {I.max():.3e}, rule max I <= {PASS_I:g}: "
              f"{'PASS' if ok else 'FAIL'}")
        a, b = ref_gp[zl][:, :n_g], gp[:, :n_g]
        rel = (b.mean(0) - a.mean(0)) / a.mean(0)
        sem = (b - a).std(0, ddof=1) / math.sqrt(a.shape[0])
        nsem = np.where(sem > 0, np.abs(b.mean(0) - a.mean(0)) / np.where(sem > 0, sem, 1.0), 0.0)
        print(f"change of the mean group power at z = {zl / 1e6:.3f} m (group 0 = fundamental, {n_g - 1} = highest "
              f"guided):")
        print("| group | relative change | paired SEMs |")
        print("|---|---|---|")
        for g in range(n_g):
            print(f"| {g} | {rel[g]:+.3e} | {nsem[g]:.2f} |")
        key = {10.0: "fg10", 5.0: "fg5"}.get(h)
        if published is not None and key is not None and 1.0e5 in rows:
            Iq, rlq, gpq = rows[1.0e5]
            Ip = published[f"{key}_I_0p1m"]
            nI = bits_differ(Iq, Ip)
            ng = bits_differ(gpq, published[f"{key}_gp_0p1m"])
            mg = float(np.max(np.abs(gpq - published[f"{key}_gp_0p1m"]) / np.abs(published[f"{key}_gp_0p1m"])))
            mrel = float(np.max(np.abs(Iq - Ip) / Ip))
            print(f"published check, B1-FG {h:g} um at 0.1 m (job {published[f'{key}_job']}, "
                  f"{published[f'{key}_gpu']}): published max I = {Ip.max():.6e}, this run {Iq.max():.6e}; "
                  f"I differs in {nI} of {Ip.size} values (max relative difference {mrel:.1e}); group powers differ "
                  f"in {ng} of {gpq.size} values (max relative difference {mg:.1e})", flush=True)
        del s_cur[0].phi
        torch.cuda.empty_cache()
    print("accuracy_2d:", "PASS" if ok_all else "FAIL", "(rule max I <= 1e-3 at the last output)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
