#!/usr/bin/env python
"""reproduce/time_step_fg_2d.py -- time per step of nlse2d/solver_fg.py and of nlse2d/solver.py (Strang).

B1-FG is the fourth-order force-gradient (FG) step of nlse2d/solver_fg.py.

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/time_step_fg_2d.py [--steps_um 10] [--B 50] [--power 7.5e4]

Method (the method of the published timing): task file T3 with input_power --power, the absorbing layer of B1-FG and
no disorder, 512 x 512 grid. For B1-FG, ms per step = (t520 - t20) / 500, with the wall time tN of N steps
without outputs. One call of 20 steps before the timed calls removes the compile time. The 20-step time is the smaller of two calls. The Strang solver
at dz = 5 um gets the same method. The cost per meter of B1-FG against the Strang solver at 5 um is
(ms_FG / h) / (ms_Strang / 5).
"""
import argparse
import os
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness2d as H                                                        # noqa: E402
import solver_fg as F                                                        # noqa: E402
from accuracy_2d import build                                                # noqa: E402


def wall(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps_um", type=float, nargs="*", default=[10.0])
    ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--power", type=float, default=7.5e4)
    args = ap.parse_args()
    dev = torch.device("cuda")
    H.raise_compile_limits()
    work = tempfile.mkdtemp(prefix="time_step_fg_2d_")
    ch = dict(F.TESTED_ABSORBER, input_power=args.power, L=1.0e6)
    ctx = H.Ctx(H.write_variant("params_T3_shell_3e5.yaml", ch, work, "timing"), dev, B=args.B)
    print(f"GPU {torch.cuda.get_device_name(dev)}, B = {ctx.B}, grid {ctx.x_t.numel()} x {ctx.y_t.numel()}, "
          f"job {os.environ.get('SLURM_JOB_ID', '')}", flush=True)
    fn = H.gf.split_step
    ctx.call(fn, 20, output_every=10 ** 9, progress=False)
    w20 = min(ctx.call(fn, 20, output_every=10 ** 9, progress=False)["wall"] for _ in range(2))
    w520 = ctx.call(fn, 520, output_every=10 ** 9, progress=False)["wall"]
    ms_strang = 1e3 * (w520 - w20) / 500
    print("| Method | Step (um) | ms per step | Cost per meter against Strang at 5 um |")
    print("|---|---|---|---|")
    print(f"| Strang (solver.py) | {ctx.dz:g} | {ms_strang:.4f} | 1.00 |", flush=True)
    for h in args.steps_um:
        s = build(ctx, h, 1.0e6)
        wall(lambda: s.run(ctx.psi0, n_steps=20, progress=False))
        w20 = min(wall(lambda: s.run(ctx.psi0, n_steps=20, progress=False)) for _ in range(2))
        w520 = wall(lambda: s.run(ctx.psi0, n_steps=520, progress=False))
        ms = 1e3 * (w520 - w20) / 500
        print(f"| B1-FG (solver_fg.py) | {h:g} | {ms:.4f} | {(ms / h) / (ms_strang / ctx.dz):.2f} |", flush=True)
        del s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
