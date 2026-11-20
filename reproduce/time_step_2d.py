#!/usr/bin/env python
"""reproduce/time_step_2d.py -- time per step of the reference solver D and of nlse2d/solver.py.

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/time_step_2d.py [--tasks T1 T2 T3] [--B 50]

Method: the wall time of a call with 3000 steps minus that of a call with 1000 steps, divided by 2000. A call has
outputs only at the first and the last step. A call of 50 steps before the timed calls removes the compile time.
The numbers of docs/VALIDATION.md come from this method on one H200 at B = 50.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness2d as H                                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["T1", "T2", "T3"])
    ap.add_argument("--B", type=int, default=50)
    args = ap.parse_args()
    dev = torch.device("cuda")
    H.raise_compile_limits()
    fns = {"reference": H.gp.split_step_pert_to_mode_torch, "solver": H.gf.split_step}
    n1, n2 = 1000, 3000
    print(f"GPU {torch.cuda.get_device_name(dev)}, B = {args.B}", flush=True)
    print("| Task | Reference (ms per step) | Solver (ms per step) | Speedup |")
    print("|---|---|---|---|")
    for task in args.tasks:
        src, _ = H.TASKS[task]
        ctx = H.Ctx(os.path.join(H.TASKDIR, src), dev, B=args.B)
        ms = {}
        for name, fn in fns.items():
            ctx.call(fn, 50, output_every=10 ** 9, progress=False)
            t = [ctx.call(fn, n, output_every=10 ** 9, progress=False)["wall"] for n in (n1, n2)]
            ms[name] = (t[1] - t[0]) / (n2 - n1) * 1e3
        print(f"| {task} | {ms['reference']:.4f} | {ms['solver']:.4f} | {ms['reference'] / ms['solver']:.2f} |",
              flush=True)
        del ctx
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
