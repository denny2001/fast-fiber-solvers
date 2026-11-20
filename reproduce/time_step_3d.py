#!/usr/bin/env python
"""reproduce/time_step_3d.py -- time per step and GPU hours per meter of the 3+1D solvers.

Use (one CUDA GPU with at least 80 GB for nt 10240, from the folder final_result/):
    python reproduce/time_step_3d.py [--task T3] [--nt 10240] [--kinds reference F1 F2 solver] [--modes_file <npz>]

Method: 20 warm-up steps, then 50 timed steps with torch.cuda.synchronize before and after, disorder rebuilds
included, no saves. The reference, F1 and F2 use the step of the task file (5 um). The solver uses B1-FG at 25 um.
Hours per meter = (ms per step) x (steps per meter) / 3.6e6.
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common3d as c3                                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T3")
    ap.add_argument("--nt", type=int, default=None)
    ap.add_argument("--kinds", nargs="*", default=["reference", "F1", "F2", "solver"])
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--timed", type=int, default=50)
    ap.add_argument("--modes_file", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    p = c3.task_params(args.task, nt=args.nt, modes_file=args.modes_file)
    md, psi0 = c3.build_start(p, dev)
    print(f"GPU {c3.gpu_name(dev)}, task {args.task}, nt {p['nt']}", flush=True)
    print("| Solver | dz (um) | ms per step | GPU hours per m | Peak memory (GB) |")
    print("|---|---|---|---|---|")
    for kind in args.kinds:
        torch.cuda.reset_peak_memory_stats(dev)
        s = c3.make(kind, p, md, dev)
        r = c3.Run(kind, s, psi0, dev)
        r.advance(args.warm)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        r.advance(args.timed)
        torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) / args.timed * 1e3
        h = float(s.dz)
        peak = torch.cuda.max_memory_allocated(dev) / 1e9
        print(f"| {kind} | {h:g} | {ms:.2f} | {ms * (1e6 / h) / 3.6e6:.2f} | {peak:.1f} |", flush=True)
        del s, r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
