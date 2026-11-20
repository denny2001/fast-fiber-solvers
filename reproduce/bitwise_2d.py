#!/usr/bin/env python
"""reproduce/bitwise_2d.py -- bit comparison of nlse2d/solver.py with the reference solver D (nlse2d/lib/model2d.py).

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/bitwise_2d.py [--tasks T1 T2 T3 T4] [--steps 2000] [--B 50]

For each task of reproduce/tasks2d/, the script builds the launch as nlse2d/run.py does. It runs the reference function
split_step_pert_to_mode_torch (variant fused_compile) and the solver function split_step from the same generator state.
It compares the saved evolution, the final field, the power and the generator states bit for bit (int64 views of the
float64 numbers, so -0 and +0 count as different). It prints one line per task and PASS if all values are equal.
--steps 0 runs the full task length (20 000 to 40 000 steps).
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness2d as H                                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["T1", "T2", "T3", "T4"])
    ap.add_argument("--steps", type=int, default=2000, help="steps per task (0: the full task length)")
    ap.add_argument("--B", type=int, default=None, help="trajectories (default: nrun of the task file)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    H.raise_compile_limits()
    ref_fn = H.gp.split_step_pert_to_mode_torch
    new_fn = H.gf.split_step
    ok_all = True
    rows = []
    for task in args.tasks:
        src, _ = H.TASKS[task]
        ctx = H.Ctx(os.path.join(H.TASKDIR, src), dev, B=args.B)
        n = ctx.N_steps if args.steps == 0 else min(args.steps, ctx.N_steps)
        r_ref = ctx.call(ref_fn, n, progress=False)
        r_new = ctx.call(new_fn, n, progress=False)
        cmp = H.compare(r_ref, r_new)
        ok_all &= cmp["bitwise"]
        rows.append(dict(task=task, steps=n, B=ctx.B, **cmp))
        print(f"{task}: {n} steps, B = {ctx.B}, {cmp['values']} values; differing: evolution {cmp['n_evolution']}, "
              f"field {cmp['n_psi']}, power {cmp['n_power']}; generator states equal {cmp['rng_cuda_equal']} "
              f"{cmp['rng_cpu_equal']}; {'PASS' if cmp['bitwise'] else 'FAIL'}", flush=True)
        del ctx, r_ref, r_new
        torch.cuda.empty_cache()
    print(json.dumps({"env": H.env_meta(), "rows": rows}, default=str))
    print("bitwise_2d:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
