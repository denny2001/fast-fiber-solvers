#!/usr/bin/env python
"""reproduce/roundoff_3d.py -- F1 and F2 against the reference solver, in lock-step at the step of the task (5 um).

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/roundoff_3d.py [--task T2] [--steps 4000] [--save_every 50] [--kinds F1 F2] [--modes_file <npz>]

At each save point the script prints, for each candidate, the number of float64 values of the physical field whose
bits differ from the reference, and the relative L2 difference ||X - R|| / ||R||. F1 must give 0 differing values.
F2 uses other fast Fourier transform (FFT) plans, so its difference is round-off and grows about as z^2.
The default (T2, 4000 steps of 5 um = 2 cm) is the length of the test of docs/VALIDATION.md.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common3d as c3                                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T2")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--kinds", nargs="*", default=["F1", "F2"])
    ap.add_argument("--nt", type=int, default=None)
    ap.add_argument("--modes_file", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    p = c3.task_params(args.task, nt=args.nt, modes_file=args.modes_file)
    md, psi0 = c3.build_start(p, dev)
    runs = [c3.Run(k, c3.make(k, p, md, dev), psi0, dev) for k in ["reference"] + list(args.kinds)]
    del psi0
    h = float(p["dz"])
    print(f"GPU {c3.gpu_name(dev)}, task {args.task}, nt {p['nt']}, dz {h:g} um", flush=True)
    worst = {k: 0 for k in args.kinds}
    done = 0
    while done < args.steps:
        n = min(args.save_every, args.steps - done)
        for r in runs:
            r.advance(n)
        done += n
        ref = runs[0].physical()
        parts = []
        for r in runs[1:]:
            x = r.physical()
            nb = c3.nbits(ref, x)
            _, rel = c3.compare(ref, x)
            worst[r.name] = max(worst[r.name], nb)
            parts.append(f"{r.name}: {nb} differing values, rel L2 {rel:.3e}")
            del x
        print(f"z = {done * h:9.1f} um  " + "  ".join(parts), flush=True)
        del ref
    if "F1" in worst:
        print("roundoff_3d: F1 bitwise", "PASS" if worst["F1"] == 0 else "FAIL")


if __name__ == "__main__":
    main()
