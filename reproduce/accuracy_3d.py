#!/usr/bin/env python
"""reproduce/accuracy_3d.py -- infidelity of THE solver (B1-FG, 25 um) against a converged reference (B1-FG, 5 um).

Use (one CUDA GPU, from the folder final_result/):
    python reproduce/accuracy_3d.py [--task T3] [--L 1.0e4] [--save_um 2.5e3] [--modes_file <npz>] [--with_strang]

The script runs the candidate and the converged reference psi_ref in lock-step from the same launch, noise and
disorder seed. At each save point it prints I = 1 - |<a, b>| / (|a| |b|) and the relative L2 difference against
psi_ref. --with_strang adds the Strang step of the reference solver at 5 um (computed with the F2 passes, which agree
with the reference solver to round-off). It shows the step error of the original production step.
--dz_ref sets the step of psi_ref (default 5 um). docs/VALIDATION.md gives the 3 m results and their cost.
The default (T3, 1 cm) takes about 5 minutes on one H200. The full 3 m run takes about 21 H200 hours.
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
    ap.add_argument("--task", default="T3")
    ap.add_argument("--L", type=float, default=1.0e4, help="length in um")
    ap.add_argument("--save_um", type=float, default=2.5e3, help="distance between save points in um")
    ap.add_argument("--dz", type=float, default=25.0, help="step of the candidate in um")
    ap.add_argument("--dz_ref", type=float, default=5.0, help="step of psi_ref in um")
    ap.add_argument("--with_strang", action="store_true")
    ap.add_argument("--nt", type=int, default=None)
    ap.add_argument("--modes_file", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda")
    p = c3.task_params(args.task, nt=args.nt, modes_file=args.modes_file)
    md, psi0 = c3.build_start(p, dev)
    runs = [c3.Run(f"B1-FG {args.dz_ref:g} um (psi_ref)", c3.make("solver", p, md, dev, dz=args.dz_ref), psi0, dev),
            c3.Run(f"B1-FG {args.dz:g} um", c3.make("solver", p, md, dev, dz=args.dz), psi0, dev)]
    if args.with_strang:
        runs.append(c3.Run("Strang 5 um", c3.make("F2", p, md, dev, dz=5.0), psi0, dev))
    del psi0
    for r in runs:
        n = args.save_um / float(r.s.dz)
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"save_um = {args.save_um} is not a multiple of the step {r.s.dz} um of {r.name}")
    print(f"GPU {c3.gpu_name(dev)}, task {args.task}, nt {p['nt']}", flush=True)
    print("| z (m) | " + " | ".join(f"I {r.name}" for r in runs[1:]) + " | " +
          " | ".join(f"rel L2 {r.name}" for r in runs[1:]) + " |")
    print("|---" * (2 * len(runs) - 1) + "|")
    z = 0.0
    while z < args.L - 1e-6:
        for r in runs:
            r.advance(int(round(args.save_um / float(r.s.dz))))
        z += args.save_um
        ref = runs[0].physical()
        vals = [c3.compare(ref, r.physical()) for r in runs[1:]]
        print(f"| {z / 1e6:.4f} | " + " | ".join(c3.fmt(v[0]) for v in vals) + " | " +
              " | ".join(c3.fmt(v[1]) for v in vals) + " |", flush=True)
        del ref


if __name__ == "__main__":
    main()
