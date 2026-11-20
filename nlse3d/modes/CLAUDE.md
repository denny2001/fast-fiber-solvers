# nlse3d/modes: generator of the 3+1D mode file

This folder holds the script that computes the guided modes of the 256 x 256 grid and their frequency dependence. The solver needs its output file, which is too large (97 MB) to ship.

## Files

| File | What it does | How to run |
|---|---|---|
| `make_modes.py` | Computes the modes at the carrier and at offsets of the frequency, the Löwdin basis, the overlap tensor S of the first 15 modes and the dispersion constants. | `python nlse3d/modes/make_modes.py --fiber wu-grin-squeezed --device cpu` (5 to 25 minutes on a central processing unit (CPU)) or `--device cuda` |
| `mode_solver_gpu.py` | Chebyshev-filtered subspace iteration of the 2D solver D. | Imported by `make_modes.py`. |
| `fiber_bundle.py` | The overlap tensor S. | Imported by `make_modes.py`. |
| `driver2d.py` | The driver of the 2D solver D. `make_modes.py` uses its functions `guided_indices` and `lowdin_of_modes`. | Imported by `make_modes.py`. |

## Inputs and outputs

- Input: the fiber profile of `../lib/fibers.py`.
- Output: `../data/modes256_<fiber>.npz` (option `--out` changes it) and `..._summary.npz` (all keys except the mode arrays).

## Checks

Compare the arrays of the new summary file with `../data/modes256_wu-grin-squeezed_summary.npz`. `../../docs/REPRODUCE.md` (section 2) gives the md5 value of the file of the tests. A regeneration on a CPU gave all 38 numeric arrays bitwise equal to that file.
