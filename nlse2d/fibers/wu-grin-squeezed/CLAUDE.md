# nlse2d/fibers/wu-grin-squeezed: mode files of the production fiber

This folder must hold the two mode files of the 2+1D solver. The release does not ship them, because the eigenmode file has 839 MB.

## Files

| File | What it does | How to make it |
|---|---|---|
| `eigenmodes1064_200_res512.npy` | complex128 [200, 512, 512]: the 200 lowest eigenmodes of the fiber at 1.064 µm. | `python ../../make_modes.py` from this folder |
| `eigenvalues1064_200_res512.npy` | float64 [200]: their eigenvalues. | The same command |

## Checks

`../../../docs/REPRODUCE.md` (section 2) gives the md5 values of the files of the tests. A new file can differ in the sign and phase of each mode. Runs with it are valid, but they are not bitwise equal to the runs of the tests.
