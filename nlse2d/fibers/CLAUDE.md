# nlse2d/fibers: fiber data of the 2+1D solver

This folder holds the fiber bundles and one subfolder for the mode files of each fiber. `../run.py` reads `fiber_<fiber>_M<M>.npz` and `<fiber>/eigenmodes1064_200_res512.npy` from here.

## Files

| File | What it does | How to use |
|---|---|---|
| `fiber_wu-grin-squeezed_M15.npz` | Bundle of the production fiber: Löwdin matrix, propagation constants and overlap tensor of the first 15 guided modes. | Read by `../run.py` for the `shell` launch with `launch_M: 15` and the launch diagnostics. |
| `fiber_wu-grin-fm10_M10.npz` | Bundle of the fiber `wu-grin-fm10` (10 modes). | The same. Its mode files are not part of this release. |
| `wu-grin-squeezed/` | Folder for the two mode files of the production fiber. | Run `../make_modes.py` in it. |

## Checks

`../../reproduce/bitwise_2d.py` uses these files for the tasks of `../../reproduce/tasks2d/`.
