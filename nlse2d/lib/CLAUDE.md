# nlse2d/lib: helper modules of the 2+1D solver

This folder holds the reference solver D and the fiber profiles. `../solver.py` and `../run.py` import them. Do not change them: the bit equality of the solver depends on them.

## Files

| File | What it does | How to use |
|---|---|---|
| `model2d.py` | The reference solver D: function `split_step_pert_to_mode_torch`, disorder models, absorber, output positions. | `import model2d`. `../../reproduce/bitwise_2d.py` uses it as the reference. |
| `fibers.py` | Index profiles, grids and core radii of the fibers. | `import fibers` |

## Inputs and outputs

The function takes the launch field, the grid, the index profile and the step parameters. It returns the projections on the eigenmodes, the final field and the power (`../../docs/METHOD_2D.md`).

## Checks

`../../reproduce/bitwise_2d.py` compares `model2d.split_step_pert_to_mode_torch` with `../solver.py`.
