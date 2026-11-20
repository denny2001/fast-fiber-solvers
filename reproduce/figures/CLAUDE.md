# reproduce/figures: output of the figure scripts

This folder receives the PNG files of the figure scripts of `../`. The release ships the files of one run, so that a reader can compare a new run with them. `../../README.md` shows `fig1_speed.png`.

## Files

| File | What it does | How to make it |
|---|---|---|
| `fig1_speed.png` | Figure 1: graphics processing unit (GPU) time per meter of fiber. | `python reproduce/fig1_speed.py` |
| `fig2_equivalence.png` | Validation figure: F2 against the reference. | `python reproduce/fig2_equivalence.py` |
| `fig3_accuracy_3m.png` | Validation figure: step methods over 3 m. | `python reproduce/fig3_accuracy_3m.py` |

## Checks

A new run of each script must show the same curves as the shipped file.
