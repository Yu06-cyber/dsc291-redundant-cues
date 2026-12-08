# Who Gets the Credit? Feature Attribution Under Redundant Cues

Code for the DSC 291 final project. It extends the ground-truth benchmark of
Zhou et al. (AAAI 2022) to the case where two planted cues both encode the
label, measures by intervention which cue each trained model uses, and checks
whether seven attribution methods divide their attribution between the cues
in the same way.

## Files

| File | What it does |
|---|---|
| `data.py` | Downloads and reads CIFAR-10 (binary version, md5-checked). |
| `cues.py` | Plants the two cues: a checkerboard watermark (A) and a two-tone tint (B). |
| `model.py` | Small ResNet and its training loop. |
| `attribution.py` | Gradient, SmoothGrad, Grad x Input, Integrated Gradients, GradientSHAP, Grad-CAM, Occlusion. |
| `run_experiments.py` | Trains every model, runs the interventions and the attribution methods, writes one JSON and one NPZ file per model. |
| `make_figures.py` | Reads the run files and writes the figures, the LaTeX tables and `summary.json`. |
| `results/` | The run files (one JSON and one NPZ per model), the training logs and `summary.json` used in the paper. |

## Reproducing the paper

```bash
pip install -r requirements.txt
python run_experiments.py --data-root data --out results
python make_figures.py --out results --paper ../paper --example-ratio 4
```

`--paper` is the folder that receives `figures/` and `tables/`; `../paper` is
the LaTeX source of the paper. `--example-ratio 4` selects the models shown in
the middle row of Figure 4 (without it the script picks r = 5.66). The run
files in `results/runs/` are the ones the paper was built from, so the second
command alone regenerates every figure and table.

`run_experiments.py` downloads CIFAR-10 (about 170 MB) into `data/` on first
use. Runs that already have a file in `results/runs/` are skipped, so delete
that folder to recompute everything.

For a quick check that the code runs, without downloading anything, train two
models on synthetic images (about half a minute on a laptop):

```bash
python run_experiments.py --synthetic --seeds 0 --conditions redundant_r4 control_A --out /tmp/smoke
```

`--synthetic` on its own trains all 88 models on synthetic images.

The exact settings used for the paper are in `results/command.txt`.

`make_figures.py` also writes `tables/tab_models.tex`, a per-condition summary
(accuracy with one cue removed, cue-conflict rate, reliance range). The 7-page
paper does not include it; the same numbers are in `results/summary.json`.

## Notes

- Experiments were run with PyTorch on the Apple MPS backend. Seeds are fixed,
  but MPS is not bit-for-bit deterministic, so numbers can differ slightly
  between runs.
- `make_figures.py` needs only numpy and matplotlib.
