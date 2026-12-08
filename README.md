# Who Gets the Credit? Feature Attribution When Two Cues Encode the Same Label

Final project for DSC 291, Interpretability and Explainability in Machine
Learning (UC San Diego, Fall 2026), by Yu Han.

The project extends the label-reassignment benchmark of Zhou et al.
("Do Feature Attribution Methods Correctly Attribute Features?", AAAI 2022) to
two redundant cues. Labels of CIFAR-10 images are reassigned at random, and a
watermark and a tint that both encode the new label are planted in separate
regions. Flipping each cue measures how much every trained model relies on it,
and seven attribution methods are scored on whether they divide their
attribution between the two cues in the same way.

## Contents

| Path | What it is |
|---|---|
| [`DSC291_Final_Project_Yu_Han.pdf`](DSC291_Final_Project_Yu_Han.pdf) | The paper (ICML 2024 template, 7 pages with references). |
| [`paper/`](paper) | LaTeX source of the paper, with the figures and tables it includes. Main file: `main.tex`. |
| [`code/`](code) | Code for the experiments, the figures and the tables. |
| [`code/results/`](code/results) | Saved results the paper was built from: one JSON and one NPZ file per trained model (88 models), the training logs and `summary.json`. |

## Data

The experiments use [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
(Krizhevsky, 2009), a public dataset. It is not stored in this repository:
`run_experiments.py` downloads the official binary archive,
<https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz> (about 170 MB), and
checks its md5 sum. A fixed random subset of 10,000 training images and 2,000
test images is used. The original class labels are discarded; labels are
reassigned at random and the two cues are planted by `code/cues.py`.

The data produced by the experiments are in
[`code/results/`](code/results): one JSON and one NPZ file for each of the 88
trained models, the training logs and `summary.json`.

## Reproducing the results

See [`code/README.md`](code/README.md). In short:

```bash
cd code
pip install -r requirements.txt
python run_experiments.py --data-root data --out results                  # trains the 88 models
python make_figures.py --out results --paper ../paper --example-ratio 4   # figures and tables
```

The saved run files are included, so the second command alone regenerates
every figure and table in the paper.
