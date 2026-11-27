# Spreading a Shortcut Can Reverse AdamW's Advantage over L2

Code, per-run results and LaTeX source for a short paper on how decoupled weight decay interacts with the coordinate support of a spurious shortcut.

- **Preprint:** [`paper/preprint.pdf`](paper/preprint.pdf)
- **Anonymous workshop version** (OPT 2027 format, 5-page main text plus references and appendix): [`paper/opt2027_submission.pdf`](paper/opt2027_submission.pdf)
- **Regenerate every table and check the quoted numbers without retraining (a few seconds):** `python experiments/audit_tables.py`

## The experiment in one paragraph

Append a shortcut to an MNIST digit (0 versus 1 or 2) on four extra coordinates, agreeing with the label with probability 0.95 during training. Then spread the same signal over 196 coordinates with the same $\ell_2$ norm. For SGD with coupled $\ell_2$ regularisation this is one problem written in two orthonormal bases: with a transported initialisation and shared mini-batches its iterates are carried along by the same orthogonal map, and its predictions do not change. AdamW's do. Projected SGD onto an $\ell_\infty$ box, the geometry that [Xie and Li (2024)](https://arxiv.org/abs/2404.04454) identified for full-batch AdamW, reproduces the change with the optimiser held fixed; projection onto an $\ell_2$ ball does not.

## Main results

Matched training BCE of 0.10, ten seeds, paired differences in accuracy on test images whose shortcut is reversed (percentage points, 95% Student-$t$ intervals):

| Comparison | shortcut on 4 coordinates | same shortcut on 196 coordinates |
|---|---:|---:|
| AdamW − SGD+L2 | +29.9 [+26.2, +33.6] | −22.9 [−28.3, −17.5] |
| $\ell_\infty$ box − $\ell_2$ ball (same SGD) | +29.3 [+23.4, +35.2] | −26.3 [−29.0, −23.7] |
| Adam+L2 − SGD+L2 | −0.5 [−3.3, +2.4] | +3.8 [−5.0, +12.5] |

- **Where the sign changes.** Sweeping the support from 1 to 196 coordinates, the pointwise 95% intervals for AdamW's gap lie above zero up to $k=9$ and below from $k=25$; for the box, up to $k=4$ and from $k=16$. The change happens close to where the units' mean alignment with the shortcut matches the value SGD+L2 reaches (0.084 at every $k$), after the box's cap $B\|u\|_1 = B\sqrt{k}$ stops binding. This is an association at the sampled supports, not a measured mediation.
- **Random dense directions.** Rotating only the shortcut block gives $\|u\|_1 \approx 11.1$–$11.6$; reading the support sweep at $k=\|u\|_1^2$ predicts −18.9 pp for AdamW and −25.3 pp for the box, and the five draws give −19.0 to −18.4 and −25.2 to −25.1.
- **What the box does not explain.** After a random rotation of the whole input, box and ball agree (−1.2 to +1.9 pp, every interval contains zero) but AdamW keeps +5.8 to +8.4 pp over SGD+L2.
- **Controls.** With an uninformative shortcut ($\rho=0.5$) the ten-seed mean reversed accuracy of every family stays between 97.2% and 99.4%; the sign change survives a trainable second layer with biases, halved or doubled step sizes and a doubled horizon; the unregularised corner-patch experiment of [Vasudeva et al. (2025)](https://arxiv.org/abs/2505.24022) reproduces in ordering (66.2% SGD, 90.2% Adam, against their 66.6% and 86.0%).

![Reversed-shortcut accuracy against training loss](figures/fig1_curves.png)

![Support sweep, alignment with the shortcut and random orthogonal maps](figures/fig2_sweep.png)

## Reproduce

Tested with Python 3.11, PyTorch 2.15.0, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, scikit-learn 1.9.1 and Matplotlib 3.11.2 on macOS (Apple silicon, CPU only).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify every table and number in the paper from the CSVs in results/ (no training)
python experiments/audit_tables.py

# 2. Re-run all experiments (25,510 short CPU training runs, 25,460 result rows; about 15 min with 16 workers on a laptop).
#    MNIST is downloaded by torchvision into data/ on first use.
python experiments/run_experiments.py --workers 16

# 3. Regenerate the figures and the LaTeX tables, then re-check
python experiments/make_figures.py
python experiments/audit_tables.py --write-tables
```

Each run is single-threaded and seeded, so results do not depend on the number of workers: re-running the random-rotation experiment reproduced all 6,600 earlier rows exactly.

To rebuild the PDFs with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd paper
tectonic -X compile opt2027_submission.tex
tectonic -X compile preprint.tex
```

## Repository layout

| Path | Contents |
|---|---|
| `experiments/common.py` | data, shortcut construction, orthogonal transports, training loop and metrics |
| `experiments/run_experiments.py` | E1 support sweep, E2 random orthogonal maps, E3 negative control, E4 trainable second layer, E5 step size and horizon, E6 replication of Vasudeva et al., E7 transport check, E8 fresh splits and boundaries, E9 other optimisers, E10 probe sensitivity |
| `experiments/linear_example.py` | exact numbers for the two-feature linear example (Proposition 2) |
| `experiments/analysis.py` | loss-matched interpolation and paired intervals |
| `experiments/audit_tables.py` | regenerates `paper/tables/*.tex` and checks every number quoted in `paper/sections/*.tex` |
| `experiments/make_figures.py` | vector figures in `figures/` and `paper/figures/` |
| `experiments/make_supplement.py` | builds the anonymous supplementary archive for double-blind review in `_local/` |
| `results/` | one CSV row per training run, plus `core_geometry.csv` and `run_metadata.json` |
| `paper/` | shared sections, generated tables, bibliography and the two wrappers |

## Templates

`paper/opt2026.cls`, `jmlr.cls` and `jmlrutils.sty` are the official OPT workshop style files ([opt-ml.org](https://opt-ml.org/), 2026 edition), included unmodified; the OPT 2027 class has not been released yet, so the anonymous wrapper sets the 2027 header through the class's own `\jmlrproceedings` and `\author` commands and loads `fontenc` so that XeTeX picks up the Times fonts the class selects. Swap in `opt2027.cls` when it appears. `paper/neurips_2026.sty` is the official NeurIPS 2026 style, used unmodified with the `[preprint]` option.

## Citation

```bibtex
@misc{treny2026adamwshortcuts,
  author = {Treny, Alejandro},
  title  = {Spreading a Shortcut Can Reverse {AdamW}'s Advantage over {L2}},
  year   = {2026},
  howpublished = {Preprint},
  url    = {https://github.com/aleetreny/adamw-shortcut-geometry}
}
```

## Licence

Code is released under the MIT licence (see `LICENSE`). The style files in `paper/` keep their own licences.
