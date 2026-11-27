# Spreading a Shortcut Can Reverse AdamW's Advantage over L2

[Read the preprint (PDF)](https://aleetreny.github.io/adamw-shortcut-geometry/paper/preprint.pdf)

## The same shortcut, spread out

Give a network a handwritten digit and four extra coordinates that usually give away the label. Now spread that hint over 196 coordinates. Each entry gets smaller, but the shortcut has the same $\ell_2$ norm and its sign still agrees with the training label with probability 0.95. We train at both supports and reverse the sign at test time. Can the optimiser tell which version it saw?

For SGD with coupled $\ell_2$ regularisation (SGD+L2), the two versions are related by an orthogonal map on the shortcut block. Rotate the initial weights along with the inputs and use the same mini-batches, and each gradient and weight update follows the same map. The logits agree at every step in exact arithmetic. The same argument works for SGD projected onto a Frobenius ball, whose radius is unchanged by the map.

AdamW behaves differently. At the same training loss, its advantage on the four-coordinate shortcut becomes a deficit on the 196-coordinate one. The first figure shows how that comparison changes across the loss curves. The table takes a slice at training binary cross-entropy (BCE) 0.10. Each cell gives the paired gap in reversed-shortcut accuracy in percentage points (pp), with a 95% Student-$t$ interval over ten seeds.

| Comparison | 4 coordinates | 196 coordinates |
|---|---:|---:|
| AdamW − SGD+L2 | +29.9 [+26.2, +33.6] | −22.9 [−28.3, −17.5] |
| $\ell_\infty$ box − $\ell_2$ ball (same SGD) | +29.3 [+23.4, +35.2] | −26.3 [−29.0, −23.7] |
| Adam+L2 − SGD+L2 | −0.5 [−3.3, +2.4] | +3.8 [−5.0, +12.5] |

![Reversed-shortcut accuracy against training loss for sparse and dense shortcuts](figures/fig1_curves.png)

## What the box can explain

A box of radius $B$ limits each weight separately. For a shortcut direction $u$ with unit $\ell_2$ norm, Hölder's inequality gives the maximum alignment of a hidden unit with that direction, $B\|u\|_1$. Spread the same signal evenly over $k$ coordinates and the cap grows as $B\sqrt{k}$. Because the shortcut has its own block, reaching further along that direction uses none of the digit's coordinate budget. In the ball, the two blocks draw on the same squared-norm budget.

We kept the SGD update fixed and changed only the set onto which it projects. Switching from the ball to the box reproduced the reversal. The support sweep shows where this happens. The accuracy gap approaches zero near the supports where the box and SGD+L2 learn similar shortcut alignments. That coincidence describes the measured supports. The alignment averages over hidden units and does not tell us which ones fire on a given input. The box is motivated by an exact result for convergent full-batch AdamW under [Xie and Li's conditions](https://proceedings.mlr.press/v235/xie24e.html), so $1/\lambda$ serves as a nominal radius for our mini-batch ReLU runs.

![Support sweep, hidden-unit alignment and gaps after random orthogonal maps](figures/fig2_sweep.png)

The third panel gives the comparison that tests the reach of the explanation. Rotating just the shortcut block produces dense directions whose gaps are close to those predicted by the sweep. Rotating the whole input mixes the digit and shortcut coordinates. The box and ball then agree within uncertainty, while AdamW keeps +5.8 to +8.4 pp over SGD+L2 across the five draws. That residual is exploratory. The projection control leaves it unexplained.

How much the network needs the shortcut also matters. Doubling its strength removes the dense disadvantage in this experiment. Making the shortcut less reliable shrinks the gaps at the original loss target. When we instead match at half the loss of a shortcut-only predictor, the dense disadvantage returns at both lower reliability settings, and the sparse advantage returns only at the higher of the two.

Appendix D puts the geometry on its own in a two-feature linear model. The core and shortcut occupy disjoint blocks, and the ball and box are tuned to the same population square loss. The ball solution stays fixed as the shortcut rotates. The box beats it when the shortcut is concentrated on one coordinate and falls to chance when the two features are equally spread. In that example the feasible set alone produces the reversal.

## Verify and reproduce

The audit recomputes every table from the saved result files and checks the quoted numerical claims tracked in the paper and README. The full suite comprises 25,510 short CPU training runs and produces 25,460 result rows. It takes about 15 minutes with 16 workers on the tested Apple silicon laptop. The transport check records comparisons that share reference fits. Torchvision downloads MNIST on the first training run.

The tested environment is Python 3.11, PyTorch 2.15.0, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, scikit-learn 1.9.1 and Matplotlib 3.11.2.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiments/audit_tables.py
```

To train from scratch, regenerate the figures and update the tables, run these commands from the repository root. The last command writes the anonymous review archive to `_local/supplement_anonymous.zip`.

```bash
python experiments/run_experiments.py --workers 16
python experiments/make_figures.py
python experiments/audit_tables.py --write-tables
python experiments/make_supplement.py
```

Build the two PDFs with Tectonic.

```bash
cd paper
tectonic -X compile opt2027_submission.tex
tectonic -X compile preprint.tex
```

The [anonymous OPT version](paper/opt2027_submission.pdf) uses the official OPT 2026 class and its style files unmodified. Until the 2027 class is released, the wrapper sets the 2027 header through the class's own `\jmlrproceedings` and `\author` commands. The preprint uses the NeurIPS 2026 style file with its `preprint` option.

## Citation

```bibtex
@misc{treny2026adamwshortcuts,
  author       = {Treny, Alejandro},
  title        = {Spreading a Shortcut Can Reverse {AdamW}'s Advantage over {L2}},
  year         = {2026},
  howpublished = {Preprint},
  url          = {https://aleetreny.github.io/adamw-shortcut-geometry/paper/preprint.pdf}
}
```

The code is released under the [MIT licence](LICENSE). The style files keep their own licences.
