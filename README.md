# Spreading a Shortcut Can Reverse AdamW's Advantage over L2

[arXiv:2611.39920](https://arxiv.org/abs/2611.39920) · [PDF](https://arxiv.org/pdf/2611.39920)

## The same shortcut, spread out

A spurious shortcut is a feature that predicts the label during training but not at test time. In this study a two-layer ReLU network separates the MNIST digit 0 from 1 and 2, and an extra block of inputs carries a shortcut whose sign agrees with the label with probability 0.95. The shortcut either sits on four coordinates, like a coloured corner patch, or is spread over 196 coordinates with the same $\ell_2$ norm, like a faint tint. At test time I reverse the shortcut and measure how much accuracy survives.

For SGD with coupled $\ell_2$ regularisation (SGD+L2) the two versions are the same problem. They differ by an orthogonal map on the shortcut block, and if the initial weights are transported by the same map and the mini-batches are shared, every gradient and every update follows that map, so the logits agree at every step in exact arithmetic. SGD projected onto a Frobenius ball behaves the same way, since the map leaves its radius unchanged.

AdamW does not. At the same training loss, it beats SGD+L2 on the four-coordinate shortcut and falls behind it on the 196-coordinate one. The first figure shows the full loss curves; the table takes a slice at training binary cross-entropy (BCE) 0.10, with paired gaps in reversed-shortcut accuracy in percentage points (pp) and 95% Student-$t$ intervals over ten seeds.

| Comparison | 4 coordinates | 196 coordinates |
|---|---:|---:|
| AdamW − SGD+L2 | +29.9 [+26.2, +33.6] | −22.9 [−28.3, −17.5] |
| $\ell_\infty$ box − $\ell_2$ ball (same SGD) | +29.3 [+23.4, +35.2] | −26.3 [−29.0, −23.7] |
| Adam+L2 − SGD+L2 | −0.5 [−3.3, +2.4] | +3.8 [−5.0, +12.5] |

![Reversed-shortcut accuracy against training loss for sparse and dense shortcuts](figures/fig1_curves.png)

## What the box explains, and what it does not

[Xie and Li](https://proceedings.mlr.press/v235/xie24e.html) showed that full-batch AdamW, when it converges under their conditions, ends up inside a box, $\|W\|_{\max}\le 1/\lambda$. A box limits each weight separately. For a shortcut direction $u$ with unit $\ell_2$ norm, Hölder's inequality gives the largest alignment a hidden unit can reach as $B\|u\|_1$, which for a signal spread evenly over $k$ coordinates is $B\sqrt{k}$. Because the shortcut has its own block, aligning with it uses none of the digit's budget; in a ball, the two share one squared-norm budget.

Keeping the SGD update fixed and changing only the set it projects onto, from the ball to the box, reproduces the reversal. The support sweep shows where it happens: the gap closes near the supports where the box and SGD+L2 reach similar shortcut alignment. This is an association at the measured supports, since the alignment averages over hidden units and does not say which ones fire on a given input. My runs use mini-batch ReLU networks, so for AdamW $1/\lambda$ is a nominal radius.

![Support sweep, hidden-unit alignment and gaps after random orthogonal maps](figures/fig2_sweep.png)

The third panel tests how far the explanation reaches. Rotating only the shortcut block gives dense directions whose gaps fall within about half a point of what the sweep predicts. Rotating the whole input mixes the digit and shortcut coordinates; box and ball then agree within uncertainty, whereas AdamW keeps +5.8 to +8.4 pp over SGD+L2 across the five draws. That residual is exploratory, and the box does not explain it.

The strength and reliability of the shortcut also matter. Doubling its strength removes the dense disadvantage. Making it less reliable shrinks the gaps at the original loss target, and matching at half the loss of a shortcut-only predictor brings the dense disadvantage back at both reliability levels, while the sparse advantage returns only at the higher one.

Appendix D isolates the geometry in a two-feature linear model with the core and the shortcut in disjoint blocks, where a ball and a box are tuned to the same population square loss. The ball's solution does not change when the shortcut rotates. The box beats it when the shortcut sits on one coordinate and falls to chance when both features are equally spread, so in that model the feasible set alone produces the reversal.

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
@article{trenyortega2026adamwshortcuts,
  author        = {Treny Ortega, Alejandro},
  title         = {Spreading a Shortcut Can Reverse {AdamW}'s Advantage over {L2}},
  journal       = {arXiv preprint arXiv:2611.39920},
  year          = {2026},
  eprint        = {2611.39920},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39920}
}
```

The code is released under the [MIT licence](LICENSE). The style files keep their own licences.
