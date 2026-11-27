# Spreading a Shortcut Can Reverse AdamW's Advantage over L2

[Read the preprint (PDF)](https://aleetreny.github.io/adamw-shortcut-geometry/paper/preprint.pdf)

## The same shortcut, spread out

This project started with a small experiment that I could not stop thinking about. Give a network a handwritten digit and four extra coordinates that usually give away the label. Then spread exactly the same hint over 196 coordinates. Each entry gets smaller, but the shortcut keeps its $\ell_2$ norm and its sign still agrees with the training label with probability 0.95. I train on both versions and flip the shortcut at test time. Does the optimiser care which version it saw?

For SGD with coupled $\ell_2$ regularisation (SGD+L2) the answer is no, and it has to be. The two versions differ by an orthogonal map on the shortcut block. Rotate the initial weights along with the inputs, keep the same mini-batches, and every gradient and every update follows the same map, so the logits agree at every step in exact arithmetic. The same holds for SGD projected onto a Frobenius ball, whose radius the map leaves alone.

AdamW does care. At the same training loss, its advantage on the four-coordinate shortcut turns into a deficit on the 196-coordinate one. The first figure shows the whole loss curve; the table takes a slice at training binary cross-entropy (BCE) 0.10, with paired gaps in reversed-shortcut accuracy in percentage points (pp) and 95% Student-$t$ intervals over ten seeds.

| Comparison | 4 coordinates | 196 coordinates |
|---|---:|---:|
| AdamW − SGD+L2 | +29.9 [+26.2, +33.6] | −22.9 [−28.3, −17.5] |
| $\ell_\infty$ box − $\ell_2$ ball (same SGD) | +29.3 [+23.4, +35.2] | −26.3 [−29.0, −23.7] |
| Adam+L2 − SGD+L2 | −0.5 [−3.3, +2.4] | +3.8 [−5.0, +12.5] |

![Reversed-shortcut accuracy against training loss for sparse and dense shortcuts](figures/fig1_curves.png)

## What a box can explain, and where it stops

The idea I followed comes from [Xie and Li](https://proceedings.mlr.press/v235/xie24e.html): when full-batch AdamW converges under their conditions, it ends up inside a box, $\|W\|_{\max}\le 1/\lambda$. A box limits each weight on its own. For a shortcut direction $u$ with unit $\ell_2$ norm, Hölder's inequality says a hidden unit can align with it at most $B\|u\|_1$, which for a signal spread evenly over $k$ coordinates is $B\sqrt{k}$. Because the shortcut lives in its own block, reaching further along it costs the digit nothing. Inside a ball, the two fight over one squared-norm budget.

So I kept the SGD update fixed and changed only the set it projects onto. Swapping the ball for the box reproduced the reversal. The support sweep shows where it happens: the gap closes near the supports where the box and SGD+L2 end up with similar shortcut alignment. I treat that as a coincidence worth explaining rather than a measured mechanism, because the alignment averages over hidden units and does not tell me which ones fire on a given input. And since my runs are mini-batch ReLU networks, $1/\lambda$ is only a nominal radius for AdamW.

![Support sweep, hidden-unit alignment and gaps after random orthogonal maps](figures/fig2_sweep.png)

The third panel is where I tested how far the explanation reaches. Rotating just the shortcut block gives dense directions whose gaps land within about half a point of what the sweep predicts. Rotating the whole input mixes the digit's coordinates with the shortcut's, and there my neat story runs out: box and ball agree within uncertainty, while AdamW keeps +5.8 to +8.4 pp over SGD+L2 across the five draws. I report that residual as exploratory, and the box does not explain it.

How badly the network needs the shortcut matters too. Doubling its strength removes the dense disadvantage. Making it less reliable shrinks the gaps at the original loss target, and when I instead match at half the loss of a shortcut-only predictor, the dense disadvantage comes back at both reliability levels while the sparse advantage only comes back at the higher one.

Appendix D strips the problem down to geometry. In a two-feature linear model with the core and the shortcut in disjoint blocks, I tune a ball and a box to the same population square loss. The ball's solution does not move when the shortcut rotates. The box beats it when the shortcut sits on one coordinate and falls to chance when the two features are equally spread, so in that example the feasible set alone produces the reversal.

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
