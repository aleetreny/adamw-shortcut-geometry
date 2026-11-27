"""Exact numbers for the two-feature linear example (Proposition 2 in the appendix).

    python experiments/linear_example.py   # writes results/linear_example.json

y in {-1, +1}; x = y (Z v + S u), Z ~ N(1, 0.1), S in {-1, +1} with E[S] = 0.8, v and u unit vectors
with disjoint supports. A linear predictor with coefficients (a, b) along (v, u) has square loss
L(a, b) = (1 - a - 0.8 b)^2 + 0.1 a^2 + 0.36 b^2, and on reversed inputs (S = -1) accuracy P(Z > b / a).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

VAR_Z, MEAN_S = 0.1, 0.8
VAR_S = 1.0 - MEAN_S ** 2


def loss(a, b):
    return (1 - a - MEAN_S * b) ** 2 + VAR_Z * a ** 2 + VAR_S * b ** 2


def reversed_accuracy(a, b):
    z = (b / a - 1.0) / math.sqrt(VAR_Z)
    return 0.5 * math.erfc(z / math.sqrt(2.0))  # P(Z > b / a)


def ball_solution(mu=0.5):
    """Minimiser of L + mu (a^2 + b^2), i.e. of L on the ball of its own radius."""
    A = np.array([[2 + 2 * VAR_Z + 2 * mu, 2 * MEAN_S], [2 * MEAN_S, 2 * MEAN_S ** 2 + 2 * VAR_S + 2 * mu]])
    rhs = np.array([2.0, 2 * MEAN_S])
    return np.linalg.solve(A, rhs)


def box_corner_at_loss(l1_v, l1_u, target):
    """Smallest box radius B whose corner (B l1_v, B l1_u) has loss `target`, and the corner."""
    # L(B l1_v, B l1_u) = qa B^2 + qb B + qc
    qa = (l1_v + MEAN_S * l1_u) ** 2 + VAR_Z * l1_v ** 2 + VAR_S * l1_u ** 2
    qb = -2 * (l1_v + MEAN_S * l1_u)
    qc = 1.0 - target
    B = (-qb - math.sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)
    return B, (B * l1_v, B * l1_u)


def box_minimiser_bruteforce(B, l1_v, l1_u, n=2001):
    a = np.linspace(-B * l1_v, B * l1_v, n)[:, None]
    b = np.linspace(-B * l1_u, B * l1_u, n)[None, :]
    Lg = loss(a, b)
    i, j = np.unravel_index(np.argmin(Lg), Lg.shape)
    return float(a[i, 0]), float(b[0, j])


def main():
    a0, b0 = ball_solution()
    L0 = float(loss(a0, b0))
    au, bu = ball_solution(mu=0.0)  # unconstrained minimiser of L
    out = dict(ball=dict(a=float(a0), b=float(b0), radius=float(math.hypot(a0, b0)), loss=L0,
                         reversed_acc=reversed_accuracy(a0, b0)),
               unconstrained=dict(a=float(au), b=float(bu), outside_ball=bool(math.hypot(au, bu) > math.hypot(a0, b0))))
    for name, l1_u in (("box_sparse_shortcut", 1.0), ("box_dense_shortcut", 2.0)):
        B, (a, b) = box_corner_at_loss(2.0, l1_u, L0)
        ga = -2 * (1 - a - MEAN_S * b) + 2 * VAR_Z * a  # dL/da at the corner
        gb = -2 * MEAN_S * (1 - a - MEAN_S * b) + 2 * VAR_S * b
        abf, bbf = box_minimiser_bruteforce(B, 2.0, l1_u)
        out[name] = dict(l1_u=l1_u, radius=B, a=a, b=b, loss=float(loss(a, b)), reversed_acc=reversed_accuracy(a, b),
                         grad_a=ga, grad_b=gb, kkt_corner=bool(ga < 0 and gb < 0),
                         bruteforce_a=abf, bruteforce_b=bbf)
    path = Path(__file__).resolve().parents[1] / "results" / "linear_example.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
