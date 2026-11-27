"""Shared data, shortcut construction, training loop and metrics.

Setting
-------
Inputs are x = [x_core, x_sc] in R^392. x_core is a 14x14 MNIST digit (0 versus
{1, 2}), flattened to 196 pixels in [0, 1]. x_sc = alpha * s * u lives in a
separate 196-dimensional block, where s in {-1, +1} agrees with the label sign
on a fraction rho of training examples and u is a unit vector. Every shortcut
direction u used here has ||u||_2 = 1, so the shortcut carries the same l2
energy (alpha = 2.5) whatever its support.

All directions are related by orthogonal maps T of R^392. If the first-layer
initialisation is transported as W0 -> W0 T^T and the mini-batch sequence is
shared, SGD with coupled L2 and SGD projected onto a Frobenius ball follow
exactly transported trajectories (up to float32 rounding), so their predictions
cannot depend on u. Adam, AdamW and SGD projected onto an l_inf box act
coordinate by coordinate and have no such guarantee.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE = DATA_DIR / "mnist14_0v12.npz"

D_CORE = 196
D_SC = 196
D = D_CORE + D_SC
WIDTH = 64
ALPHA = 2.5
INIT_SCALE = 1e-3
STEPS = 1500
BATCH = 64
LR = {"SGD": 0.1, "Adam": 1e-3, "AdamW": 1e-3, "Ball": 0.1, "Box": 0.1,
      "SGDm": 0.01, "SignW": 1e-3, "AdamWcos": 1e-3}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _build_cache() -> None:
    from torchvision import datasets, transforms

    tf = transforms.Compose([transforms.Resize((14, 14), antialias=True), transforms.ToTensor()])
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = datasets.MNIST(root=str(DATA_DIR), train=train, download=True, transform=tf)
        xs, ys = [], []
        for img, lab in ds:
            if lab in (0, 1, 2):
                xs.append(img.view(-1).numpy())
                ys.append(0 if lab == 0 else 1)
        out[f"X_{split}"] = np.stack(xs).astype(np.float32)
        out[f"y_{split}"] = np.asarray(ys, dtype=np.int64)
    np.savez_compressed(CACHE, **out)


def load_mnist_0v12():
    """Full MNIST 0-vs-{1,2} at 14x14 (train and test), cached as .npz."""
    if not CACHE.exists():
        _build_cache()
    z = np.load(CACHE)
    return (z["X_train"], z["y_train"]), (z["X_test"], z["y_test"])


def _balanced(X, y, n_total, rng):
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    k = min(n_total // 2, len(idx0), len(idx1))
    idx = np.concatenate([idx0[:k], idx1[:k]])
    rng.shuffle(idx)
    rem = np.setdiff1d(np.arange(len(y)), idx)
    return X[idx], y[idx], rem


def load_splits(split_seed: int = 0):
    """Balanced train (3000), validation (1000, for last-layer probes) and test (1960).

    split_seed = 0 is the split used throughout the paper; other values give fresh splits.
    """
    (Xtr_all, ytr_all), (Xte_all, yte_all) = load_mnist_0v12()
    rng = np.random.default_rng(split_seed)
    Xtr, ytr, rem = _balanced(Xtr_all, ytr_all, 3000, rng)
    Xva, yva, _ = _balanced(Xtr_all[rem], ytr_all[rem], 1000, rng)
    Xte, yte, _ = _balanced(Xte_all, yte_all, 1960, rng)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)


# ---------------------------------------------------------------------------
# Shortcut directions and orthogonal transports
# ---------------------------------------------------------------------------
def u_support(k: int) -> np.ndarray:
    """Unit vector spread uniformly over the first k coordinates of the shortcut block."""
    u = np.zeros(D_SC, dtype=np.float64)
    u[:k] = 1.0 / math.sqrt(k)
    return u


def householder(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Orthogonal reflection H with H a = b for unit vectors a != b (identity if a == b)."""
    d = a - b
    n = np.linalg.norm(d)
    if n < 1e-14:
        return np.eye(len(a))
    d = d / n
    return np.eye(len(a)) - 2.0 * np.outer(d, d)


def random_orthogonal(n: int, seed: int) -> np.ndarray:
    """Haar-distributed orthogonal matrix (QR of a Gaussian matrix with sign correction)."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(M)
    return Q * np.sign(np.diag(R))


def block_diag(A: np.ndarray | None, B: np.ndarray | None) -> np.ndarray:
    T = np.eye(D)
    if A is not None:
        T[:D_CORE, :D_CORE] = A
    if B is not None:
        T[D_CORE:, D_CORE:] = B
    return T


def shortcut_signs(y, rho, mode, rng):
    s = (2 * y - 1).astype(np.float64)
    if mode == "train":
        flip = rng.random(len(y)) < (1.0 - rho)
        return np.where(flip, -s, s)
    if mode == "same":
        return s
    if mode == "flip":
        return -s
    if mode == "neutral":
        return np.zeros_like(s)
    raise ValueError(mode)


def make_inputs(X_core, s, u_sc, core_rot=None, alpha=ALPHA):
    """x = [core, alpha * s * u_sc]; optional orthogonal map applied to the core block."""
    core = X_core.astype(np.float64)
    if core_rot is not None:
        core = core @ core_rot.T
    sc = alpha * s[:, None] * u_sc[None, :]
    return np.concatenate([core, sc], axis=1).astype(np.float32)


def base_init(seed: int) -> np.ndarray:
    """First-layer initialisation for the reference (k = 4) coordinates."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn((WIDTH, D), generator=g) * (INIT_SCALE / math.sqrt(D))).numpy().astype(np.float64)


def head_init(seed: int) -> torch.Tensor:
    """Fixed second layer a_i = +-1/sqrt(width), as in Vasudeva et al."""
    g = torch.Generator().manual_seed(10_000 + seed)
    return (torch.randint(0, 2, (WIDTH,), generator=g).float() * 2.0 - 1.0) / math.sqrt(WIDTH)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def effective_box(method: str, param: float) -> float:
    """l_inf radius implied by the method: B for the box, 1/lambda for AdamW (Xie & Li, 2024)."""
    if method == "Box":
        return float(param)
    if method in ("AdamW", "AdamWcos", "SignW") and param > 0:
        return 1.0 / float(param)
    return float("nan")


def train_run(
    data: dict,
    method: str,
    param: float,
    seed: int,
    W0: np.ndarray,
    u_full: np.ndarray,
    sc_support: np.ndarray | None,
    steps: int = STEPS,
    lr: float | None = None,
    trainable_head: bool = False,
    probe: bool = True,
    return_logits: bool = False,
):
    """Train one two-layer ReLU network and return a metrics dict.

    data: dict with float32 arrays Xtr, ytr, Xsame, Xflip, Xneut, yte, Xval_neut, yval.
    method: SGD | Adam | AdamW (param = weight decay) or Ball | Box (param = radius).
    u_full: unit shortcut direction in R^392 in the current coordinates.
    sc_support: boolean mask of the shortcut's coordinate support (None if not axis-supported).
    """
    lr = LR[method] if lr is None else lr
    Xtr = torch.from_numpy(data["Xtr"])
    ytr = torch.from_numpy(data["ytr"].astype(np.float32))
    W = torch.nn.Parameter(torch.from_numpy(W0.astype(np.float32)).clone())
    a = head_init(seed)
    params = [W]
    b1 = b2 = None
    if trainable_head:
        a = torch.nn.Parameter(a.clone())
        b1 = torch.nn.Parameter(torch.zeros(WIDTH))
        b2 = torch.nn.Parameter(torch.zeros(1))
        params = [W, a, b1, b2]

    def f(x):
        h = x @ W.T
        if b1 is not None:
            h = h + b1
        out = F.relu(h) @ a
        return out + b2 if b2 is not None else out

    if method == "SGD":
        opt = torch.optim.SGD(params, lr=lr, weight_decay=param)
    elif method == "Adam":
        opt = torch.optim.Adam(params, lr=lr, weight_decay=param)
    elif method == "AdamW":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=param)
    elif method in ("Ball", "Box", "SignW"):
        opt = torch.optim.SGD(params, lr=lr, weight_decay=0.0)
    elif method == "SGDm":  # heavy-ball momentum 0.9 with coupled L2
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=param)
    elif method == "AdamWcos":  # AdamW with a cosine step-size schedule to zero
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=param)
    else:
        raise ValueError(method)
    sched = None
    if method == "AdamWcos":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1.0 + math.cos(math.pi * t / steps)))

    N = Xtr.shape[0]
    brng = np.random.default_rng(seed + 1000)
    batches = brng.integers(0, N, size=(steps, BATCH))
    for t in range(steps):
        ids = torch.from_numpy(batches[t])
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(f(Xtr[ids]), ytr[ids])
        loss.backward()
        if method == "SignW":  # sign descent with decoupled decay: w <- (1 - lr*lambda) w - lr*sign(g)
            with torch.no_grad():
                for prm in params:
                    prm.mul_(1.0 - lr * param).sub_(lr * torch.sign(prm.grad))
        else:
            opt.step()
        if sched is not None:
            sched.step()
        if method == "Ball":
            with torch.no_grad():
                n = W.norm()
                if n > param:
                    W.mul_(param / n)
        elif method == "Box":
            with torch.no_grad():
                W.clamp_(-param, param)

    out = dict(method=method, param=float(param), seed=seed, steps=steps, lr=lr)
    with torch.no_grad():
        out["train_bce"] = float(F.binary_cross_entropy_with_logits(f(Xtr), ytr))
        yte = torch.from_numpy(data["yte"]).bool()
        z_same = f(torch.from_numpy(data["Xsame"]))
        z_flip = f(torch.from_numpy(data["Xflip"]))
        z_neut = f(torch.from_numpy(data["Xneut"]))
        p_same, p_flip, p_neut = z_same > 0, z_flip > 0, z_neut > 0
        out["same_acc"] = float((p_same == yte).float().mean())
        out["neut_acc"] = float((p_neut == yte).float().mean())
        out["rev_acc"] = float((p_flip == yte).float().mean())
        out["flip_rate"] = float((p_same != p_flip).float().mean())
        y0 = ~yte
        out["rev_acc_y0"] = float((p_flip[y0] == yte[y0]).float().mean())
        out["rev_acc_y1"] = float((p_flip[yte] == yte[yte]).float().mean())
        out["same_acc_y0"] = float((p_same[y0] == yte[y0]).float().mean())
        out["same_acc_y1"] = float((p_same[yte] == yte[yte]).float().mean())
        out["worst_group_acc"] = min(out["rev_acc_y0"], out["rev_acc_y1"], out["same_acc_y0"], out["same_acc_y1"])
        ysign = yte.float() * 2.0 - 1.0  # how far the cue pushes the logit towards the label
        out["cue_logit_shift"] = float((ysign * (z_same - z_flip)).mean() / 2.0)
        Wn = W.detach().double().numpy()
        out["norm_F"] = float(np.linalg.norm(Wn))
        out["norm_inf"] = float(np.abs(Wn).max())
        proj = Wn @ u_full  # per-unit alignment with the shortcut direction
        out["sc_align_l2"] = float(np.linalg.norm(proj))
        out["sc_align_mean_abs"] = float(np.abs(proj).mean())
        Bf = effective_box(method, param)
        u_l1 = float(np.abs(u_full).sum())
        out["u_l1"] = u_l1
        out["box_radius"] = Bf
        out["sc_align_frac_of_box_bound"] = float(np.abs(proj).mean() / (Bf * u_l1)) if np.isfinite(Bf) else float("nan")
        if sc_support is not None and np.isfinite(Bf):
            out["sc_sat_frac"] = float((np.abs(Wn[:, sc_support]) >= 0.9 * Bf).mean())
            core_mask = np.zeros(D, dtype=bool)
            core_mask[:D_CORE] = True
            out["core_sat_frac"] = float((np.abs(Wn[:, core_mask]) >= 0.9 * Bf).mean())
        else:
            out["sc_sat_frac"] = float("nan")
            out["core_sat_frac"] = float("nan")
        out["dfr_rev_acc"] = float("nan")
        if probe:
            from sklearn.linear_model import LogisticRegression

            def feats(x):
                h = torch.from_numpy(x) @ W.T
                if b1 is not None:
                    h = h + b1
                return F.relu(h).double().numpy()

            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(feats(data["Xval_neut"]), data["yval"])
            out["dfr_rev_acc"] = float((clf.predict(feats(data["Xflip"])) == data["yte"]).mean())
    if return_logits:
        return out, dict(z_same=z_same.numpy(), z_flip=z_flip.numpy(), W=W.detach().double().numpy())
    return out


def build_data(splits, seed, rho, u_sc, core_rot=None, data_offset=100):
    """Inputs for one seed. Shortcut signs depend on (seed, rho) only, never on u."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
    rng = np.random.default_rng(seed + data_offset)
    s_tr = shortcut_signs(ytr, rho, "train", rng)
    return dict(
        Xtr=make_inputs(Xtr, s_tr, u_sc, core_rot),
        ytr=ytr,
        Xsame=make_inputs(Xte, shortcut_signs(yte, rho, "same", rng), u_sc, core_rot),
        Xflip=make_inputs(Xte, shortcut_signs(yte, rho, "flip", rng), u_sc, core_rot),
        Xneut=make_inputs(Xte, shortcut_signs(yte, rho, "neutral", rng), u_sc, core_rot),
        yte=yte,
        Xval_neut=make_inputs(Xva, shortcut_signs(yva, rho, "neutral", rng), u_sc, core_rot),
        yval=yva,
    )


def set_single_thread():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # can only be set once per process
        pass
