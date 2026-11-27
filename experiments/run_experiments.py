"""Run every experiment in the paper and write one CSV per experiment to results/.

    python experiments/run_experiments.py                 # everything (about 20 min on 16 CPU cores)
    python experiments/run_experiments.py --only E1,E7    # a subset

E1  support sweep: the same-energy shortcut on k in {1,...,196} coordinates, five
    constraint families, ten seeds, a grid of regularisation strengths per family.
E2  random rotations: full-space, shortcut-block-only and core-block-only Haar
    rotations (five draws each), SGD+L2, Adam+L2, AdamW and the l_inf box.
E3  negative control: rho = 0.5, so the shortcut carries no label information.
E4  trainable second layer and biases (all parameters regularised).
E5  sensitivity to the training horizon and the step size.
E6  replication of the coloured-patch MNIST experiment of Vasudeva et al. (2025).
E7  numerical check of the transport identity for SGD+L2 and the Frobenius ball.
E8  confirmation and boundaries: three fresh digit splits, shortcut amplitude 1.25 and 5,
    agreement 0.90 and 0.80, with label-by-shortcut group accuracies.
E9  other optimisers: SGD with momentum and coupled L2, sign descent with decoupled decay,
    and AdamW with a cosine step-size schedule.
E10 probe sensitivity: the E1 runs that bracket training BCE 0.10 at k = 4 and 196 are retrained
    and probed with six logistic decoders (C in {0.01, 1, 100}, raw or standardised features).

Every run is deterministic given its (seed, method, strength, frame). Workers run
single-threaded so the result does not depend on the number of workers.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker: no oversubscription, results independent of worker count

import argparse
import json
import math
import platform
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEEDS = list(range(10))
K_LIST = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 144, 196]
GRID = {
    "SGD": [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12],
    "Adam": [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12],
    "AdamW": [0.0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 30, 35, 40, 50, 60],
    "Ball": [5.0, 4.0, 3.5, 3.0, 2.6, 2.3, 2.0, 1.8, 1.6, 1.45, 1.3, 1.2],
    "Box": [0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02, 0.017, 0.014, 0.012, 0.01],
}
NEG_GRID = {
    "SGD": [0.0, 0.03, 0.10],
    "Adam": [0.0, 0.03, 0.10],
    "AdamW": [0.0, 10, 30],
    "Ball": [4.0, 2.0, 1.3],
    "Box": [0.15, 0.03, 0.015],
}
Q_DRAWS = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# Frames: how the reference (k = 4) problem is mapped by an orthogonal T
# ---------------------------------------------------------------------------
def frame_spec(kind: str, arg: int):
    """Return (T, u_full, support_mask, build) for one coordinate frame.

    T maps reference coordinates (shortcut on the first 4 shortcut coordinates)
    to this frame: x_frame = T x_ref, and the initialisation is W0_ref T^T.
    build(X_core, s) returns float32 inputs in this frame, built directly where
    possible so that the data themselves carry no rounding from T.
    """
    u4 = C.u_support(4)
    if kind == "support":
        uk = C.u_support(arg)
        T = C.block_diag(None, C.householder(u4, uk))
        mask = np.zeros(C.D, dtype=bool)
        mask[C.D_CORE:C.D_CORE + arg] = True
        return T, np.concatenate([np.zeros(C.D_CORE), uk]), mask, (lambda Xc, s, a=C.ALPHA: C.make_inputs(Xc, s, uk, alpha=a))
    if kind == "shortcut":
        Qs = C.random_orthogonal(C.D_SC, 8000 + arg)
        us = Qs @ u4
        T = C.block_diag(None, Qs)
        return T, np.concatenate([np.zeros(C.D_CORE), us]), None, (lambda Xc, s, a=C.ALPHA: C.make_inputs(Xc, s, us, alpha=a))
    if kind == "core":
        Qc = C.random_orthogonal(C.D_CORE, 9000 + arg)
        T = C.block_diag(Qc, None)
        mask = np.zeros(C.D, dtype=bool)
        mask[C.D_CORE:C.D_CORE + 4] = True
        return T, np.concatenate([np.zeros(C.D_CORE), u4]), mask, (lambda Xc, s, a=C.ALPHA: C.make_inputs(Xc, s, u4, core_rot=Qc, alpha=a))
    if kind == "full":
        Q = C.random_orthogonal(C.D, 7000 + arg)
        u_full = Q @ np.concatenate([np.zeros(C.D_CORE), u4])

        def build(Xc, s, a=C.ALPHA):
            ref = C.make_inputs(Xc, s, u4, alpha=a).astype(np.float64)
            return (ref @ Q.T).astype(np.float32)

        return Q, u_full, None, build
    raise ValueError(kind)


def make_data(splits, seed, rho, build, data_offset=100, alpha=C.ALPHA):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits
    rng = np.random.default_rng(seed + data_offset)
    s_tr = C.shortcut_signs(ytr, rho, "train", rng)
    return dict(
        Xtr=build(Xtr, s_tr, alpha), ytr=ytr,
        Xsame=build(Xte, C.shortcut_signs(yte, rho, "same", rng), alpha),
        Xflip=build(Xte, C.shortcut_signs(yte, rho, "flip", rng), alpha),
        Xneut=build(Xte, C.shortcut_signs(yte, rho, "neutral", rng), alpha),
        yte=yte,
        Xval_neut=build(Xva, C.shortcut_signs(yva, rho, "neutral", rng), alpha), yval=yva,
    )


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_SPLITS = None
_FRAMES: dict = {}


def _init_worker():
    global _SPLITS
    C.set_single_thread()
    _SPLITS = C.load_splits()


def _frame(kind, arg):
    key = (kind, arg)
    if key not in _FRAMES:
        _FRAMES[key] = frame_spec(kind, arg)
    return _FRAMES[key]


_SPLIT_CACHE: dict = {}


def _splits(split_seed: int):
    if split_seed == 0:
        return _SPLITS
    if split_seed not in _SPLIT_CACHE:
        _SPLIT_CACHE[split_seed] = C.load_splits(split_seed)
    return _SPLIT_CACHE[split_seed]


def run_task(task: dict) -> dict:
    T, u_full, mask, build = _frame(task["frame"], task["frame_arg"])
    data = make_data(_splits(task.get("split_seed", 0)), task["seed"], task["rho"], build,
                     alpha=task.get("alpha", C.ALPHA))
    W0 = C.base_init(task["seed"]) @ T.T
    lr = C.LR[task["method"]] * task.get("lr_mult", 1.0)
    res = C.train_run(
        data, task["method"], task["param"], task["seed"], W0, u_full, mask,
        steps=task.get("steps", C.STEPS), lr=lr,
        trainable_head=task.get("trainable_head", False), probe=task.get("probe", True),
    )
    res.update({k: v for k, v in task.items() if k not in ("method", "param", "seed", "steps")})
    return res


def tasks_E1():
    for k in K_LIST:
        for seed in SEEDS:
            for m, grid in GRID.items():
                for p in grid:
                    yield dict(exp="E1", frame="support", frame_arg=k, k=k, rho=0.95, seed=seed, method=m, param=p)


def tasks_E2():
    for kind in ("full", "shortcut", "core"):
        for q in Q_DRAWS:
            for seed in SEEDS:
                for m in ("SGD", "Adam", "AdamW", "Box"):
                    for p in GRID[m]:
                        yield dict(exp="E2", frame=kind, frame_arg=q, k=4, rho=0.95, seed=seed, method=m, param=p)


def tasks_E3():
    for k in (4, 196):
        for seed in SEEDS:
            for m, grid in NEG_GRID.items():
                for p in grid:
                    yield dict(exp="E3", frame="support", frame_arg=k, k=k, rho=0.5, seed=seed, method=m, param=p)


def tasks_E4():
    for k in (4, 196):
        for seed in SEEDS:
            for m in ("SGD", "Adam", "AdamW"):
                for p in GRID[m]:
                    yield dict(exp="E4", frame="support", frame_arg=k, k=k, rho=0.95, seed=seed, method=m, param=p,
                               trainable_head=True)


EXT_GRID = {  # extended towards stronger constraints so that BCE up to about 0.25 is bracketed
    "SGD": GRID["SGD"] + [0.15, 0.2, 0.3, 0.4],
    "AdamW": GRID["AdamW"] + [80, 100, 150],
    "Ball": GRID["Ball"] + [1.0, 0.85, 0.7],
    "Box": GRID["Box"] + [0.008, 0.006],
}
E8_CONDITIONS = [  # (split_seed, alpha, rho)
    (101, 2.5, 0.95), (202, 2.5, 0.95), (303, 2.5, 0.95),
    (0, 1.25, 0.95), (0, 5.0, 0.95),
    (0, 2.5, 0.90), (0, 2.5, 0.80),
]


def tasks_E8():
    for split_seed, alpha, rho in E8_CONDITIONS:
        for k in (4, 196):
            for seed in SEEDS[:5]:
                for m, grid in EXT_GRID.items():
                    for p in grid:
                        yield dict(exp="E8", frame="support", frame_arg=k, k=k, rho=rho, seed=seed, method=m, param=p,
                                   split_seed=split_seed, alpha=alpha, probe=False)


E9_GRID = {
    "SGDm": GRID["SGD"],
    "SignW": GRID["AdamW"] + [80, 100],
    "AdamWcos": GRID["AdamW"] + [80, 100],
}


def tasks_E9():
    for k in (4, 196):
        for seed in SEEDS:
            for m, grid in E9_GRID.items():
                for p in grid:
                    yield dict(exp="E9", frame="support", frame_arg=k, k=k, rho=0.95, seed=seed, method=m, param=p,
                               probe=False)


def tasks_E10():
    """Bracketing E1 runs around BCE 0.10 for four families at k = 4 and k = 196."""
    sys.path.insert(0, str(C.ROOT / "experiments"))
    import analysis as A

    e1 = pd.read_csv(C.RESULTS_DIR / "e1_support_sweep.csv")
    for (k, m, seed), g in e1[e1["k"].isin([4, 196]) & e1["method"].isin(["SGD", "Ball", "AdamW", "Box"])].groupby(
            ["k", "method", "seed"]):
        g = g.sort_values("param", ascending=A.STRONGER_IS_LARGER[m])
        b, p = g["train_bce"].to_numpy(), g["param"].to_numpy()
        for i in range(len(b) - 1):
            if (b[i] - A.TAU_MAIN) * (b[i + 1] - A.TAU_MAIN) <= 0 and b[i] != b[i + 1]:
                for q in (p[i], p[i + 1]):
                    yield dict(exp="E10", frame="support", frame_arg=int(k), k=int(k), rho=0.95, seed=int(seed),
                               method=m, param=float(q))
                break


def run_probe_task(task: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    T, u_full, mask, build = _frame(task["frame"], task["frame_arg"])
    data = make_data(_SPLITS, task["seed"], task["rho"], build)
    W0 = C.base_init(task["seed"]) @ T.T
    res, out = C.train_run(data, task["method"], task["param"], task["seed"], W0, u_full, mask, probe=False,
                           return_logits=True)
    W = out["W"]

    def feats(x):
        return np.maximum(x.astype(np.float64) @ W.T, 0.0)

    hv, hn, hr = feats(data["Xval_neut"]), feats(data["Xneut"]), feats(data["Xflip"])
    row = {k_: res[k_] for k_ in ("method", "param", "seed", "train_bce", "rev_acc", "neut_acc")}
    row.update({k_: v for k_, v in task.items() if k_ not in ("method", "param", "seed")})
    for scale in ("raw", "std"):
        sc = StandardScaler().fit(hv) if scale == "std" else None
        tf = (lambda h: sc.transform(h)) if sc is not None else (lambda h: h)
        for Cval in (0.01, 1.0, 100.0):
            clf = LogisticRegression(max_iter=5000, C=Cval).fit(tf(hv), data["yval"])
            row[f"probe_{scale}_C{Cval:g}_neut"] = float((clf.predict(tf(hn)) == data["yte"]).mean())
            row[f"probe_{scale}_C{Cval:g}_rev"] = float((clf.predict(tf(hr)) == data["yte"]).mean())
    return row


def tasks_E5():
    for steps, lr_mult in ((3000, 1.0), (1500, 0.5), (1500, 2.0)):
        for k in (4, 196):
            for seed in SEEDS[:5]:
                for m in ("SGD", "AdamW", "Box"):
                    for p in GRID[m]:
                        yield dict(exp="E5", frame="support", frame_arg=k, k=k, rho=0.95, seed=seed, method=m, param=p,
                                   steps=steps, lr_mult=lr_mult)


# ---------------------------------------------------------------------------
# E6: Vasudeva et al. (2025) coloured-patch replication (no regularisation)
# ---------------------------------------------------------------------------
def _vasudeva_task(task):
    C.set_single_thread()
    (Xtr_all, ytr_all), (Xte_all, yte_all) = C.load_mnist_0v12()
    seed, variant, method = task["seed"], task["variant"], task["method"]
    rng = np.random.default_rng(seed)
    if variant == "full_imbalanced":
        Xg, yg, Xt, yt = Xtr_all, ytr_all, Xte_all, yte_all
    else:
        Xg, yg, _ = C._balanced(Xtr_all, ytr_all, 6000, rng)
        Xt, yt, _ = C._balanced(Xte_all, yte_all, 1960, rng)

    def patch(X, y, mode):
        n = len(X)
        img = np.repeat(X.reshape(n, 1, 14, 14), 3, axis=1).copy()
        lab = y if mode == "same" else 1 - y
        img[:, :, :2, :2] = 0.0
        img[lab == 0, 0, :2, :2] = 1.0  # red patch for class 0
        img[lab == 1, 1, :2, :2] = 1.0  # green patch for class 1
        return torch.from_numpy(img.reshape(n, -1))

    Xtr = patch(Xg, yg, "same")
    ytr = torch.from_numpy(yg.astype(np.float32))
    Xsa, Xfl = patch(Xt, yt, "same"), patch(Xt, yt, "flip")
    yte = torch.from_numpy(yt).bool()
    d = Xtr.shape[1]
    g = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.randn((64, d), generator=g) * (1e-3 / math.sqrt(d)))
    a = (torch.randint(0, 2, (64,), generator=g).float() * 2.0 - 1.0) / 8.0
    opt = torch.optim.SGD([W], lr=0.1) if method == "SGD" else torch.optim.Adam([W], lr=1e-3)
    brng = np.random.default_rng(seed + 500)
    n = len(Xtr)
    stop = 4000
    for step in range(1, 4001):
        ids = torch.from_numpy(brng.integers(0, n, size=64))
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(F.relu(Xtr[ids] @ W.T) @ a, ytr[ids])
        loss.backward()
        opt.step()
        if step % 50 == 0:
            with torch.no_grad():
                if float(F.binary_cross_entropy_with_logits(F.relu(Xtr @ W.T) @ a, ytr)) <= 0.005:
                    stop = step
                    break
    with torch.no_grad():
        bce = float(F.binary_cross_entropy_with_logits(F.relu(Xtr @ W.T) @ a, ytr))
        ps = (F.relu(Xsa @ W.T) @ a) > 0
        pf = (F.relu(Xfl @ W.T) @ a) > 0
    return dict(exp="E6", variant=variant, seed=seed, method=method, steps=stop, train_bce=bce,
                n_train=n, n_test=len(Xt),
                same_acc=float((ps == yte).float().mean()), rev_acc=float((pf == yte).float().mean()),
                flip_rate=float((ps != pf).float().mean()))


def tasks_E6():
    for variant in ("full_imbalanced", "balanced_6000"):
        for seed in range(5):
            for method in ("SGD", "Adam"):
                yield dict(variant=variant, seed=seed, method=method)


# ---------------------------------------------------------------------------
# E7: transport identity check
# ---------------------------------------------------------------------------
def run_E7():
    C.set_single_thread()
    splits = C.load_splits()
    rows = []
    frames = [("support", 1), ("support", 196), ("shortcut", 1), ("core", 1), ("full", 1)]
    for seed in SEEDS:
        for method, p in (("SGD", 0.05), ("Ball", 2.0), ("Adam", 0.05), ("AdamW", 20.0), ("Box", 0.03)):
            T0, u0, m0, b0 = frame_spec("support", 4)
            ref, ref_out = C.train_run(make_data(splits, seed, 0.95, b0), method, p, seed, C.base_init(seed) @ T0.T,
                                       u0, m0, probe=False, return_logits=True)
            for kind, arg in frames:
                T, u, m, b = frame_spec(kind, arg)
                res, out = C.train_run(make_data(splits, seed, 0.95, b), method, p, seed, C.base_init(seed) @ T.T,
                                       u, m, probe=False, return_logits=True)
                dz = np.abs(np.concatenate([out["z_same"] - ref_out["z_same"], out["z_flip"] - ref_out["z_flip"]]))
                zscale = np.abs(np.concatenate([ref_out["z_same"], ref_out["z_flip"]])).max()
                dW = np.abs(out["W"] @ T - ref_out["W"]).max()
                n_pred_diff = int(((out["z_same"] > 0) != (ref_out["z_same"] > 0)).sum()
                                  + ((out["z_flip"] > 0) != (ref_out["z_flip"] > 0)).sum())
                rows.append(dict(exp="E7", seed=seed, method=method, param=p, frame=kind, frame_arg=arg,
                                 max_abs_dlogit=float(dz.max()), max_abs_logit=float(zscale),
                                 max_abs_dW_transported=float(dW), n_pred_diff=n_pred_diff,
                                 rev_acc_ref=ref["rev_acc"], rev_acc_frame=res["rev_acc"],
                                 train_bce_ref=ref["train_bce"], train_bce_frame=res["train_bce"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def core_geometry():
    """l1/l2 ratio of the core's discriminative direction (pixel basis and Haar-rotated)."""
    (Xtr, ytr), _, _ = C.load_splits()
    v = (Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)).astype(np.float64)
    rows = [dict(direction="core_mean_difference_pixel_basis", l1_over_l2=float(np.abs(v).sum() / np.linalg.norm(v)))]
    for q in Q_DRAWS:
        Qc = C.random_orthogonal(C.D_CORE, 9000 + q)
        w = Qc @ v
        rows.append(dict(direction=f"core_mean_difference_core_rotation_{q}", l1_over_l2=float(np.abs(w).sum() / np.linalg.norm(w))))
        Qs = C.random_orthogonal(C.D_SC, 8000 + q)
        us = Qs @ C.u_support(4)
        rows.append(dict(direction=f"shortcut_shortcut_rotation_{q}", l1_over_l2=float(np.abs(us).sum())))
        Q = C.random_orthogonal(C.D, 7000 + q)
        vf = Q @ np.concatenate([v, np.zeros(C.D_SC)])
        uf = Q @ np.concatenate([np.zeros(C.D_CORE), C.u_support(4)])
        rows.append(dict(direction=f"core_mean_difference_full_rotation_{q}", l1_over_l2=float(np.abs(vf).sum() / np.linalg.norm(vf))))
        rows.append(dict(direction=f"shortcut_full_rotation_{q}", l1_over_l2=float(np.abs(uf).sum())))
    for k in K_LIST:
        rows.append(dict(direction=f"shortcut_support_{k}", l1_over_l2=float(math.sqrt(k))))
    return pd.DataFrame(rows)


SORT = ["exp", "split_seed", "alpha", "frame", "frame_arg", "k", "rho", "steps", "lr_mult", "method", "param", "seed"]


def run_pool(tasks, fn, workers, initializer=None):
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=initializer) as pool:
        return list(pool.imap_unordered(fn, tasks, chunksize=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="E1,E2,E3,E4,E5,E6,E7,E8,E9,E10")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    todo = args.only.split(",")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.load_mnist_0v12()  # build the cache once before forking workers
    meta_path = C.RESULTS_DIR / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                platform=platform.platform(), processor=platform.processor())
    gens = {"E1": tasks_E1, "E2": tasks_E2, "E3": tasks_E3, "E4": tasks_E4, "E5": tasks_E5,
            "E8": tasks_E8, "E9": tasks_E9}
    names = {"E1": "e1_support_sweep", "E2": "e2_rotations", "E3": "e3_negative_control",
             "E4": "e4_trainable_head", "E5": "e5_sensitivity", "E8": "e8_confirmation", "E9": "e9_optimisers"}
    for e in todo:
        t0 = time.time()
        if e in gens:
            tasks = list(gens[e]())
            print(f"{e}: {len(tasks)} runs", flush=True)
            df = pd.DataFrame(run_pool(tasks, run_task, args.workers, _init_worker))
            for col in SORT:
                if col not in df:
                    df[col] = np.nan
            df = df.sort_values(SORT, na_position="first").reset_index(drop=True)
            df.to_csv(C.RESULTS_DIR / f"{names[e]}.csv", index=False)
        elif e == "E10":
            tasks = list(tasks_E10())
            print(f"E10: {len(tasks)} runs", flush=True)
            df = pd.DataFrame(run_pool(tasks, run_probe_task, args.workers, _init_worker))
            df = df.sort_values(["k", "method", "seed", "param"]).reset_index(drop=True)
            df.to_csv(C.RESULTS_DIR / "e10_probe_sensitivity.csv", index=False)
        elif e == "E6":
            tasks = list(tasks_E6())
            print(f"E6: {len(tasks)} runs", flush=True)
            df = pd.DataFrame(run_pool(tasks, _vasudeva_task, min(args.workers, len(tasks))))
            df = df.sort_values(["variant", "method", "seed"]).reset_index(drop=True)
            df.to_csv(C.RESULTS_DIR / "e6_vasudeva_replication.csv", index=False)
        elif e == "E7":
            print("E7: transport identity check", flush=True)
            df = run_E7()
            df.to_csv(C.RESULTS_DIR / "e7_transport_identity.csv", index=False)
            core_geometry().to_csv(C.RESULTS_DIR / "core_geometry.csv", index=False)
        else:
            raise ValueError(e)
        meta[f"{e}_seconds"] = round(time.time() - t0, 1)
        meta[f"{e}_rows"] = int(len(df))
        print(f"{e} done in {time.time() - t0:.1f}s", flush=True)
        meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
