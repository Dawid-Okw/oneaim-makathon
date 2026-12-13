#!/usr/bin/env python3
"""Step 2: can the vectors tell irrelevant trials (label 0) from relevant ones (1, 2)?

    python prefilter/evaluate.py

Cross-validation over patients: no patient is ever in both training and test. The
cutoff is also picked without the test patients. It aims to keep --recall of the
eligible trials (label 2), and the table shows what that costs on unseen patients.
"kept at -30%" ignores the cutoff: the eligible trials left if each patient loses their
lowest-scoring 30%.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from trialgpt.data import DEV_COHORTS, load_cohort, load_labels

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def roc_auc(positive, score):
    """Chance that a random positive scores above a random negative. Ties count half."""
    _, inverse, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = positive.sum()
    return (rank[positive].sum() - n * (n + 1) / 2) / (n * (len(score) - n))


def group_folds(groups, k):
    """(train, test) positions; a group is never split. Biggest groups are placed first."""
    names, inverse, count = np.unique(groups, return_inverse=True, return_counts=True)
    fold, size = np.zeros(len(names), int), np.zeros(k)
    for g in np.argsort(-count, kind="stable"):
        fold[g] = size.argmin()
        size[fold[g]] += count[g]
    for i in range(k):
        test = fold[inverse] == i
        yield np.flatnonzero(~test), np.flatnonzero(test)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load_pairs() -> dict:
    """One row per patient-trial pair of the development cohorts."""
    rows = {k: [] for k in ("u", "v", "sim", "label", "patient", "cohort")}
    for cohort in DEV_COHORTS:
        z = np.load(HERE / "cache" / f"{cohort}.npz")
        labels = load_labels(cohort)
        pi = {p: i for i, p in enumerate(z["patient_ids"])}
        ti = {t: i for i, t in enumerate(z["trial_ids"])}
        U, V, S, owner = unit(z["patients"]), unit(z["trials"]), unit(z["sentences"]), z["sentence_patient"]
        for p in load_cohort(cohort):
            pid, i = p["patient_id"], pi[p["patient_id"]]
            v = V[[ti[t["NCTID"]] for t in p["trials"]]]
            by_sentence = v @ S[owner == i].T
            sim = np.c_[v @ U[i], by_sentence.max(1), by_sentence.mean(1)]
            # A patient's candidates are all known up front, so compare within the patient.
            z_sim = (sim - sim.mean(0)) / (sim.std(0) + 1e-6)
            rows["u"].append(np.repeat(U[[i]], len(v), 0))
            rows["v"].append(v)
            rows["sim"].append(np.c_[sim, z_sim])
            rows["label"].append([labels[pid][t["NCTID"]] for t in p["trials"]])
            rows["patient"].append([pid] * len(v))
            rows["cohort"].append([cohort] * len(v))
    return {k: np.concatenate(v) for k, v in rows.items()}


def patient_weights(patient):
    """Every patient counts the same, however many candidates they have."""
    _, inverse, count = np.unique(patient, return_inverse=True, return_counts=True)
    return (1 / count[inverse]) * len(patient) / len(count)


def logistic(X, y, w, X_test, C):
    """L2-regularised logistic regression; a smaller C means stronger regularisation."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=DEVICE)
    X, y, w, X_test = t((X - mu) / sd), t(y), t(w), t((X_test - mu) / sd)
    beta = torch.zeros(X.shape[1], dtype=torch.float64, device=DEVICE, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([beta, bias], max_iter=500, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        fit = torch.nn.functional.binary_cross_entropy_with_logits(X @ beta + bias, y, weight=w)
        total = fit + beta @ beta / (2 * C * len(y))
        total.backward()
        return total

    opt.step(loss)
    return torch.sigmoid(X_test @ beta + bias).detach().cpu().numpy()


def mlp(X, y, w, X_test, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    X, y, w, X_test = t((X - mu) / sd), t(y), t(w), t((X_test - mu) / sd)
    net = torch.nn.Sequential(
        torch.nn.Dropout(0.3), torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(),
        torch.nn.Dropout(0.5), torch.nn.Linear(64, 1),
    ).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(8):
        for b in torch.randperm(len(X), device=DEVICE).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[b])[:, 0], y[b], weight=w[b])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.inference_mode():
        return torch.sigmoid(net(X_test)[:, 0]).cpu().numpy()


def make_methods(d):
    """name -> function(train rows, test rows) -> scores of the test rows"""
    y, w = (d["label"] > 0).astype(int), patient_weights(d["patient"])
    pair = np.c_[d["u"] * d["v"], np.abs(d["u"] - d["v"]), d["sim"]].astype(np.float32)
    return {
        "random": lambda tr, te: np.random.default_rng(0).random(len(te)),
        "cosine, whole note": lambda tr, te: d["sim"][te, 3],
        "cosine, best sentence": lambda tr, te: d["sim"][te, 4],
        "similarities + logistic": lambda tr, te: logistic(d["sim"][tr], y[tr], w[tr], d["sim"][te], 1),
        "pair vector + logistic": lambda tr, te: logistic(pair[tr], y[tr], w[tr], pair[te], 1e-4),
        "pair vector + MLP": lambda tr, te: mlp(pair[tr], y[tr], w[tr], pair[te]),
        # Never sees the patient. If this does well, the labels leak through the trial alone.
        "control: trial only": lambda tr, te: logistic(d["v"][tr], y[tr], w[tr], d["v"][te], 1e-4),
    }


def out_of_fold(fn, rows, groups, folds):
    s = np.zeros(len(rows))
    for a, b in group_folds(groups[rows], folds):
        s[b] = fn(rows[a], rows[b])
    return s


def pick_cutoff(score, label, patient, recall):
    """Highest cutoff that still keeps `recall` of the eligible trials, averaged over patients."""
    eligible = label == 2
    w = patient_weights(patient[eligible])
    order = np.argsort(score[eligible])
    lost = np.cumsum(w[order]) / w.sum()
    return score[eligible][order][np.searchsorted(lost, 1 - recall, side="right")]


def per_patient(fn, d, rows):
    values = []
    for p in np.unique(d["patient"][rows]):
        v = fn(np.flatnonzero(d["patient"][rows] == p))
        if v is not None:
            values.append(v)
    return float(np.mean(values))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recall", type=float, default=0.95, help="share of eligible trials to keep (default: %(default)s)")
    args = ap.parse_args()
    d = load_pairs()
    label, patient = d["label"], d["patient"]

    print(f"{'':26}{'cohort':11}{'AUC 0 vs 1+2':>13}{'AUC 1 vs 2':>12}{'dropped':>9}{'eligible kept':>15}{'label 1 kept':>14}{'kept at -30%':>14}")
    for name, fn in make_methods(d).items():
        score, keep = np.zeros(len(label)), np.zeros(len(label), bool)
        for tr, te in group_folds(patient, 5):
            inner = out_of_fold(fn, tr, patient, 4)
            cutoff = pick_cutoff(inner, label[tr], patient[tr], args.recall)
            score[te] = fn(tr, te)
            keep[te] = score[te] >= cutoff
        for cohort in DEV_COHORTS:
            rows = np.flatnonzero(d["cohort"] == cohort)
            l, s, k = label[rows], score[rows], keep[rows]
            auc = per_patient(lambda i: roc_auc(l[i] > 0, s[i]) if 0 < (l[i] > 0).sum() < len(i) else None, d, rows)

            def eligible_auc(i):
                i = i[l[i] > 0]
                return roc_auc(l[i] == 2, s[i]) if len(set(l[i])) == 2 else None

            def fixed_drop(i):
                """Eligible trials kept when every patient loses their lowest 30%."""
                kept_rows = i[np.argsort(-s[i], kind="stable")[: int(np.ceil(0.7 * len(i)))]]
                return (l[kept_rows] == 2).sum() / (l[i] == 2).sum() if (l[i] == 2).any() else None

            kept = lambda c: per_patient(lambda i: k[i][l[i] == c].mean() if (l[i] == c).any() else None, d, rows)
            print(f"{name:26}{cohort:11}{auc:13.3f}{per_patient(eligible_auc, d, rows):12.3f}{1 - k.mean():9.1%}{kept(2):15.1%}{kept(1):14.1%}{per_patient(fixed_drop, d, rows):14.1%}")


if __name__ == "__main__":
    main()
