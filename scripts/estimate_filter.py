#!/usr/bin/env python3
"""Estimates how `--filter embeddings` would change the LoRA result, without a GPU.

    python scripts/estimate_filter.py

The LoRA only scored the best 75 trials of the word filter. Trials that the new filter adds
get a simulated score: a regression on their saved full-check answers and their label,
plus a random error as large as the LoRA's real ones. Labels are used, so this is an
estimate for planning and never a result. The check hides real LoRA scores, simulates
them in the same way, and shows how far that is off.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trialgpt.evaluation import evaluate_patient  # noqa: E402
from trialgpt.prefilter import EmbeddingPrefilter  # noqa: E402
from trialgpt.ranker import CRITERIA, FOLDS, SCORES, TOP, Dataset, features  # noqa: E402
from trialgpt.scoring import trial_score  # noqa: E402

RUNS = {"16-bit": "trec_2021_medgemma-26b_lora_v1", "4-bit": "trec_2021_medgemma-26b_lora_v1_4bit"}


def lora_scores(run: str) -> dict:
    out = {}
    for k in range(FOLDS):
        for x in json.loads((ROOT / "results" / run / f"fold{k}_lora.json").read_text(encoding="utf-8")):
            out[x["patient_id"], x["trial_id"]] = x["p"][1] + 2 * x["p"][2]
    return out


class Simulator:
    """Draws LoRA scores for pairs without one, learned from the pairs in known."""

    def __init__(self, d: Dataset, known: dict):
        self.d, self.known = d, known
        pairs = list(known)
        X, y = np.array([self.row(p) for p in pairs]), np.array([known[p] for p in pairs])
        label = np.array([d.labels[p[0]][p[1]] for p in pairs])
        error, self.model, self.errors = np.zeros(len(y)), {}, {}
        for c in (0, 1, 2):
            i = label == c
            self.model[c] = make_pipeline(StandardScaler(), Ridge(10.0)).fit(X[i], y[i])
            error[i] = y[i] - self.model[c].predict(X[i])
        # Some patients get higher scores than others overall: keep that per patient.
        patient = np.array([p[0] for p in pairs])
        self.shift = {pid: error[patient == pid].sum() / ((patient == pid).sum() + 5) for pid in d.labels}
        error -= np.array([self.shift[pid] for pid in patient])
        self.errors = {c: error[label == c] for c in (0, 1, 2)}

    def row(self, pair) -> list:
        answer = self.d.answers[pair]
        f = features(answer, 0)
        return [f[n] for n in CRITERIA + SCORES] + [trial_score(answer)]

    def prepare(self, pairs: list) -> tuple:
        label = np.array([self.d.labels[p[0]][p[1]] for p in pairs])
        mean = [self.model[c].predict([self.row(p)])[0] + self.shift[p[0]] for p, c in zip(pairs, label)]
        return pairs, label, np.array(mean)

    def draw(self, prepared: tuple, rng) -> dict:
        pairs, label, mean = prepared
        noise = np.array([rng.choice(self.errors[c]) for c in label])
        return dict(zip(pairs, np.clip(mean + noise, 0, 2)))


def evaluate(d: Dataset, order: dict, scores: dict) -> np.ndarray:
    """One row per patient: NDCG@10, P@10 (label 2), P@10 (label 1 or 2)."""
    rows = []
    for pid, ids in order.items():
        top = sorted(ids[:TOP], key=lambda t: -scores.get((pid, t), -1))
        rows.append(list(evaluate_patient(top + ids[TOP:], d.labels[pid]).values()))
    return np.array(rows)


def simulate(d, order, known, missing, draws, seed=0) -> np.ndarray:
    """(draws, patients, metrics)"""
    s, rng = Simulator(d, known), np.random.default_rng(seed)
    prepared = s.prepare(missing)
    return np.array([evaluate(d, order, known | s.draw(prepared, rng)) for _ in range(draws)])


def line(name, rows, base=None):
    m = rows.mean(0)
    text = f"  {name:44}{m[0]:.3f}   {m[1]:.3f}   {m[2]:.3f}"
    if base is not None:
        x = rows[:, 0] - base[:, 0]
        text += f"   {x.mean():+.3f} (SE {x.std(ddof=1) / len(x) ** 0.5:.3f})"
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    d = Dataset()
    file = ROOT / "prefilter" / "cache" / "trec_2021_short.npz"
    sorter = EmbeddingPrefilter(d.patients, EmbeddingPrefilter.load_vectors(file))
    conditions = json.loads((ROOT / "results" / "trec_2021_medgemma-26b_conditions.json").read_text(encoding="utf-8"))
    new = {p["patient_id"]: [t["NCTID"] for t in sorter.order(p, conditions[p["patient_id"]])] for p in d.patients}

    label = lambda pairs: [sum(d.labels[p][t] == c for p, t in pairs) for c in (2, 1, 0)]
    a = {(p, t) for p, ids in d.order.items() for t in ids[:TOP]}
    b = {(p, t) for p, ids in new.items() for t in ids[:TOP]}
    for name, pairs in (("words", a), ("embeddings", b), ("in both", a & b), ("removed", a - b), ("added", b - a)):
        print(f"{name:12}{len(pairs):6} trials   eligible/excluded/irrelevant {label(pairs)}")
    fixed = {pair: trial_score(x) for pair, x in d.answers.items()}
    header = f"  {'':44}NDCG10  P10(2)  P10(1,2)  change in NDCG@10"
    print("\nFixed formula, no LoRA (real answers, not simulated)\n" + header)
    base = evaluate(d, d.order, fixed)
    line("words", base)
    line("embeddings", evaluate(d, new, fixed), base)

    for name, run in RUNS.items():
        scores = lora_scores(run)
        base = evaluate(d, d.order, scores)
        missing = sorted(p for p in b - a if p in d.answers)
        print(f"\nLoRA, {name}\n" + header)
        line("words (real)", base)
        line("embeddings, added trials never in the top 10", evaluate(d, new, scores), base)
        runs = simulate(d, new, scores, missing, args.draws)
        line("embeddings, added trials simulated", runs.mean(0), base)
        low, high = np.percentile(runs[:, :, 0].mean(1), [5, 95])
        print(f"  spread over {args.draws} simulations (5-95%): {low:.3f} to {high:.3f}")

        print("  Check: hide as many real scores as there are added trials, and simulate them")
        rng = np.random.default_rng(1)
        count = {pid: sum(p == pid for p, _ in missing) for pid in d.order}
        checks = {
            "lowest places of the filter": lambda pid, ids: ids[TOP - count[pid]:],
            "random places": lambda pid, ids: list(rng.permutation(ids)[: count[pid]]),
        }
        for how, pick in checks.items():
            hidden = {(pid, str(t)) for pid, ids in d.order.items() for t in pick(pid, ids[:TOP])} & set(scores)
            known = {k: v for k, v in scores.items() if k not in hidden}
            line(how, simulate(d, d.order, known, sorted(hidden), max(20, args.draws // 4)).mean(0), base)


if __name__ == "__main__":
    main()
