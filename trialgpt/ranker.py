"""Learned ranking on saved model answers: the pairs, the features, and every variant.

Calls no model. Patients are split into 5 folds. Whatever is learned (the weights here,
the LoRA adapters in modal_lora.py) scores a patient only with a version that was
trained on the other folds.
"""

import gzip
import json
import math
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trialgpt.data import load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.prefilter import EmbeddingPrefilter, Prefilter
from trialgpt.scoring import trial_score

ROOT = Path(__file__).resolve().parent.parent
COHORT = "trec_2021"
ANSWERS = ROOT / "benchmarks" / "trec_2021_medgemma-26b_v0" / "predictions.jsonl.gz"
CONDITIONS = ROOT / "results" / "trec_2021_medgemma-26b_conditions.json"
VECTORS = ROOT / "prefilter" / "cache" / "trec_2021_short.npz"  # from prefilter/embed_short.py
TOP = 75
FOLDS = 5

CRITERIA = ["inc_met", "inc_failed_any", "inc_failed", "inc_unknown", "exc_hit_any", "exc_hit", "exc_unknown"]
SCORES = ["R", "E"]
FILTER = ["filter"]


def load_answers(path: Path = ANSWERS) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {(p["patient_id"], p["trial_id"]): p for p in map(json.loads, f)}


def assign_folds(patient_ids: list) -> dict:
    """{patient_id: fold}. Depends only on the ids, so it is the same everywhere."""
    ids = sorted(patient_ids)
    random.Random(0).shuffle(ids)
    return {pid: i % FOLDS for i, pid in enumerate(ids)}


def features(answer: dict, place: int) -> dict:
    inc = [a[2] for a in answer["matching"]["inclusion"].values()]
    exc = [a[2] for a in answer["matching"]["exclusion"].values()]
    applicable = [x for x in inc if x != "not applicable"]
    r = min(max(float(answer["aggregation"]["relevance_score_R"]), 0), 100)
    e = min(max(float(answer["aggregation"]["eligibility_score_E"]), -r), r)
    return {
        "inc_met": inc.count("included") / len(applicable) if applicable else 0.0,
        "inc_failed_any": float("not included" in inc),
        "inc_failed": math.log1p(inc.count("not included")),
        "inc_unknown": inc.count("not enough information") / len(inc) if inc else 0.0,
        "exc_hit_any": float("excluded" in exc),
        "exc_hit": math.log1p(exc.count("excluded")),
        "exc_unknown": exc.count("not enough information") / len(exc) if exc else 0.0,
        "R": r / 100,
        "E": e / 100,
        "filter": 1 - place / TOP,
    }


class Dataset:
    """patients: the cohort. order: every trial id, best first by the filter.
    pairs: the TOP trials per patient that have an answer, one dict each.
    filter: "words" (all results so far) or "embeddings" (the final system)."""

    def __init__(self, filter: str = "words"):
        self.patients = load_cohort(COHORT)
        self.labels = load_labels(COHORT)
        self.answers = load_answers()
        self.folds = assign_folds([p["patient_id"] for p in self.patients])
        conditions = json.loads(CONDITIONS.read_text(encoding="utf-8"))
        if filter == "embeddings":
            sorter = EmbeddingPrefilter(self.patients, EmbeddingPrefilter.load_vectors(VECTORS))
        else:
            sorter = Prefilter(self.patients)
        self.order, self.pairs = {}, []
        for p in self.patients:
            pid = p["patient_id"]
            trials = sorter.order(p, conditions[pid])
            self.order[pid] = [t["NCTID"] for t in trials]
            for place, t in enumerate(trials[:TOP]):
                answer = self.answers.get((pid, t["NCTID"]))
                if answer:
                    self.pairs.append({
                        "patient_id": pid, "trial_id": t["NCTID"], "place": place,
                        "fold": self.folds[pid], "label": self.labels[pid][t["NCTID"]],
                        "fixed": trial_score(answer), **features(answer, place),
                    })
        self.fold = np.array([x["fold"] for x in self.pairs])
        self.label = np.array([x["label"] for x in self.pairs])

    def column(self, name: str) -> np.ndarray:
        return np.array([x[name] for x in self.pairs], dtype=float)

    def rank(self, scores) -> dict:
        """{patient_id: trial ids}: checked trials by score (ties: filter order), then
        failed ones, then the trials the filter left out. The same for every variant."""
        score = {(x["patient_id"], x["trial_id"]): float(s) for x, s in zip(self.pairs, scores)}
        out = {}
        for pid, ids in self.order.items():
            top = sorted(ids[:TOP], key=lambda t: -score.get((pid, t), -math.inf))
            out[pid] = top + ids[TOP:]
        return out

    def baseline_ranking(self) -> dict:
        """v0: all trials checked, fixed formula, no filter."""
        out = {}
        for p in self.patients:
            pid, ids = p["patient_id"], [t["NCTID"] for t in p["trials"]]
            out[pid] = sorted(ids, key=lambda t: -trial_score(self.answers[pid, t]) if (pid, t) in self.answers else math.inf)
        return out


def expected_label(p: np.ndarray) -> np.ndarray:
    """One score from the chances of labels 0, 1 and 2."""
    return p[:, 1] + 2 * p[:, 2]


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def learned(d: Dataset, names: list, extra=None) -> tuple:
    """Out-of-fold scores of a small logistic regression, and its weights per fold."""
    X = np.column_stack([d.column(n) for n in names] + ([extra] if extra is not None else []))
    scores, weights = np.zeros(len(X)), []
    for k in range(FOLDS):
        train, test = d.fold != k, d.fold == k
        m = new_model().fit(X[train], d.label[train])
        scores[test] = expected_label(m.predict_proba(X[test]))
        weights.append(m[-1].coef_.tolist())
    return scores, weights


def within_patient(d: Dataset, scores: np.ndarray) -> np.ndarray:
    """Mean 0 and spread 1 for every patient, so that two scores can be averaged."""
    out = np.zeros(len(scores))
    pids = np.array([x["patient_id"] for x in d.pairs])
    for pid in np.unique(pids):
        i = pids == pid
        out[i] = (scores[i] - scores[i].mean()) / (scores[i].std() + 1e-9)
    return out


def variants(d: Dataset, lora=None, untrained=None) -> tuple:
    """({name: scores}, {name: weights}). lora and untrained: chances of the labels 0, 1
    and 2, one row per pair of d.pairs."""
    scores, weights = {"Best 75, fixed formula": d.column("fixed")}, {}

    def add(name, names, extra=None):
        scores[name], weights[name] = learned(d, names, extra)

    add("Step 5", CRITERIA + SCORES + FILTER)
    add("Step 5 without filter score", CRITERIA + SCORES)
    add("Step 5 without R and E (2 calls)", CRITERIA + FILTER)
    if untrained is not None:
        scores["One-token score, not trained"] = expected_label(untrained)
    if lora is not None:
        s = expected_label(lora)
        scores["LoRA"] = s
        average = lambda name: within_patient(d, s) + within_patient(d, scores[name])
        scores["LoRA + Step 5 (average)"] = average("Step 5")
        scores["LoRA + Step 5 without R and E (average)"] = average("Step 5 without R and E (2 calls)")
        add("LoRA + Step 5 (learned)", CRITERIA + SCORES + FILTER, s)
    return scores, weights


def report(d: Dataset, lora=None, untrained=None) -> dict:
    scores, weights = variants(d, lora, untrained)
    rankings = {"Baseline, all trials": d.baseline_ranking()}
    rankings |= {name: d.rank(s) for name, s in scores.items()}
    rows = {}
    for name, ranking in rankings.items():
        per = {pid: evaluate_patient(ranking[pid], d.labels[pid]) for pid in ranking}
        rows[name] = {"metrics": mean_metrics(list(per.values())), "per_patient": per}
    return {"variants": rows, "weights": weights, "scores": {k: list(map(float, v)) for k, v in scores.items()}, "rankings": rankings}


def difference(result: dict, name: str, base: str) -> tuple:
    """Mean gain in NDCG@10 per patient, its standard error, patients better, worse."""
    a, b = (result["variants"][n]["per_patient"] for n in (name, base))
    x = np.array([a[p]["NDCG@10"] - b[p]["NDCG@10"] for p in a])
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x)), int((x > 1e-9).sum()), int((x < -1e-9).sum())


def table(result: dict) -> str:
    lines = [
        "| Variant | NDCG@10 | vs baseline (SE) | vs best 75, fixed (SE) | better / worse than fixed | P@10 (label 2) | P@10 (1 or 2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in result["variants"].items():
        m = row["metrics"]
        gain = {}
        for base in ("Baseline, all trials", "Best 75, fixed formula"):
            mean, se, up, down = difference(result, name, base)
            gain[base] = "–" if name == base else f"{mean:+.3f} ({se:.3f})"
        lines.append(
            f"| {name} | {m['NDCG@10']:.3f} | {gain['Baseline, all trials']} | {gain['Best 75, fixed formula']} "
            f"| {up} / {down} | {m['P@10 (label 2)']:.3f} | {m['P@10 (label 1 or 2)']:.3f} |"
        )
    return "\n".join(lines)
