#!/usr/bin/env python3
"""Where does a run go wrong? Compares saved answers with the human labels.

    python scripts/error_breakdown.py trec_2021_medgemma-26b_v0 --cohort trec_2021

Reads results/<run>/predictions.jsonl, or benchmarks/<run>/predictions.jsonl.gz if
the run is not in results/. Uses only patients whose pairs are all answered. No
model is called. Prints:

1. NDCG@10 when ranking by each part of the score alone, and how well each part
   separates the labels (AUC: 0.5 = no better than chance, 1 = perfect).
2. How often the model penalised trials of each label: an inclusion criterion
   "not included" or an exclusion criterion "excluded". On eligible trials
   (label 2) such penalties are almost always model errors; on excluded trials
   (label 1) a missing "excluded" is a missed exclusion.
3. How often the model answered "not enough information".
"""

import argparse
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trialgpt.data import load_cohort, load_labels  # noqa: E402
from trialgpt.evaluation import evaluate_patient, mean_metrics  # noqa: E402
from trialgpt.scoring import aggregation_score, matching_score, trial_score  # noqa: E402

PARTS = {
    "total (v0)": trial_score,
    "counting only": lambda p: matching_score(p["matching"]),
    "R/E only": lambda p: aggregation_score(p["aggregation"]),
    "R only": lambda p: float(p["aggregation"]["relevance_score_R"]),
    "E only": lambda p: float(p["aggregation"]["eligibility_score_E"]),
}


def load(run: str) -> dict:
    path = ROOT / "results" / run / "predictions.jsonl"
    opener = open
    if not path.exists():
        path, opener = ROOT / "benchmarks" / run / "predictions.jsonl.gz", gzip.open
    predictions = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue
            predictions[p["patient_id"], p["trial_id"]] = p
    return predictions


def auc(pos: list, neg: list) -> float:
    rnd = random.Random(0)
    pos, neg = rnd.sample(pos, min(len(pos), 1500)), rnd.sample(neg, min(len(neg), 1500))
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--cohort", required=True, choices=["sigir", "trec_2021"])
    args = ap.parse_args()

    predictions, labels = load(args.run), load_labels(args.cohort)
    patients = [p for p in load_cohort(args.cohort)
                if all((p["patient_id"], t["NCTID"]) in predictions for t in p["trials"])]
    print(f"{len(patients)} complete patients, {sum(len(p['trials']) for p in patients)} pairs\n")

    print("1. Ranking by each part of the score")
    print(f"{'score':16}{'NDCG@10':>9}{'2 vs 0':>9}{'2 vs 1':>9}{'1 vs 0':>9}")
    for name, f in PARTS.items():
        per, by_label = [], defaultdict(list)
        for p in patients:
            pid = p["patient_id"]
            s = {t["NCTID"]: f(predictions[pid, t["NCTID"]]) for t in p["trials"]}
            per.append(evaluate_patient(sorted(s, key=lambda t: -s[t]), labels[pid]))
            for t, v in s.items():
                by_label[labels[pid][t]].append(v)
        print(f"{name:16}{mean_metrics(per)['NDCG@10']:9.3f}"
              f"{auc(by_label[2], by_label[0]):9.3f}{auc(by_label[2], by_label[1]):9.3f}"
              f"{auc(by_label[1], by_label[0]):9.3f}")

    print("\n2-3. What the model said, by the human label of the trial")
    count, pairs = {k: Counter() for k in (0, 1, 2)}, Counter()
    for p in patients:
        pid = p["patient_id"]
        for t in p["trials"]:
            m, lab = predictions[pid, t["NCTID"]]["matching"], labels[pid][t["NCTID"]]
            inc = [a[2] for a in m["inclusion"].values()]
            exc = [a[2] for a in m["exclusion"].values()]
            pairs[lab] += 1
            c = count[lab]
            c["any inclusion 'not included'"] += "not included" in inc
            c["any exclusion 'excluded'"] += "excluded" in exc
            c["no penalty"] += "not included" not in inc and "excluded" not in exc
            c["inc"] += len(inc)
            c["exc"] += len(exc)
            c["inc nei"] += inc.count("not enough information")
            c["exc nei"] += exc.count("not enough information")
    print(f"{'':34}{'label 2':>10}{'label 1':>10}{'label 0':>10}")
    for k in ("any inclusion 'not included'", "any exclusion 'excluded'", "no penalty"):
        print(f"{k:34}" + "".join(f"{count[l][k] / pairs[l]:10.0%}" for l in (2, 1, 0)))
    for k, total, label in (("inc nei", "inc", "inclusion: not enough info"),
                            ("exc nei", "exc", "exclusion: not enough info")):
        print(f"{label:34}" + "".join(f"{count[l][k] / max(count[l][total], 1):10.0%}" for l in (2, 1, 0)))
    print(f"{'pairs':34}" + "".join(f"{pairs[l]:10}" for l in (2, 1, 0)))


if __name__ == "__main__":
    main()
