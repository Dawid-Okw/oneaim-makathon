#!/usr/bin/env python3
"""Copies a run from results/ (ignored by git) into benchmarks/ (committed), so the
team can use it without rerunning the model.

    python scripts/export_benchmark.py trec_2021_medgemma-26b_v0 --cohort trec_2021

Writes benchmarks/<run>/: config.json, predictions.jsonl.gz (every model answer),
rankings.json and metrics.json, with scores for the whole cohort, the dev set
(first --dev-patients patients, the same ones `--patients N` picks) and a random
ranking for reference. No model is called. Works on unfinished runs too: missing
pairs are ranked last and counted in metrics.json.

To continue or re-score an exported run on another machine, see HANDOVER.md.
"""

import argparse
import gzip
import json
import random
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run_experiment import load_predictions  # noqa: E402
from trialgpt.data import load_cohort, load_labels  # noqa: E402
from trialgpt.evaluation import evaluate_patient, mean_metrics  # noqa: E402
from trialgpt.scoring import trial_score  # noqa: E402


def rank(patients, predictions):
    """Same order as run_experiment.py: by score, missing pairs last."""
    rankings = {}
    for p in patients:
        pid = p["patient_id"]
        scores = {
            t["NCTID"]: trial_score(predictions[pid, t["NCTID"]])
            if (pid, t["NCTID"]) in predictions else None
            for t in p["trials"]
        }
        rankings[pid] = sorted(scores, key=lambda t: float("inf") if scores[t] is None else -scores[t])
        rankings[pid] = [{"trial_id": t, "score": scores[t]} for t in rankings[pid]]
    return rankings


def score(patients, rankings, labels):
    per = {p["patient_id"]: evaluate_patient(
        [r["trial_id"] for r in rankings[p["patient_id"]]], labels[p["patient_id"]])
        for p in patients}
    return {"patients": len(patients), "metrics": mean_metrics(list(per.values())), "per_patient": per}


def random_baseline(patients, labels, repeats=20):
    runs = []
    for seed in range(repeats):
        rnd = random.Random(seed)
        per = []
        for p in patients:
            ids = [t["NCTID"] for t in p["trials"]]
            rnd.shuffle(ids)
            per.append(evaluate_patient(ids, labels[p["patient_id"]]))
        runs.append(mean_metrics(per))
    return {k: statistics.mean(r[k] for r in runs) for k in runs[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder name in results/")
    ap.add_argument("--cohort", required=True, choices=["sigir", "trec_2021"])
    ap.add_argument("--dev-patients", type=int, default=20)
    args = ap.parse_args()

    src, dst = ROOT / "results" / args.run, ROOT / "benchmarks" / args.run
    predictions = load_predictions(src / "predictions.jsonl")
    patients = load_cohort(args.cohort)
    dev = load_cohort(args.cohort, args.dev_patients)
    labels = load_labels(args.cohort)
    keys = {(p["patient_id"], t["NCTID"]) for p in patients for t in p["trials"]}
    rankings = rank(patients, predictions)

    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "config.json", dst / "config.json")
    with open(src / "predictions.jsonl", "rb") as f, gzip.open(dst / "predictions.jsonl.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    (dst / "rankings.json").write_text(json.dumps(rankings, indent=1), encoding="utf-8")
    metrics = {
        "run": args.run,
        "cohort": args.cohort,
        "pairs_total": len(keys),
        "pairs_done": len(keys & predictions.keys()),
        "note": "pairs without an answer (not done or failed) are ranked last",
        "full": score(patients, rankings, labels),
        f"dev_{args.dev_patients}_patients": score(dev, rankings, labels),
        "random_ranking": {"full": random_baseline(patients, labels), "dev": random_baseline(dev, labels)},
    }
    (dst / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"{args.run}: {metrics['pairs_done']}/{metrics['pairs_total']} pairs answered")
    for name in ("full", f"dev_{args.dev_patients}_patients"):
        m = metrics[name]["metrics"]
        print(f"  {name:18}" + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    for name, m in metrics["random_ranking"].items():
        print(f"  random ({name}){'':7}" + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    print(f"Saved in {dst}")


if __name__ == "__main__":
    main()
