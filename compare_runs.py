#!/usr/bin/env python3
"""Compare saved runs on the patients and trials they have in common.

    python compare_runs.py sigir_qwen3.5-2b sigir_qwen3.5-2b_short

The first run is the baseline. No model is called, and every run is scored with the
current formula in trialgpt/scoring.py.
"""

import argparse
import json
import sys
from pathlib import Path

from run_experiment import ROOT, load_predictions
from trialgpt.data import load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.scoring import trial_score


def load_run(name: str) -> dict:
    folder = ROOT / "results" / Path(name).name
    if not (folder / "rankings.json").exists():
        sys.exit(f"No finished run in {folder}")
    read = lambda file: json.loads((folder / file).read_text(encoding="utf-8"))
    rankings = read("rankings.json")
    return {
        "name": folder.name,
        "config": read("config.json"),
        # The trials each patient was ranked on, including those that failed.
        "trials": {p: {t["trial_id"] for t in ranked} for p, ranked in rankings.items()},
        "skipped": {(p, t["trial_id"]) for p, ranked in rankings.items() for t in ranked if t.get("skipped")},
        # Breaks ties, and orders the trials the prefilter skipped.
        "place": {(p, t["trial_id"]): t.get("prefilter_place", 0) for p, ranked in rankings.items() for t in ranked},
        "predictions": load_predictions(folder / "predictions.jsonl"),
    }


def criterion_labels(run: dict, pairs: list) -> dict:
    return {
        (pair, kind, number): answer[2]
        for pair in pairs if pair in run["predictions"]
        for kind, answers in run["predictions"][pair]["matching"].items()
        for number, answer in answers.items()
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("runs", nargs="+", help="folder names in results/, baseline first")
    args = ap.parse_args()
    if len(args.runs) < 2:
        ap.error("give at least two runs")
    runs = [load_run(name) for name in args.runs]
    cohorts = {r["config"]["cohort"] for r in runs}
    if len(cohorts) > 1:
        sys.exit(f"These runs use different cohorts: {', '.join(sorted(cohorts))}")
    cohort = cohorts.pop()

    # Only patients that every run ranked, on the trials that every run ranked.
    labels = load_labels(cohort)
    common = {}
    for patient in load_cohort(cohort):
        pid = patient["patient_id"]
        if all(pid in r["trials"] for r in runs):
            shared = set.intersection(*(r["trials"][pid] for r in runs))
            common[pid] = [t["NCTID"] for t in patient["trials"] if t["NCTID"] in shared]
    common = {pid: trials for pid, trials in common.items() if trials}
    if not common:
        sys.exit("These runs have no patients and trials in common.")
    pairs = [(pid, t) for pid, trials in common.items() for t in trials]

    for run in runs:
        done, skipped = run["predictions"], run["skipped"]
        for pair in skipped:
            done.pop(pair, None)
        run["per_patient"] = {}
        for pid, trials in common.items():
            order = sorted(
                trials,
                key=lambda t: (
                    -trial_score(done[pid, t]) if (pid, t) in done else float("inf"),
                    (pid, t) in skipped,
                    run["place"][pid, t],
                ),
            )
            run["per_patient"][pid] = evaluate_patient(order, labels[pid])
        run["metrics"] = mean_metrics(list(run["per_patient"].values()))

    print(f"{cohort}: {len(common)} patients and {len(pairs)} pairs in common\n")
    for i, run in enumerate(runs, 1):
        config = run["config"]
        print(f"[{i}] {run['name']}  (model {config['model']}, prompt {config.get('prompt', '?')})")

    def row(name, values):
        print(f"{name:<24}" + "".join(f"{v:>10}" for v in values))

    print()
    row("", [f"[{i}]" for i in range(1, len(runs) + 1)])
    for metric in runs[0]["metrics"]:
        row(metric, [f"{r['metrics'][metric]:.4f}" for r in runs])
    row("checked pairs", [sum(p in r["predictions"] for p in pairs) for r in runs])
    row("failed pairs", [sum(p not in r["predictions"] and p not in r["skipped"] for p in pairs) for r in runs])
    seconds = [[r["predictions"][p]["seconds"] for p in pairs if p in r["predictions"]] for r in runs]
    row("seconds per pair", [f"{sum(s) / len(s):.0f}" if s else "-" for s in seconds])

    base = runs[0]
    base_labels = criterion_labels(base, pairs)
    print()
    for i, run in enumerate(runs[1:], 2):
        diffs = [
            run["per_patient"][p]["NDCG@10"] - base["per_patient"][p]["NDCG@10"] for p in common
        ]
        better, worse = sum(d > 1e-9 for d in diffs), sum(d < -1e-9 for d in diffs)
        print(f"[{i}] vs [1], NDCG@10 per patient: {better} better, {worse} worse, {len(diffs) - better - worse} equal")
        other = criterion_labels(run, pairs)
        both = base_labels.keys() & other.keys()
        if both:
            same = sum(base_labels[k] == other[k] for k in both)
            print(f"[{i}] vs [1], same label for {same} of {len(both)} criteria ({same / len(both):.0%})")

    print("\nNDCG@10 per patient")
    for pid in sorted(common):
        row(pid, [f"{r['per_patient'][pid]['NDCG@10']:.4f}" for r in runs])
    if len(common) < 20:
        print("\nWith this few patients, small differences are probably chance.")


if __name__ == "__main__":
    main()
