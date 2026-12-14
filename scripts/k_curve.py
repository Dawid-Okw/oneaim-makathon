#!/usr/bin/env python3
"""Score and time on TREC 2022 for different numbers of fully checked trials (k).

    python scripts/k_curve.py    # writes materials/k_score_time.csv, next to the repository

Calls no model: uses the saved scores and times of modal_final_test.py, modal_final_score.py
and modal_more_runs.py. An analysis after the final test, not for choosing k.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trialgpt.data import load_labels
from trialgpt.evaluation import evaluate_patient

KS = [0, 10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, None]  # None: all trials
PARALLEL = 8  # trials the GPU checked at the same time
# Measured on one A10G (24 GB), seconds
CONDITIONS, FILTER = 25 / 50, 149 / 50  # per patient
LORA = {"": 0.65, "_all": 0.68}  # per trial: best 75, the others
RUN = ROOT / "results" / "trec_2022_medgemma-26b_final"


def main():
    order = json.loads((RUN / "order.json").read_text(encoding="utf-8"))
    labels, score, check, lora = load_labels("trec_2022"), {}, {}, {}
    for part in ("_all", ""):  # the official scores win for pairs scored twice
        folder = RUN.with_name(RUN.name + part)
        for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            a = json.loads(line)
            check[a["patient_id"], a["trial_id"]] = a["seconds"] / PARALLEL
            lora[a["patient_id"], a["trial_id"]] = LORA[part]
        for file in RUN.with_name(RUN.name + part + "_scores").glob("part*_value.json"):
            for r in json.loads(file.read_text(encoding="utf-8")):
                score[r["patient_id"], r["trial_id"]] = r["p"][1] + 2 * r["p"][2]
    rows, ndcg = [], {}
    for k in KS:
        n, per, graded, seconds, pairs = 10**9 if k is None else k, [], [], [], 0
        for pid, ids in order.items():
            ranking = sorted(ids[:n], key=lambda t: -score.get((pid, t), float("-inf"))) + ids[n:]
            per.append(evaluate_patient(ranking, labels[pid]))
            graded.append(sum(labels[pid][t] for t in ranking[:10]) / 20)
            seconds.append(CONDITIONS + FILTER + sum(check.get((pid, t), 0) + lora.get((pid, t), 0) for t in ids[:n]))
            pairs += len(ids[:n])
        ndcg[k] = np.array([m["NDCG@10"] for m in per])
        rows.append((k, pairs, graded, seconds))
    se = lambda x: x.std(ddof=1) / len(x) ** 0.5
    with (ROOT.parent / "materials" / "k_score_time.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "trials_per_patient", "total_trials_checked", "ndcg_at_10", "ndcg_standard_error", "ndcg_change_vs_k75", "change_standard_error", "p_at_10_paper", "minutes_per_patient", "gpu_hours_50_patients", "time_vs_k75"])
        base = np.mean(next(s for k, _, _, s in rows if k == 75))
        for k, pairs, graded, seconds in rows:
            x, d, t = ndcg[k], ndcg[k] - ndcg[75], np.mean(seconds)
            w.writerow(["all" if k is None else k, f"{pairs / len(order):.1f}", pairs, f"{x.mean():.6f}", f"{se(x):.6f}", f"{d.mean():.6f}", f"{se(d):.6f}", f"{np.mean(graded):.6f}", f"{t / 60:.2f}", f"{t * len(order) / 3600:.2f}", f"{t / base:.2f}"])


if __name__ == "__main__":
    main()
