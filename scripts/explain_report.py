#!/usr/bin/env python3
"""Results of modal_lora_explain.py: ranking quality, and samples of the explanations.

    python scripts/explain_report.py
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.ranker import Dataset, expected_label

RUN = "trec_2021_medgemma-26b_lora_v1"


def main():
    d = Dataset()
    read = lambda run, kind: {
        (r["patient_id"], r["trial_id"]): r
        for f in sorted((ROOT / "results" / (RUN + run)).glob(f"fold*_{kind}.json"))
        for r in json.loads(f.read_text(encoding="utf-8"))
    }
    runs = {
        "Digit only": read("_4bit", "lora"),
        "JSON, value first": read("_explain", "value_first"),
        "JSON, explanation first": read("_explain", "explanation_first"),
    }
    per, values = {"Fixed formula": None}, {}
    score = {"Fixed formula": d.column("fixed")}
    for name, rows in runs.items():
        p = np.array([rows[x["patient_id"], x["trial_id"]]["p"] for x in d.pairs])
        score[name], values[name] = expected_label(p), p.argmax(1)
    for name, s in score.items():
        ranking = d.rank(s)
        per[name] = {pid: evaluate_patient(r, d.labels[pid]) for pid, r in ranking.items()}

    print("| Version | NDCG@10 | vs digit only (SE) | better / worse | P@10 (label 2) | correct label | same label as digit only |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, rows in per.items():
        m = mean_metrics(list(rows.values()))
        x = np.array([rows[p]["NDCG@10"] - per["Digit only"][p]["NDCG@10"] for p in rows])
        v = values.get(name)
        right = "–" if v is None else f"{np.mean(v == d.label):.1%}"
        same = "–" if v is None else f"{np.mean(v == values['Digit only']):.1%}"
        print(f"| {name} | {m['NDCG@10']:.3f} | {x.mean():+.3f} ({x.std(ddof=1) / math.sqrt(len(x)):.3f}) | {(x > 1e-9).sum()} / {(x < -1e-9).sum()} | {m['P@10 (label 2)']:.3f} | {right} | {same} |")

    print("\nExplanations (top 10 per patient)")
    for kind in ("json", "followup_on", "followup_off"):
        rows = list(read("_explain", kind).values())
        print(f"  {kind:13} {len(rows)} texts, complete {np.mean([r['closed'] for r in rows]):.1%}, {np.mean([len(r['explanation'].split()) for r in rows]):.0f} words, shortest {min(len(r['explanation'].split()) for r in rows)}")


if __name__ == "__main__":
    main()
