#!/usr/bin/env python3
"""What happens to the benchmark score if trials that could help the patient go first?

    python scripts/treatment_first.py

Reorders saved scores on TREC 2021, calls no model. The order uses only the purpose field of
ClinicalTrials.gov (see trial_categories.py, run it first). The LoRA has no score for trials that
a treatment-first filter would add, so that variant uses the fixed formula on the v0 answers.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from trial_categories import FINAL, HELPS, OTHER, category, registry  # noqa: E402
from trialgpt.evaluation import evaluate_patient  # noqa: E402
from trialgpt.ranker import TOP, Dataset  # noqa: E402
from trialgpt.scoring import trial_score  # noqa: E402


def main():
    d = Dataset("embeddings")
    info = registry(sorted({t for ids in d.order.values() for t in ids}))
    labels = {p: {t: d.labels[p][t] for t in ids} for p, ids in d.order.items()}
    helps = {t: category(t, s) in HELPS for t, s in info.items()}  # with the hand-sorted ones, for counting
    front = {t: category(t, s, by_hand=False) not in OTHER[:6] for t, s in info.items()}  # for ordering

    def fixed(pid):
        return lambda t: -trial_score(d.answers[pid, t]) if (pid, t) in d.answers else math.inf

    def move_up(ranking, places):
        """Lets every possible treatment overtake up to this many of the checked trials."""
        out = {}
        for p, ids in ranking.items():
            key = {t: i - places * front[t] for i, t in enumerate(ids[:TOP])}
            out[p] = sorted(ids[:TOP], key=key.get) + ids[TOP:]
        return out

    lora = json.loads(FINAL.read_text(encoding="utf-8"))
    first = {p: sorted(ids, key=lambda t: not front[t]) for p, ids in d.order.items()}
    runs = {"LoRA, as it is": lora}
    runs |= {f"LoRA, treatments up {k} places": move_up(lora, k) for k in (3, 5, 10, 20)}
    runs["LoRA, all treatments first"] = move_up(lora, TOP)
    for name, order in (("as it is", d.order), ("treatment-first filter", first)):
        runs[f"Fixed formula, {name}"] = {p: sorted(ids[:TOP], key=fixed(p)) + ids[TOP:] for p, ids in order.items()}

    good = lambda p, t: labels[p][t] == 2
    print(f"{'':42}{'NDCG@10':>9}{'P@10':>7}{'eligible treatments in the top 10s':>37}")
    for name, r in runs.items():
        m = [evaluate_patient(ids, labels[p]) for p, ids in r.items()]
        n = sum(good(p, t) and helps[t] for p, ids in r.items() for t in ids[:10])
        print(f"{name:42}{np.mean([x['NDCG@10'] for x in m]):9.3f}{np.mean([x['P@10 (label 2)'] for x in m]):7.3f}{n:37}")

    count = {p: sum(good(p, t) and helps[t] for t in ids) for p, ids in d.order.items()}
    print(f"\nPlaces that eligible treatments could fill at best: {sum(min(10, n) for n in count.values())} of 750")
    for low, high in ((0, 9), (10, 30), (31, 999)):
        ps = [p for p in count if low <= count[p] <= high]
        row = [f"{low} to {high} eligible treatments: {len(ps)} patients, NDCG@10"]
        for name in ("LoRA, as it is", "LoRA, treatments up 10 places", "LoRA, all treatments first"):
            row.append(f"{np.mean([evaluate_patient(runs[name][p], labels[p])['NDCG@10'] for p in ps]):.3f}")
        print(" ".join(row))
    a, b = runs["LoRA, as it is"], runs["LoRA, all treatments first"]
    loss = {p: sum(good(p, t) for t in a[p][:10]) - sum(good(p, t) for t in b[p][:10]) for p in a}
    print(f"All treatments first: {sum(v > 0 for v in loss.values())} patients lose eligible trials in the top 10, {sum(v >= 3 for v in loss.values())} lose 3 or more")
    x = np.array([evaluate_patient(runs["LoRA, treatments up 10 places"][p], labels[p])["NDCG@10"] - evaluate_patient(a[p], labels[p])["NDCG@10"] for p in a])
    print(f"Up 10 places, change in NDCG@10: {x.mean():+.4f} (standard error {x.std(ddof=1) / len(x) ** 0.5:.4f})")
    print(f"New pairs the treatment-first filter would need checked: {sum(len(set(first[p][:TOP]) - set(d.order[p][:TOP])) for p in first)} of {sum(len(i[:TOP]) for i in first.values())}")


if __name__ == "__main__":
    main()
