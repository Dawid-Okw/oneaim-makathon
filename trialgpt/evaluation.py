"""NDCG@10 and P@10 per patient.

NDCG uses the label (0, 1, 2) as the gain, like trec_eval. The ideal ranking is the
best possible order of the trials that were actually ranked.
"""

import math


def dcg(gains: list) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate_patient(ranking: list, labels: dict, k: int = 10) -> dict:
    """ranking: trial ids, best first. Trials without a label are left out."""
    gains = [labels[t] for t in ranking if t in labels]
    ideal = dcg(sorted(gains, reverse=True)[:k])
    return {
        f"NDCG@{k}": dcg(gains[:k]) / ideal if ideal else 0.0,
        f"P@{k} (label 2)": sum(g == 2 for g in gains[:k]) / k,
        f"P@{k} (label 1 or 2)": sum(g >= 1 for g in gains[:k]) / k,
    }


def mean_metrics(per_patient: list) -> dict:
    return {
        name: sum(m[name] for m in per_patient) / len(per_patient)
        for name in per_patient[0]
    }
