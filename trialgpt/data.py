"""Loads patients, candidate trials and labels.

Labels are only returned by load_labels(), which only the evaluation uses. The
candidate lists come back merged and shuffled, so nothing the model sees (or the
order it sees it in) reveals a label.
"""

import json
import random
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "dataset"
DEV_COHORTS = ["sigir", "trec_2021"]
TEST_COHORT = "trec_2022"


def load_cohort(cohort: str, n_patients=None, n_trials=None, seed: int = 0) -> list:
    """[{"patient_id", "patient", "trials": [trial, ...]}]

    n_patients / n_trials take a random subset. Subsets are nested: a larger
    number keeps everything a smaller one had, so cached predictions stay useful.
    """
    with open(DATASET / cohort / "retrieved_trials.json", encoding="utf-8") as f:
        raw = json.load(f)

    patients = []
    for entry in raw:
        trials = [t for label in ("0", "1", "2") for t in entry.get(label, [])]
        trials.sort(key=lambda t: t["NCTID"])
        random.Random(f"{seed}-{entry['patient_id']}").shuffle(trials)
        patients.append(
            {
                "patient_id": entry["patient_id"],
                "patient": entry["patient"],
                "trials": trials[:n_trials],
            }
        )
    random.Random(seed).shuffle(patients)
    return patients[:n_patients]


def load_labels(cohort: str) -> dict:
    """{patient_id: {trial_id: 0, 1 or 2}}"""
    labels = {}
    with open(DATASET / cohort / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            if line.strip():
                patient_id, trial_id, label = line.split()
                labels.setdefault(patient_id, {})[trial_id] = int(label)
    return labels
