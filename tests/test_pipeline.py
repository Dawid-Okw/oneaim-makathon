"""Checks that need no model: python -m unittest discover tests"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trialgpt.data import DEV_COHORTS, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient
from trialgpt.matching import split_criteria
from trialgpt.prompts import PROMPTS, Prompts
from trialgpt.scoring import aggregation_score, matching_score


def labels(inc, exc):
    return {
        "inclusion": {str(i): ["", [], x] for i, x in enumerate(inc)},
        "exclusion": {str(i): ["", [], x] for i, x in enumerate(exc)},
    }


class TestPipeline(unittest.TestCase):
    def test_split_keeps_criterion_next_to_header(self):
        self.assertEqual(
            split_criteria("inclusion criteria: Adults over 18\n\n Chest pain \n\n x"),
            ["Adults over 18", "Chest pain"],
        )
        self.assertEqual(split_criteria("inclusion criteria: \n\n Chest pain"), ["Chest pain"])
        self.assertEqual(split_criteria(": \n\n Pregnancy"), ["Pregnancy"])

    def test_scores(self):
        self.assertEqual(matching_score(labels(["included", "not applicable"], [])), 1)
        self.assertEqual(
            matching_score(labels(["included", "not included"], ["excluded", "excluded"])), -1.5
        )
        self.assertEqual(matching_score(labels([], [])), 0)
        self.assertEqual(
            aggregation_score({"relevance_score_R": 50, "eligibility_score_E": 90}), 1
        )

    def test_metrics(self):
        m = evaluate_patient(["a", "b", "x", "c"], {"a": 0, "b": 2, "c": 1})
        expected = (2 / math.log2(3) + 1 / math.log2(4)) / (2 + 1 / math.log2(3))
        self.assertAlmostEqual(m["NDCG@10"], expected)
        self.assertEqual(m["P@10 (label 2)"], 0.1)
        self.assertEqual(m["P@10 (label 1 or 2)"], 0.2)

    def test_prompt_files(self):
        trial = {"brief_title": "T", "diseases_list": ["D"], "drugs_list": [], "brief_summary": "S"}
        for path in PROMPTS.glob("*.toml"):
            prompts = Prompts(path.stem)  # raises if the file has a mistake
            _, user = prompts.fill("inclusion", trial, patient="{{title}}", criteria="C")
            self.assertIn("{{title}}", user)  # patient text is never treated as a placeholder

    def test_data(self):
        for cohort in DEV_COHORTS:
            truth = load_labels(cohort)
            small = load_cohort(cohort, n_patients=3, n_trials=5)
            large = load_cohort(cohort, n_patients=6, n_trials=10)
            for s, l in zip(small, large):
                self.assertEqual(s["trials"], l["trials"][:5])
                self.assertTrue(all(t["NCTID"] in truth[s["patient_id"]] for t in l["trials"]))


if __name__ == "__main__":
    unittest.main()
