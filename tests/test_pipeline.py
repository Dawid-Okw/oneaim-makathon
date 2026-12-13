"""Checks that need no model: python -m unittest discover tests"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trialgpt import chunked
from trialgpt.data import DEV_COHORTS, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient
from trialgpt.matching import split_criteria
from trialgpt.prefilter import Prefilter, age_ranges, demographics_mismatch, patient_age, patient_sex, ranks
from trialgpt.prompts import PROMPTS, Prompts
from trialgpt.recheck import reorder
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
            if path.stem == "lora_score":  # one call with its own format, see modal_lora.py
                continue
            prompts = Prompts(path.stem)  # raises if the file has a mistake
            _, user = prompts.fill("inclusion", trial, patient="{{title}}", criteria="C")
            self.assertIn("{{title}}", user)  # patient text is never treated as a placeholder

    def test_prefilter_age_and_sex(self):
        self.assertEqual(patient_age("A 58-year-old woman with pain"), 58)
        self.assertEqual(patient_age("48 M with a h/o HTN"), 48)
        self.assertAlmostEqual(patient_age("A 6-month-old male infant"), 0.5)
        self.assertIsNone(patient_age("A patient with pain"))
        self.assertEqual(patient_sex("74M hx of CAD. She"), "M")
        self.assertEqual(age_ranges("Aged 18 to 65 years"), [(18, 65)])
        self.assertEqual(age_ranges("At least 18 years of age"), [(18, 200)])
        self.assertEqual(age_ranges("Gestational age > 33 weeks"), [])
        trial = {"brief_title": "Asthma", "diseases_list": ["Asthma"], "inclusion_criteria": "Aged 6 to 12 years"}
        self.assertTrue(demographics_mismatch("A 40-year-old man", trial))
        self.assertFalse(demographics_mismatch("A 12-year-old boy", trial))

    def test_prefilter_order(self):
        self.assertEqual(ranks([1, 5, 5]), [1 / 6, 2 / 3, 2 / 3])
        def trial(title, inclusion=""):
            return {"brief_title": title, "diseases_list": [title], "brief_summary": "", "inclusion_criteria": inclusion}
        trials = [trial("Spinal Tumor"), trial("Asthma", "Aged 6 to 12 years"), trial("Asthma")]
        patient = {"patient": "A 40-year-old man who wheezes", "trials": trials}
        order = Prefilter([patient]).order(patient, ["asthma"])
        self.assertEqual(order, [trials[2], trials[0], trials[1]])  # none is lost

    def test_chunked_answers_every_criterion(self):
        class Model:
            calls = []

            def json(self, system, user, schema):
                self.calls.append(list(schema["properties"]))
                return {
                    key: [value["prefixItems"][0]["enum"][0], f"about {key}", [], value["prefixItems"][3]["enum"][0]]
                    for key, value in schema["properties"].items()
                }

        trial = {
            "brief_title": "T", "diseases_list": [], "drugs_list": [], "brief_summary": "S",
            "inclusion_criteria": "\n\n".join(f"Criterion {i}" for i in range(23)), "exclusion_criteria": "",
        }
        result = chunked.match(Model(), Prompts(), "0. note", trial, 10)
        self.assertEqual([len(c) for c in Model.calls], [10, 10, 3])
        self.assertEqual([result["inclusion"][str(i)][0] for i in range(23)], [f"about {i}" for i in range(23)])
        self.assertEqual(result["exclusion"], {})

    def test_recheck_order(self):
        # "c" failed and keeps its place; "e" is below the top 4 and is not moved
        self.assertEqual(
            reorder(["a", "b", "c", "d", "e"], {"a": 10, "b": 90, "d": 90}, 4), ["b", "d", "c", "a", "e"]
        )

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
