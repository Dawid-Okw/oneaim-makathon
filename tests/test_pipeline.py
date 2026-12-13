"""Checks that need no model: python -m unittest discover tests"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trialgpt import chunked, lora_score
from trialgpt.data import DEV_COHORTS, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient
from trialgpt.matching import split_criteria
from trialgpt.patient_profile import create_profile, explain, filter_input, locate
from trialgpt.prefilter import SYSTEM, EmbeddingPrefilter, MissingVectors, Prefilter, age_ranges, demographics_mismatch, list_conditions, patient_age, patient_sex, ranks, schema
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

    def test_embedding_prefilter_order(self):
        def trial(title, diseases, inclusion=""):
            return {"brief_title": title, "diseases_list": diseases, "brief_summary": "", "inclusion_criteria": inclusion}
        trials = [trial("Hip", ["Fracture"]), trial("MI in children", ["MI"], "Aged 6 to 12 years"), trial("MI", [])]
        patient = {"patient": "A 60-year-old man with chest pain", "trials": trials}
        vectors = {"heart attack": [1.0, 0.0], "MI": [0.8, 0.6], "MI in children": [0.8, 0.6], "Hip": [0.0, 1.0], "Fracture": [0.0, 1.0]}
        sorter = EmbeddingPrefilter([patient], vectors)
        self.assertEqual(sorter.order(patient, ["heart attack"]), [trials[2], trials[0], trials[1]])
        self.assertEqual(sorter.order(patient, []), Prefilter([patient]).order(patient, []))
        with self.assertRaises(MissingVectors):
            sorter.order(patient, ["asthma"])

    def test_patient_profile(self):
        note = "A 46 yo M with LDL of 545\nmg/dL and dizziness. Denies chest pain."

        class Model:
            explains = True

            def json(self, system, user, schema):
                if "main_condition" in schema["properties"]:
                    self.first = (system, user, schema)
                    return {"main_condition": "FH", "synonyms": ["Familial hypercholesterolemia"], "other_conditions": ["Asthma", "FH", "Vertigo"]}
                if not self.explains:
                    raise ValueError("cut off")
                return {
                    "conditions": {
                        "0": {"evidence": ["ldl of 545 mg/dL."], "reasoning": "Very high LDL.", "named_as": "", "basis": "inferred"},
                        "1": {"evidence": ["history of asthma"], "reasoning": "", "named_as": "asthma", "basis": "stated"},
                        "2": {"evidence": ["dizziness"], "reasoning": "", "named_as": "vertigo", "basis": "stated"},
                    },
                    "sex": {"evidence": "46 yo M", "value": "male"}, "age_years": 46,
                    "symptoms": [{"name": "Dizziness", "evidence": "dizziness"}],
                    "family_history": [{"name": "Gout", "relative": "father", "evidence": "gout in his father"}],
                }

        model = Model()
        profile = create_profile(model, note)
        self.assertEqual(model.first, (SYSTEM, note, schema()))  # the filter's own call
        self.assertEqual(model.first[2]["properties"]["other_conditions"]["maxItems"], 20)
        list_conditions(model, note, 3)
        self.assertEqual(model.first[2]["properties"]["other_conditions"]["maxItems"], 3)
        main, asthma, vertigo = profile["conditions"]
        self.assertEqual(main["evidence"][0]["text"], "LDL of 545\nmg/dL")
        self.assertTrue(main["needs_review"])
        self.assertEqual((asthma["evidence"], asthma["needs_review"]), ([], True))  # invented quote
        self.assertEqual((vertigo["basis"], vertigo["named_as"]), ("inferred", None))  # the quote does not name it
        stated = {"conditions": {"0": {"evidence": ["46 yo M with LDL"], "reasoning": "", "named_as": "ldl", "basis": "stated"}}}
        stated |= {"sex": {"evidence": "", "value": "unknown"}, "age_years": None, "symptoms": [], "family_history": []}
        one = type("One", (), {"json": lambda *a: stated})()
        found = explain(one, note, {"main_condition": "High LDL", "synonyms": [], "other_conditions": []})["conditions"][0]
        self.assertEqual((found["named_as"], found["needs_review"]), ("LDL", False))
        self.assertEqual((profile["age"]["value"], profile["age"]["evidence"][0]["text"]), (46, "46 yo"))
        for item in [profile["age"], profile["sex"], main, *profile["symptoms"]]:
            for e in item["evidence"]:
                self.assertEqual(note[e["start"] : e["end"]], e["text"])
        wanted = {"conditions": list_conditions(model, note), "age": 46, "sex": "M"}
        self.assertEqual(filter_input(profile), wanted)  # without family history
        self.assertTrue(profile["family_history"][0]["needs_review"])  # invented quote
        older = create_profile(model, "A 46-year-old man. " + note)
        self.assertEqual(older["age"]["evidence"][0]["text"], "46-year-old")
        model.explains = False  # the conditions survive a failed explanation
        failed = create_profile(model, note)
        self.assertIn("cut off", failed["error"])
        self.assertTrue(all(c["needs_review"] for c in failed["conditions"]))
        self.assertEqual(filter_input(failed)["conditions"], wanted["conditions"])
        self.assertEqual(locate("CHF", ["HF", "..."]), [])

    def test_endless_condition(self):
        class Model:
            def __init__(self, *names):
                self.names, self.temperatures = list(names), []

            def json(self, system, user, schema, temperature=0):
                if "main_condition" in schema["properties"]:
                    self.temperatures.append(temperature)
                    return {"main_condition": self.names.pop(0), "synonyms": [], "other_conditions": []}
                return {"conditions": {k: {"evidence": [], "reasoning": "", "named_as": "", "basis": "inferred"} for k in schema["properties"]["conditions"]["properties"]},
                        "sex": {"evidence": "", "value": "unknown"}, "age_years": None, "symptoms": [], "family_history": []}

        note = "A 46-year-old man with asthma"
        model = Model("a" * 80, "Asthma")
        self.assertEqual(filter_input(create_profile(model, note))["conditions"], ["Asthma"])
        self.assertEqual(model.temperatures, [0, 0.5])
        profile = create_profile(Model("a" * 80, "b" * 80), note)
        self.assertEqual((profile["conditions"], profile["age"]["value"]), ([], 46))
        self.assertIn("length limit", profile["error"])
        self.assertEqual(filter_input(profile)["conditions"], [])

    def test_prefilter_uses_corrected_age_and_sex(self):
        trial = {"brief_title": "Asthma", "diseases_list": ["Asthma"], "inclusion_criteria": "Aged 6 to 12 years"}
        self.assertFalse(demographics_mismatch("A 40-year-old man", trial, age=10))
        trial = {"brief_title": "Asthma in women", "diseases_list": ["Asthma"], "inclusion_criteria": ""}
        self.assertFalse(demographics_mismatch("A 40-year-old man", trial, sex="F"))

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

    def test_lora_score_messages(self):
        trial = {
            "brief_title": "Title", "diseases_list": ["Asthma"], "drugs_list": ["Drug"], "brief_summary": "S",
            "inclusion_criteria": "Adults", "exclusion_criteria": "",
        }
        matched = {"inclusion": {"0": ["is 40", [0], "included"]}, "exclusion": {}}
        system, user = (m["content"] for m in lora_score.messages("0. Note {{title}}", trial, matched))
        self.assertIn(lora_score.JSON_SYSTEM, system)
        self.assertNotIn(lora_score.DIGIT_SYSTEM, system)
        self.assertIn("0. Note {{title}}", user)  # braces in a note are not placeholders
        self.assertIn("Patient eligibility: included", user)
        self.assertTrue(user.endswith(lora_score.JSON_USER))
        self.assertEqual(lora_score.explanation_start(2), '{"value": "2", "explanation": "')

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
