"""Criterion categories: one category per criterion, so the matching prompt can give
each kind of criterion its own rule for information the patient note leaves out.

The categories come from the med students' 12 groups, plus "administrative" for
criteria a patient note can never answer (consent, compliance, study site, other
studies). Each trial is tagged once by the model, without any patient, and the tags
are saved in tags/<cohort>.jsonl, one line per trial:

    {"trial_id": "NCT...", "model": "...", "inclusion": [...], "exclusion": [...]}

A prompt file uses the tags when it sets `categories = true`: each criterion is then
shown as "3. [lab values] HbA1c 7-10%", in its original order.
"""

import json
from pathlib import Path

from trialgpt.matching import split_criteria

TAGS = Path(__file__).resolve().parent.parent / "tags"

CATEGORIES = {
    "demographics": "age, sex, ethnicity",
    "main diagnosis": "the trial's target condition: its name, symptoms, stage, subtype, "
    "timing (newly diagnosed, refractory, metastatic) and biomarkers",
    "comorbidities": "other diseases, active or in the history",
    "therapies": "drugs, treatments, surgery, radiotherapy, vaccines: current or previous",
    "lab values": "laboratory results and thresholds",
    "vital signs": "BMI, weight, blood pressure, heart rate, oxygen saturation, temperature",
    "organ function": "kidney, liver, heart, lung function (e.g. eGFR, ejection fraction, NYHA class)",
    "reproduction": "pregnancy, breastfeeding, menopause, contraception",
    "lifestyle": "smoking, alcohol, drugs",
    "functional status": "cognitive impairment, mobility, performance status (ECOG, Karnofsky), life expectancy",
    "setting": "emergency, inpatient or outpatient care, planned procedures",
    "administrative": "consent, willingness, compliance, language, study site or region, "
    "other or previous studies, the investigator's judgement",
    "other": "allergies, family history, genetics, anything else",
}

SYSTEM = (
    "You sort the eligibility criteria of a clinical trial into categories. "
    "Give every criterion exactly one category from this list:\n"
    + "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES.items())
    + "\nIf a criterion fits several categories, choose the one that decides whether it is "
    "met. A criterion about the trial's target condition is 'main diagnosis', also when it "
    "mentions treatment or stage of that condition."
)

USER = """Clinical trial
Title: {title}
Target diseases: {diseases}

Inclusion criteria:
{inclusion}
Exclusion criteria:
{exclusion}

Answer with the category of every criterion, as JSON."""


def _numbered(criteria: list) -> str:
    return "".join(f"{i}. {c}\n" for i, c in enumerate(criteria)) or "(none)\n"


def tag_trial(llm, trial: dict) -> dict:
    """{"inclusion": [category, ...], "exclusion": [...]}, one per criterion."""
    criteria = {k: split_criteria(trial[f"{k}_criteria"]) for k in ("inclusion", "exclusion")}
    one = {"type": "string", "enum": list(CATEGORIES)}
    schema = {
        "type": "object",
        "properties": {
            k: {
                "type": "object",
                "properties": {str(i): one for i in range(len(criteria[k]))},
                "required": [str(i) for i in range(len(criteria[k]))],
                "additionalProperties": False,
            }
            for k in criteria
        },
        "required": list(criteria),
        "additionalProperties": False,
    }
    user = USER.format(
        title=trial["brief_title"],
        diseases=", ".join(trial["diseases_list"]),
        inclusion=_numbered(criteria["inclusion"]),
        exclusion=_numbered(criteria["exclusion"]),
    )
    answer = llm.json(SYSTEM, user, schema)
    return {k: [answer[k][str(i)] for i in range(len(criteria[k]))] for k in criteria}


def load_tags() -> dict:
    """{trial_id: {"inclusion": [...], "exclusion": [...]}} from every file in tags/."""
    tags = {}
    for path in sorted(TAGS.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    t = json.loads(line)
                except json.JSONDecodeError:  # half-written line of a stopped run
                    continue
                tags[t["trial_id"]] = t
    return tags
