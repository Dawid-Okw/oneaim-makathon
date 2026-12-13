"""Second check: one extra, critical look at the trials a run ranked highest.

Most trials in the top 10 of the baseline have the same, highest possible score, and
the wrong ones among them have no criterion marked as failed. So this call does not see
the first answers. It reads the whole trial again, looks for reasons against it, and
gives a finer score that puts the top trials in a new order.

Reads no labels.
"""

import hashlib
import json

SYSTEM = """You are an experienced physician who makes the final check before a patient is referred to a clinical trial. A first screening found this trial promising. Screenings often miss the reason why a patient does not fit, so check critically and do not assume that the screening was right.

1. target_group: In one or two sentences, say which patients this trial is for (disease, type or stage, treatment situation, age and sex) and whether this patient is one of them. A related disease or a shared symptom is not enough.
2. reason_against: Read every inclusion and exclusion criterion and give the strongest reason why this patient cannot take part, naming the criterion and the fact in the patient note. Use only facts that are stated in the note or clearly follow from it. Details the note does not mention, such as a lab value, consent, location or willingness to take part, are not reasons against. If there is no reason against, write "none".
3. verdict: "irrelevant" if the trial is not for this patient's condition, "excluded" if it is for the condition but a criterion rules the patient out, "eligible" if it is for the condition and nothing in the note rules the patient out.
4. score: a whole number from 0 to 100 for how well the patient fits the trial. Irrelevant: 0 to 30. Excluded: 31 to 60. Eligible: 61 to 100, higher the more of the important criteria the note clearly confirms and the more specifically the trial targets this patient's main problem. Use the full range and exact values such as 73 or 88, so that trials can be ranked against each other.

Answer only with JSON."""

USER = """Patient note:
{patient}

Clinical trial:
Title: {title}
Target diseases: {diseases}
Interventions: {interventions}
Summary: {summary}

Inclusion criteria:
{inclusion}

Exclusion criteria:
{exclusion}"""

VERDICTS = ["irrelevant", "excluded", "eligible"]
SCHEMA = {
    "type": "object",
    "properties": {
        "target_group": {"type": "string"},
        "reason_against": {"type": "string"},
        "verdict": {"type": "string", "enum": VERDICTS},
        "score": {"type": "integer"},
    },
    "required": ["target_group", "reason_against", "verdict", "score"],
    "additionalProperties": False,
}


def fingerprint() -> str:
    """Changes when the wording or the answer format changes."""
    return hashlib.sha256((SYSTEM + USER + json.dumps(SCHEMA)).encode()).hexdigest()[:12]


def recheck(llm, patient: str, trial: dict) -> dict:
    user = USER.format(
        patient=patient,
        title=trial["brief_title"],
        diseases=", ".join(trial["diseases_list"]),
        interventions=", ".join(trial["drugs_list"]),
        summary=trial["brief_summary"],
        inclusion=trial["inclusion_criteria"] or "none listed",
        exclusion=trial["exclusion_criteria"] or "none listed",
    )
    answer = llm.json(SYSTEM, user, SCHEMA)
    answer["score"] = min(max(int(answer["score"]), 0), 100)
    return answer


def reorder(ranking: list, scores: dict, top: int) -> list:
    """The first `top` trials by their new score, then the rest as they were. Ties and
    trials whose second check failed keep the order of the first ranking."""
    head = ranking[:top]
    checked = sorted((t for t in head if t in scores), key=lambda t: -scores[t])
    new = iter(checked)
    return [next(new) if t in scores else t for t in head] + ranking[top:]
