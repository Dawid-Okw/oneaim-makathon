"""TrialGPT-Matching: labels every criterion of a trial for one patient.

The prompts are in prompts/, one file per version.
"""

import re

from nltk.tokenize import sent_tokenize

LABELS = {
    "inclusion": ["not applicable", "not enough information", "included", "not included"],
    "exclusion": ["not applicable", "not enough information", "excluded", "not excluded"],
}


def number_sentences(patient: str) -> str:
    sents = sent_tokenize(patient)
    sents.append(
        "The patient will provide informed consent, and will comply with the trial protocol without any practical issues."
    )
    return "\n".join(f"{i}. {s}" for i, s in enumerate(sents))


def split_criteria(text: str) -> list:
    """Splits a criteria text into single criteria.

    TrialGPT dropped every paragraph that mentions "inclusion criteria" or
    "exclusion criteria", and with it real criteria written on the same line as the
    header. We only remove the header itself.
    """
    criteria = []
    for part in text.split("\n\n"):
        part = re.sub(r"^\s*(inclusion|exclusion) criteria\s*:?", "", part, flags=re.I)
        part = part.strip()
        if len(part) >= 5:
            criteria.append(part)
    return criteria


def get_matching_prompt(prompts, trial: dict, inc_exc: str, criteria: list, patient: str) -> tuple:
    if prompts.categories:
        # "3. [lab values] HbA1c 7-10%": same numbers and order as without categories
        tags = prompts.tags[trial["NCTID"]][inc_exc]
        if len(tags) != len(criteria):
            raise ValueError(f"{trial['NCTID']}: {len(tags)} {inc_exc} tags for {len(criteria)} criteria")
        numbered = "".join(f"{i}. [{t}] {c}\n" for i, (t, c) in enumerate(zip(tags, criteria)))
    else:
        numbered = "".join(f"{i}. {c}\n" for i, c in enumerate(criteria))
    return prompts.fill(inc_exc, trial, patient=patient, criteria=numbered)


def answer_schema(inc_exc: str, n_criteria: int) -> dict:
    """Forces one [reasoning, sentence ids, label] answer per criterion."""
    answer = {
        "type": "array",
        "prefixItems": [
            {"type": "string"},
            {"type": "array", "items": {"type": "integer"}},
            {"type": "string", "enum": LABELS[inc_exc]},
        ],
        "minItems": 3,
        "maxItems": 3,
    }
    keys = [str(i) for i in range(n_criteria)]
    return {
        "type": "object",
        "properties": {k: answer for k in keys},
        "required": keys,
        "additionalProperties": False,
    }


def match(llm, prompts, patient: str, trial: dict) -> dict:
    """{"inclusion": {criterion number: [reasoning, sentence ids, label]}, "exclusion": ...}

    patient is the output of number_sentences().
    """
    results = {}
    for inc_exc in ("inclusion", "exclusion"):
        criteria = split_criteria(trial[f"{inc_exc}_criteria"])
        if not criteria:
            results[inc_exc] = {}
            continue
        system, user = get_matching_prompt(prompts, trial, inc_exc, criteria, patient)
        answer = llm.json(system, user, answer_schema(inc_exc, len(criteria)))
        for number, value in answer.items():
            if not (isinstance(value, list) and len(value) == 3 and value[2] in LABELS[inc_exc]):
                raise ValueError(f"bad answer for {inc_exc} criterion {number}: {value!r}")
        results[inc_exc] = answer
    return results
