"""TrialGPT-Matching: labels every criterion of a trial for one patient.

The prompts are TrialGPT's, word for word. This is the first place to look when
you want to improve the system.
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


def print_trial(trial: dict, inc_exc: str, criteria: list) -> str:
    out = f"Title: {trial['brief_title']}\n"
    out += f"Target diseases: {', '.join(trial['diseases_list'])}\n"
    out += f"Interventions: {', '.join(trial['drugs_list'])}\n"
    out += f"Summary: {trial['brief_summary']}\n"
    numbered = "".join(f"{i}. {c}\n" for i, c in enumerate(criteria))
    out += f"{inc_exc.capitalize()} criteria:\n {numbered}\n"
    return out


def get_matching_prompt(trial: dict, inc_exc: str, criteria: list, patient: str) -> tuple:
    prompt = f"You are a helpful assistant for clinical trial recruitment. Your task is to compare a given patient note and the {inc_exc} criteria of a clinical trial to determine the patient's eligibility at the criterion level.\n"

    if inc_exc == "inclusion":
        prompt += "The factors that allow someone to participate in a clinical study are called inclusion criteria. They are based on characteristics such as age, gender, the type and stage of a disease, previous treatment history, and other medical conditions.\n"
    else:
        prompt += "The factors that disqualify someone from participating are called exclusion criteria. They are based on characteristics such as age, gender, the type and stage of a disease, previous treatment history, and other medical conditions.\n"

    prompt += f"You should check the {inc_exc} criteria one-by-one, and output the following three elements for each criterion:\n"
    prompt += f"\tElement 1. For each {inc_exc} criterion, briefly generate your reasoning process: First, judge whether the criterion is not applicable (not very common), where the patient does not meet the premise of the criterion. Then, check if the patient note contains direct evidence. If so, judge whether the patient meets or does not meet the criterion. If there is no direct evidence, try to infer from existing evidence, and answer one question: If the criterion is true, is it possible that a good patient note will miss such information? If impossible, then you can assume that the criterion is not true. Otherwise, there is not enough information.\n"
    prompt += "\tElement 2. If there is relevant information, you must generate a list of relevant sentence IDs in the patient note. If there is no relevant information, you must annotate an empty list.\n"
    prompt += f"\tElement 3. Classify the patient eligibility for this specific {inc_exc} criterion: "

    if inc_exc == "inclusion":
        prompt += 'the label must be chosen from {"not applicable", "not enough information", "included", "not included"}. "not applicable" should only be used for criteria that are not applicable to the patient. "not enough information" should be used where the patient note does not contain sufficient information for making the classification. Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, you can assume that the fact is not true for the patient. "included" denotes that the patient meets the inclusion criterion, while "not included" means the reverse.\n'
    else:
        prompt += 'the label must be chosen from {"not applicable", "not enough information", "excluded", "not excluded"}. "not applicable" should only be used for criteria that are not applicable to the patient. "not enough information" should be used where the patient note does not contain sufficient information for making the classification. Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, you can assume that the fact is not true for the patient. "excluded" denotes that the patient meets the exclusion criterion and should be excluded in the trial, while "not excluded" means the reverse.\n'

    prompt += "You should output only a JSON dict exactly formatted as: dict{str(criterion_number): list[str(element_1_brief_reasoning), list[int(element_2_sentence_id)], str(element_3_eligibility_label)]}."

    user = f"Here is the patient note, each sentence is led by a sentence_id:\n{patient}\n\n"
    user += f"Here is the clinical trial:\n{print_trial(trial, inc_exc, criteria)}\n\n"
    user += "Plain JSON output:"
    return prompt, user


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


def match(llm, patient: str, trial: dict) -> dict:
    """{"inclusion": {criterion number: [reasoning, sentence ids, label]}, "exclusion": ...}

    patient is the output of number_sentences().
    """
    results = {}
    for inc_exc in ("inclusion", "exclusion"):
        criteria = split_criteria(trial[f"{inc_exc}_criteria"])
        if not criteria:
            results[inc_exc] = {}
            continue
        system, user = get_matching_prompt(trial, inc_exc, criteria, patient)
        answer = llm.json(system, user, answer_schema(inc_exc, len(criteria)))
        for number, value in answer.items():
            if not (isinstance(value, list) and len(value) == 3 and value[2] in LABELS[inc_exc]):
                raise ValueError(f"bad answer for {inc_exc} criterion {number}: {value!r}")
        results[inc_exc] = answer
    return results
