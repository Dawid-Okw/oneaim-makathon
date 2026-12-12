"""TrialGPT-Ranking, LLM part: turns the criterion labels into a relevance score R
(0 to 100) and an eligibility score E (-R to R). The prompt is TrialGPT's."""

from trialgpt.matching import split_criteria

SCHEMA = {
    "type": "object",
    "properties": {
        "relevance_explanation": {"type": "string"},
        "relevance_score_R": {"type": "number"},
        "eligibility_explanation": {"type": "string"},
        "eligibility_score_E": {"type": "number"},
    },
    "required": [
        "relevance_explanation",
        "relevance_score_R",
        "eligibility_explanation",
        "eligibility_score_E",
    ],
    "additionalProperties": False,
}


def matching_to_text(matching: dict, trial: dict) -> str:
    out = ""
    for inc_exc in ("inclusion", "exclusion"):
        criteria = split_criteria(trial[f"{inc_exc}_criteria"])
        for number, criterion in enumerate(criteria):
            if str(number) not in matching[inc_exc]:
                continue
            reasoning, sentences, label = matching[inc_exc][str(number)]
            out += f"{inc_exc} criterion {number}: {criterion}\n"
            out += f"\tPatient relevance: {reasoning}\n"
            if sentences:
                out += f"\tEvident sentences: {sentences}\n"
            out += f"\tPatient eligibility: {label}\n"
    return out


def get_aggregation_prompt(patient: str, matching: dict, trial: dict) -> tuple:
    prompt = "You are a helpful assistant for clinical trial recruitment. You will be given a patient note, a clinical trial, and the patient eligibility predictions for each criterion.\n"
    prompt += "Your task is to output two scores, a relevance score (R) and an eligibility score (E), between the patient and the clinical trial.\n"
    prompt += "First explain the consideration for determining patient-trial relevance. Predict the relevance score R (0~100), which represents the overall relevance between the patient and the clinical trial. R=0 denotes the patient is totally irrelevant to the clinical trial, and R=100 denotes the patient is exactly relevant to the clinical trial.\n"
    prompt += "Then explain the consideration for determining patient-trial eligibility. Predict the eligibility score E (-R~R), which represents the patient's eligibility to the clinical trial. Note that -R <= E <= R (the absolute value of eligibility cannot be higher than the relevance), where E=-R denotes that the patient is ineligible (not included by any inclusion criteria, or excluded by all exclusion criteria), E=R denotes that the patient is eligible (included by all inclusion criteria, and not excluded by any exclusion criteria), E=0 denotes the patient is neutral (i.e., no relevant information for all inclusion and exclusion criteria).\n"
    prompt += 'Please output a JSON dict formatted as Dict{"relevance_explanation": Str, "relevance_score_R": Float, "eligibility_explanation": Str, "eligibility_score_E": Float}.'

    user = f"Here is the patient note:\n{patient}\n\n"
    user += "Here is the clinical trial description:\n"
    user += f"Title: {trial['brief_title']}\n"
    user += f"Target conditions: {', '.join(trial['diseases_list'])}\n"
    user += f"Summary: {trial['brief_summary']}\n\n"
    user += "Here are the criterion-level eligibility prediction:\n"
    user += f"{matching_to_text(matching, trial)}\n\n"
    user += "Plain JSON output:"
    return prompt, user


def aggregate(llm, patient: str, matching: dict, trial: dict) -> dict:
    return llm.json(*get_aggregation_prompt(patient, matching, trial), SCHEMA)
