"""TrialGPT-Ranking, LLM part: turns the criterion labels into a relevance score R
(0 to 100) and an eligibility score E (-R to R). The prompts are in prompts/."""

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


def get_aggregation_prompt(prompts, patient: str, matching: dict, trial: dict) -> tuple:
    predictions = matching_to_text(matching, trial)
    return prompts.fill("scores", trial, patient=patient, predictions=predictions)


def aggregate(llm, prompts, patient: str, matching: dict, trial: dict) -> dict:
    return llm.json(*get_aggregation_prompt(prompts, patient, matching, trial), SCHEMA)
