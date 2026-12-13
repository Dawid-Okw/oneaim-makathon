"""The messages for the final system's LoRA score, as in the final test run
(modal_final_score.py): the prompt the LoRA was trained on (prompts/lora_score.toml), but
answered with {"value": "0, 1 or 2", "explanation": "text"}. The ranking uses the chances of
0, 1 and 2 right after VALUE_START. The explanation comes later, so it cannot change them.
"""

import tomllib

from trialgpt.aggregation import matching_to_text
from trialgpt.prompts import PLACEHOLDER, PROMPTS

DIGIT_SYSTEM, DIGIT_USER = "Answer with a single digit: 0, 1 or 2.", "Answer (0, 1 or 2):"
JSON_SYSTEM = (
    'Answer with a JSON object: {"value": "0, 1 or 2", "explanation": "text"}. '
    '"explanation" is 2 to 4 sentences for a doctor: the main reasons for this value, naming the criteria '
    'that decided it and the facts in the patient note behind them.'
)
JSON_USER = "JSON output:"
VALUE_START = '{"value": "'
EXPLANATION_STOP = ['",', '"}', '"\n']
MAX_EXPLANATION_TOKENS = 350


def explanation_start(value: int) -> str:
    return f'{VALUE_START}{value}", "explanation": "'


def messages(numbered_note: str, trial: dict, matched: dict) -> list:
    """numbered_note: from number_sentences(). matched: the answers of matching.match()."""
    text = tomllib.loads((PROMPTS / "lora_score.toml").read_text(encoding="utf-8"))
    system, user = text["system"].strip(), text["user"].strip()
    if system.count(DIGIT_SYSTEM) != 1 or not user.endswith(DIGIT_USER):
        raise ValueError("prompts/lora_score.toml has changed: the LoRA was trained on the old text")
    values = {
        "patient": numbered_note,
        "title": trial["brief_title"],
        "diseases": ", ".join(trial["diseases_list"]),
        "interventions": ", ".join(trial["drugs_list"]),
        "summary": trial["brief_summary"],
        "predictions": matching_to_text(matched, trial),
    }
    user = user[: -len(DIGIT_USER)] + JSON_USER
    return [
        {"role": "system", "content": system.replace(DIGIT_SYSTEM, JSON_SYSTEM)},
        {"role": "user", "content": PLACEHOLDER.sub(lambda m: values[m[1]], user).strip()},
    ]
