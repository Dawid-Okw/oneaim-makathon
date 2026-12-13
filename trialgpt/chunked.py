"""Matching that cannot answer the wrong criterion.

With many criteria in one call, the model sometimes skips a line: from there on, every
answer belongs to the next criterion. Two changes prevent that:

1. Every answer starts with the first words of its criterion. The answer format forces
   the right words, so the model always has the line it is judging in front of it.
2. One call answers at most `size` criteria. It still shows the whole list, so that list
   items can be read together with the line that introduces them.

Trials with only short lists do not need this: see has_long_list().

The prompts in prompts/ are used as they are, and the result has the same form and the
same criterion numbers as matching.match().
"""

from trialgpt.matching import LABELS, get_matching_prompt, split_criteria

INSTRUCTION = """

Answer only criteria {first} to {last} in this reply. Begin the list of each criterion with the first words of that criterion, copied exactly, followed by the three elements: "{first}": ["first words of criterion {first}", "element 1", [element 2], "element 3"]. Judge exactly the criterion whose words you copied, not the one before or after it."""


def has_long_list(trial: dict, size: int) -> bool:
    return any(len(split_criteria(trial[f"{k}_criteria"])) > size for k in ("inclusion", "exclusion"))


def first_words(criterion: str, n: int = 8) -> str:
    return " ".join(criterion.split()[:n])[:80].strip()


def answer_schema(inc_exc: str, criteria: list, numbers: list) -> dict:
    """Forces [first words of the criterion, reasoning, sentence ids, label]."""
    return {
        "type": "object",
        "properties": {
            str(i): {
                "type": "array",
                "prefixItems": [
                    {"type": "string", "enum": [first_words(criteria[i])]},
                    {"type": "string"},
                    {"type": "array", "items": {"type": "integer"}},
                    {"type": "string", "enum": LABELS[inc_exc]},
                ],
                "minItems": 4,
                "maxItems": 4,
            }
            for i in numbers
        },
        "required": [str(i) for i in numbers],
        "additionalProperties": False,
    }


def match(llm, prompts, patient: str, trial: dict, size: int) -> dict:
    """Like matching.match(), with at most `size` criteria per call."""
    results = {}
    for inc_exc in ("inclusion", "exclusion"):
        criteria = split_criteria(trial[f"{inc_exc}_criteria"])
        results[inc_exc] = {}
        if not criteria:
            continue
        system, user = get_matching_prompt(prompts, trial, inc_exc, criteria, patient)
        for start in range(0, len(criteria), size):
            numbers = list(range(start, min(start + size, len(criteria))))
            instruction = INSTRUCTION.format(first=numbers[0], last=numbers[-1])
            answer = llm.json(system, user + instruction, answer_schema(inc_exc, criteria, numbers))
            for i in numbers:
                value = answer.get(str(i))
                if not (
                    isinstance(value, list) and len(value) == 4
                    and value[0] == first_words(criteria[i]) and value[3] in LABELS[inc_exc]
                ):
                    raise ValueError(f"bad answer for {inc_exc} criterion {i}: {value!r}")
                results[inc_exc][str(i)] = value[1:]
    return results
