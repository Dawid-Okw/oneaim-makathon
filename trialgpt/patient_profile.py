"""The patient profile a doctor checks before the trials are filtered: age, sex,
conditions, symptoms and family history, each with the text of the note that supports it.

Two calls per patient:
  1. extract: the filter's own call (prefilter.py), unchanged. It decides the conditions.
  2. explain: adds evidence and reasoning to those conditions, and age, sex, symptoms and
     family history.
So nothing written for the doctor can change the conditions the filter searches for. The
second call only fills in age or sex where the text patterns of the filter find none.

    profile = create_profile(llm, note)          # show this in the UI
    order = sorter.order(patient, **filter_input(profile))   # after the doctor's changes
"""

import re

from trialgpt.prefilter import MAX_CONDITIONS, extract_conditions, find_age, patient_sex

SYSTEM = """You help a doctor check what was extracted from a patient note. You get the note and a numbered list of conditions. The doctor compares every entry with the note, so each one needs its exact source. Use only the note. Every evidence is a short passage of at most 20 words, copied word for word.

conditions: one entry for every number in the list.
- evidence: the 1 or 2 passages that support the condition best. If the note names the condition, quote that place. If it does not, quote the strongest signs that point to it: symptoms, examination findings, lab values or scans. Leave the list empty only if nothing in the note points to it.
- reasoning: one short sentence on how the evidence leads to this condition. If it does not, say so.
- named_as: the exact words in your evidence that name this condition, also as an abbreviation or another word form, for example "CKD" or "asthmatic". Symptoms, measurements and test results are not names: for kidney failure concluded from "creatinine 5.1", leave it empty.
- basis: "stated" if named_as has the name. "inferred" if the condition was concluded from signs, even if the note never mentions it. "unsupported" only if it belongs to a relative, the note denies it, or nothing in the note points to it.

sex: with the passage that shows it. "unknown" if the note does not show it.
age_years: the age in years, or null if the note does not say.
symptoms: the complaints and abnormal signs this patient has, most important first, each with its passage. Each entry is something wrong with the patient. Leave out what the note denies or calls normal, what relatives have, and the conditions from the list.
family_history: every illness the note reports for a blood relative of the patient, with the relative, for example "mother", and the passage. Leave the list empty if the note reports none.

Answer in JSON."""

SEX = {"female": "F", "male": "M"}


def record(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def schema(n_conditions: int) -> dict:
    """Forces one answer per condition, by its number."""
    text = {"type": "string"}
    condition = record(
        evidence={"type": "array", "items": text, "maxItems": 2},
        reasoning=text,
        named_as=text,
        basis={"type": "string", "enum": ["stated", "inferred", "unsupported"]},
    )
    return record(
        conditions=record(**{str(i): condition for i in range(n_conditions)}),
        sex=record(evidence=text, value={"type": "string", "enum": [*SEX, "unknown"]}),
        age_years={"type": ["number", "null"]},
        symptoms={"type": "array", "items": record(name=text, evidence=text), "maxItems": 12},
        family_history={"type": "array", "items": record(name=text, relative=text, evidence=text), "maxItems": 8},
    )


def locate(note: str, quotes: list) -> list:
    """[{"text", "start", "end"}] with text == note[start:end]. Quotes that are not in
    the note are dropped, so the UI never shows invented evidence."""
    found = []
    for quote in quotes:
        parts = quote.strip(" \t\n\"'“”.,;:…").split()
        if not parts:
            continue
        m = re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, parts)) + r"(?!\w)", note, re.I)
        if m and not any(f["start"] == m.start() and f["end"] == m.end() for f in found):
            found.append({"text": m[0], "start": m.start(), "end": m.end()})
    return found


def create_profile(llm, note: str, max_conditions: int = MAX_CONDITIONS) -> dict:
    """Always returns a profile, unless the server is down. If the first call gives no
    usable answer, the profile has no conditions and "error" says why."""
    try:
        extracted = extract_conditions(llm, note, max_conditions)
    except ValueError as e:
        nothing = {"main_condition": "", "synonyms": [], "other_conditions": []}
        profile = explain(llm, note, nothing)
        return profile | {"error": f"No conditions: {e}"}
    return explain(llm, note, extracted)


def explain(llm, note: str, extracted: dict) -> dict:
    """extracted: the answer of extract_conditions(). If this call fails, the profile
    still has all conditions, unexplained and marked for review."""
    names = [n for n in dict.fromkeys([extracted["main_condition"], *extracted["other_conditions"]]) if n]
    listed = "\n".join(f"{i}. {name}" for i, name in enumerate(names))
    error = None
    try:
        answer = llm.json(SYSTEM, f"Patient note:\n{note}\n\nConditions:\n{listed}", schema(len(names)))
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        answer = {"conditions": {}, "sex": {"evidence": "", "value": "unknown"}, "age_years": None, "symptoms": [], "family_history": []}

    conditions = []
    for i, name in enumerate(names):
        a = answer["conditions"].get(str(i), {"evidence": [], "reasoning": "", "named_as": "", "basis": None})
        synonyms = [] if i else list(dict.fromkeys(extracted["synonyms"]))
        evidence = locate(note, a["evidence"])
        # Models call a condition "stated" too easily, so they have to show its name.
        named = [x["text"] for e in evidence for x in locate(e["text"], [a["named_as"]])]
        basis = "inferred" if a["basis"] == "stated" and not named else a["basis"]
        conditions.append({
            "name": name,
            "role": "other" if i else "main",
            "synonyms": synonyms,
            "basis": basis,  # "stated", "inferred", "unsupported", or None if not explained
            "named_as": named[0] if basis == "stated" else None,  # "HTN" for hypertension
            "reasoning": a["reasoning"],
            "evidence": evidence,
            "needs_review": basis != "stated",
        })

    # Age and sex: the filter's text patterns come first, so that they filter as before.
    # The model fills gaps, and a disagreement is marked.
    age, span = find_age(note)
    age_text = ""
    if span:
        old = re.match(r"[\s-]*old\b", note[span[1] :], re.I)  # "46-year" -> "46-year-old"
        age_text = note[span[0] : span[1] + (old.end() if old else 0)]
    model_age = answer["age_years"]
    short = re.match(r"\s*(?:An?\s+)?\d{1,3}\s?y/?o\s+([MF])\b", note)  # "A 75 yo M", unknown to patient_sex()
    sex, model_sex = patient_sex(note) or (short[1] if short else None), SEX.get(answer["sex"]["value"])
    return {
        "age": {
            "value": age if age is not None else model_age,  # in years, 0.5 = 6 months
            "evidence": locate(note, [age_text]),
            "needs_review": age is None or (model_age is not None and abs(age - model_age) >= 1),
        },
        "sex": {
            "value": sex or model_sex,  # "F", "M" or None
            "evidence": locate(note, [answer["sex"]["evidence"]]) if model_sex else [],
            "needs_review": not (sex or model_sex) or bool(sex and model_sex and sex != model_sex),
        },
        "conditions": conditions,
        "symptoms": [
            {"name": s["name"], "evidence": evidence, "needs_review": not evidence}
            for s in answer["symptoms"] for evidence in [locate(note, [s["evidence"]])]
        ],
        "family_history": [
            {"name": h["name"], "relative": h["relative"], "evidence": evidence, "needs_review": not evidence}
            for h in answer["family_history"] for evidence in [locate(note, [h["evidence"]])]
        ],
        "error": error,  # why conditions or explanations are missing, or None
    }


def filter_input(profile: dict) -> dict:
    """What the filter needs from a profile, after the doctor's changes."""
    listed = sorted(profile["conditions"], key=lambda c: c["role"] != "main")
    names = [n for c in listed[:1] for n in (c["name"], *c.get("synonyms", []))]
    names += [c["name"] for c in listed[1:]]
    return {
        "conditions": list(dict.fromkeys(names)),
        "age": profile["age"]["value"],
        "sex": profile["sex"]["value"],
    }
