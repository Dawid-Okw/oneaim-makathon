"""Orders a patient's trials cheaply, so that only the best ones get the full check.

The model is called once per patient, to list their conditions. Everything else is
text patterns and word overlap. No trial is removed: the ones that are not checked
keep this order, below the checked ones.
"""

import math
import re
from collections import Counter

SYSTEM = "You read a patient note and extract a short profile used to search for clinical trials. main_condition is the single disease or most likely diagnosis the patient needs a trial for, in 1 to 4 words. If no diagnosis is stated, infer the most likely one. synonyms are other common names for exactly that condition. other_conditions are the patient's further diagnoses. Answer in JSON."
SCHEMA = {
    "type": "object",
    "properties": {
        "main_condition": {"type": "string"},
        "synonyms": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "other_conditions": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    },
    "required": ["main_condition", "synonyms", "other_conditions"],
    "additionalProperties": False,
}


def list_conditions(llm, note: str) -> list:
    """The patient's conditions, most important first."""
    a = llm.json(SYSTEM, note, SCHEMA)
    return list(dict.fromkeys([a["main_condition"], *a["synonyms"], *a["other_conditions"]]))


# --- Age and sex ---------------------------------------------------------------

UNIT = r"\s*(?:-\s*)?(years?|yrs?|y\b|months?|mos?\b|weeks?|days?)?"
NUMBER = r"(\d{1,3})"


def to_years(number: str, unit) -> float:
    unit = (unit or "y").lower()
    factor = 1 / 12 if unit.startswith("mo") else {"w": 1 / 52, "d": 1 / 365}.get(unit[0], 1)
    return float(number) * factor


def patient_age(note: str):
    """In years, or None if the note does not say."""
    m = re.search(r"(\d+(?:\.\d+)?)[\s-]*(?:\w+[\s-]+)?(year|yr|month|week|day|y/?o)s?\b", note[:250], re.I)
    if m:
        return to_years(m[1], m[2])
    m = re.match(r"\s*(\d{2})\s?[MF]\b", note)  # "48 M with ..."
    return float(m[1]) if m else None


def patient_sex(note: str):
    """"F", "M" or None."""
    m = re.match(r"\s*\d{2}\s?([MF])\b", note)
    if m:
        return m[1]
    female = len(re.findall(r"\b(woman|female|girl|lady|she|her)\b", note, re.I))
    male = len(re.findall(r"\b(man|male|boy|gentleman|he|his)\b", note, re.I))
    return None if not female + male else "F" if female > male else "M"


def age_ranges(inclusion: str) -> list:
    """[(from, to)] in years: every age range the inclusion criteria seem to accept."""
    s = inclusion.lower().replace("≥", ">=").replace("≤", "<=")
    # Ages that are not the patient's age at enrolment, and numbers that are no ages.
    s = re.sub(r"(gestational|postnatal|postmenstrual|maternal|caregiver|parent)[^.\n]{0,40}", " ", s)
    s = re.sub(r"[^.\n]{0,40}\b(onset|uln|upper limit|glasgow|consent|assent)\b[^.\n]{0,40}", " ", s)

    ranges, spans = [], []
    for m in re.finditer(NUMBER + UNIT + r"\s*(?:of age)?\s*(?:-|to|and|–|through|until)\s*(?:<=|<)?\s*" + NUMBER + UNIT, s):
        around = s[max(0, m.start() - 30) : m.end() + 15]
        if not re.search(r"\bage|\bold\b|years|yrs", around):
            continue
        if not (m[2] or m[4]) and not re.search(r"\bage", around):
            continue
        unit = m[4] or m[2]
        low, high = to_years(m[1], m[2] or unit), to_years(m[3], unit)
        if low < high <= 120 and (high - low >= 1 or high < 3):
            ranges.append((low, high))
            spans.append(m.span())

    def limits(pattern):
        for m in re.finditer(pattern + r"\s*" + NUMBER + UNIT, s):
            around = s[max(0, m.start() - 25) : m.end() + 12]
            in_range = any(a < m.end() and m.start() < b for a, b in spans)
            if not in_range and re.search(r"\bage|\bold\b", around) and (m[3] or re.search(r"\bage", around)):
                yield to_years(m[2], m[3])

    low = list(limits(r"(>=|>|at least|older than|over|above|minimum(?: age)?(?: of)?|from|greater than(?: or equal to)?)"))
    for m in re.finditer(NUMBER + r"\s*(years?|yrs?|months?)(?: of age| old)?\s*(?:or|and)\s*(?:older|above|over|greater|more)", s):
        low.append(to_years(m[1], m[2]))
    high = list(limits(r"(<=|<|younger than|under|below|less than(?: or equal to)?|up to|maximum(?: age)?(?: of)?)"))
    if not low and not ranges and re.search(r"\badults?\b", s) and not re.search(r"child|adolesc|pediatric", s):
        low.append(18)

    if low and high and min(low) < max(high):
        ranges.append((min(low), max(high)))
    elif low:
        ranges.append((min(low), 200))
    elif high:
        ranges.append((0, max(high)))
    return ranges


CHILD = r"\b(child|children|childhood|pediatric|paediatric|infants?|neonat\w*|newborns?|adolescents?|preterm|premature|toddlers?|kids|youth|school)\b"
NOT_ONLY_CHILD = r"adult|mother|parent|matern|pregnan|labor|deliver|caregiver"
PREGNANCY = r"pregnan|postpartum|post-partum|gestation|preeclamp|pre-eclamp|cesarean|caesarean|labou?r\b|antenatal|prenatal|perinatal|obstetric|breastfeed|lactat"
FEMALE = r"\b(women|woman|female|females|pregnan\w*|postmenopausal|ovarian|uterine|endometri\w*|cervical cancer|cervix)\b"
MALE = r"\b(men|male|males|prostat\w*|testic\w*|erectile)\b"


def demographics_mismatch(note: str, trial: dict) -> bool:
    """True if the trial is clearly for another age group or sex."""
    age, sex = patient_age(note), patient_sex(note)
    title = trial["brief_title"].lower()
    ranges = age_ranges(trial["inclusion_criteria"])
    if age is not None:
        fits = any(low <= age < high + 1 for low, high in ranges)
        if ranges and not fits:
            return True
        if age >= 18 and not fits and re.search(CHILD, title) and not re.search(NOT_ONLY_CHILD, title):
            return True
    about = " ; ".join([trial["brief_title"], *trial["diseases_list"]]).lower()
    if re.search(PREGNANCY, about) and not re.search(PREGNANCY + r"|g\dp\d|amenorrh|trimester|weeks", note.lower()):
        return True
    if sex == "M":
        return bool(re.search(FEMALE, title)) and not re.search(r"\bmen\b|\bmale|partner", title)
    if sex == "F":
        return bool(re.search(MALE, title)) and not re.search(r"women|female", title)
    return False


# --- Disease match -------------------------------------------------------------

IGNORED = set("a an and or of the in with to for on by from at vs versus study trial effect effects efficacy safety evaluation evaluate treatment patients patient using use after before during disease disorder syndrome clinical comparison acute chronic therapy who are is".split())


def words(text: str) -> set:
    """Lower case, without filler words and plural endings, cut to 9 letters."""
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in IGNORED or len(w) < 2:
            continue
        for ending in ("ies", "es", "s"):
            if w.endswith(ending) and len(w) > 4 and not w.endswith("ss"):
                w = w[: -len(ending)] + ("y" if ending == "ies" else "")
                break
        out.add(w[:9])
    return out


def ranks(values: list) -> list:
    """0 (lowest) to 1 (highest). Equal values get equal ranks."""
    count, below, rank = Counter(values), 0, {}
    for v in sorted(count):
        rank[v] = (below + count[v] / 2) / len(values)
        below += count[v]
    return [rank[v] for v in values]


class Prefilter:
    def __init__(self, patients: list):
        """patients: the whole cohort. Its trials tell which words are rare."""
        topics = [self.topic(t) for p in patients for t in p["trials"]]
        count = Counter(w for topic in topics for w in topic)
        self.weight = lambda w: math.log(1 + len(topics) / (1 + count[w]))

    @staticmethod
    def topic(trial: dict) -> set:
        return words(" ; ".join([trial["brief_title"], *trial["diseases_list"]]))

    def share(self, wanted: set, found: set) -> float:
        """How much of wanted is in found, from 0 to 1. Rare words count more."""
        # Sorted, because adding floats in another order can change the last digit
        # and so break ties between trials.
        total = sum(self.weight(w) for w in sorted(wanted))
        return sum(self.weight(w) for w in sorted(wanted & found)) / total if total else 0.0

    def signals(self, note: str, conditions: list, trial: dict) -> list:
        topic = self.topic(trial)
        body = topic | words(trial["brief_summary"]) | words(trial["inclusion_criteria"])
        patient = words(note).union(*(words(c) for c in conditions))
        match = [self.share(words(c), topic) for c in conditions]
        return [
            match[0] if match else 0.0,  # main condition
            max(match[:3], default=0.0),  # best of the first three
            sum(m / (i + 1) for i, m in enumerate(match)),  # all, later ones count less
            self.share(words(conditions[0]), body) if conditions else 0.0,  # anywhere
            self.share(words(trial["brief_title"]), patient),  # title fits the patient
            self.share(words(" ".join(trial["diseases_list"])), patient),  # diseases fit
        ]

    def order(self, patient: dict, conditions: list) -> list:
        """The patient's trials, most promising first. Uses no labels."""
        note, trials = patient["patient"], patient["trials"]
        columns = zip(*(self.signals(note, conditions, t) for t in trials))
        scores = [sum(r) / len(r) for r in zip(*(ranks(list(c)) for c in columns))]
        # The match is never above 1, so a mismatch always sends a trial to the end.
        scores = [s - 2 * demographics_mismatch(note, t) for s, t in zip(scores, trials)]
        best = sorted(range(len(trials)), key=lambda i: -scores[i])
        return [trials[i] for i in best]
