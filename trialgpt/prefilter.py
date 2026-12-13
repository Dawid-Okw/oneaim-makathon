"""Orders a patient's trials cheaply, so that only the best ones get the full check.

The model is called once per patient, to list their conditions. EmbeddingPrefilter (the
default) compares them with the trials by meaning, Prefilter by shared words. Both find
the wrong age or sex with text patterns. No trial is removed: the ones that are not checked
keep this order, below the checked ones.
"""

import math
import re
from collections import Counter

SYSTEM = "You read a patient note and extract a short profile used to search for clinical trials. main_condition is the single disease or most likely diagnosis the patient needs a trial for, in 1 to 4 words. If no diagnosis is stated, infer the most likely one. synonyms are other common names for exactly that condition. other_conditions are the patient's further diagnoses. Answer in JSON."
# Without a limit, the model sometimes never ends an entry. Real names are far shorter.
MAX_NAME = 80
NAME = {"type": "string", "maxLength": MAX_NAME}
# At a limit of 6, the model squeezed the rest of a long history into the last entry.
MAX_CONDITIONS = 20


def schema(max_conditions: int = MAX_CONDITIONS) -> dict:
    """max_conditions: how many other_conditions, besides main_condition and synonyms"""
    return {
        "type": "object",
        "properties": {
            "main_condition": NAME,
            "synonyms": {"type": "array", "items": NAME, "maxItems": 5},
            "other_conditions": {"type": "array", "items": NAME, "maxItems": max_conditions},
        },
        "required": ["main_condition", "synonyms", "other_conditions"],
        "additionalProperties": False,
    }


def extract_conditions(llm, note: str, max_conditions: int = MAX_CONDITIONS) -> dict:
    """{"main_condition", "synonyms", "other_conditions"}. Tries twice, then raises
    ValueError. The second try is less strict: at temperature 0 it would repeat itself."""
    try:
        return check_names(llm.json(SYSTEM, note, schema(max_conditions)))
    except ValueError:  # also: cut off, or no valid JSON
        return check_names(llm.json(SYSTEM, note, schema(max_conditions), temperature=0.5))


def check_names(answer: dict) -> dict:
    names = [answer["main_condition"], *answer["synonyms"], *answer["other_conditions"]]
    if any(len(n) >= MAX_NAME for n in names):
        raise ValueError("a condition reached the length limit, so it is probably cut off")
    return answer


def list_conditions(llm, note: str, max_conditions: int = MAX_CONDITIONS) -> list:
    """The patient's conditions, most important first."""
    a = extract_conditions(llm, note, max_conditions)
    return list(dict.fromkeys([a["main_condition"], *a["synonyms"], *a["other_conditions"]]))


# --- Age and sex ---------------------------------------------------------------

UNIT = r"\s*(?:-\s*)?(years?|yrs?|y\b|months?|mos?\b|weeks?|days?)?"
NUMBER = r"(\d{1,3})"


def to_years(number: str, unit) -> float:
    unit = (unit or "y").lower()
    factor = 1 / 12 if unit.startswith("mo") else {"w": 1 / 52, "d": 1 / 365}.get(unit[0], 1)
    return float(number) * factor


def find_age(note: str) -> tuple:
    """(age in years, (start, end) of the text that says so), or (None, None)"""
    m = re.search(r"(\d+(?:\.\d+)?)[\s-]*(?:\w+[\s-]+)?(year|yr|month|week|day|y/?o)s?\b", note[:250], re.I)
    if m:
        return to_years(m[1], m[2]), m.span()
    m = re.match(r"\s*(\d{2})\s?[MF]\b", note)  # "48 M with ..."
    return (float(m[1]), m.span()) if m else (None, None)


def patient_age(note: str):
    """In years, or None if the note does not say."""
    return find_age(note)[0]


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


def demographics_mismatch(note: str, trial: dict, age=None, sex=None) -> bool:
    """True if the trial is clearly for another age group or sex. Age (in years) and sex
    ("F" or "M") are read from the note if they are not given."""
    age = patient_age(note) if age is None else age
    sex = sex or patient_sex(note)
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

    def order(self, patient: dict, conditions: list, age=None, sex=None) -> list:
        """The patient's trials, most promising first. Uses no labels. Age and sex are
        read from the note unless they are given (a profile checked by a doctor)."""
        note, trials = patient["patient"], patient["trials"]
        columns = zip(*(self.signals(note, conditions, t) for t in trials))
        scores = [sum(r) / len(r) for r in zip(*(ranks(list(c)) for c in columns))]
        # The match is never above 1, so a mismatch always sends a trial to the end.
        scores = [s - 2 * demographics_mismatch(note, t, age, sex) for s, t in zip(scores, trials)]
        best = sorted(range(len(trials)), key=lambda i: -scores[i])
        return [trials[i] for i in best]


# --- The default: compare meanings instead of words -------------------------------


class MissingVectors(Exception):
    """A text has no vector yet: prefilter/embed_short.py has to run first."""


class EmbeddingPrefilter(Prefilter):
    """Like Prefilter, but compares the MedCPT vectors of short texts: each condition of the
    patient with the title and each target disease of the trial. So synonyms match, and
    the note itself is not used, because vectors miss negations ("denies asthma").
    Age and sex are checked in the same way."""

    def __init__(self, patients: list, vectors: dict):
        """vectors: {text: vector of length 1}, see load_vectors()"""
        super().__init__(patients)  # for patients without conditions
        self.vectors = vectors

    @staticmethod
    def load_vectors(path) -> dict:
        import numpy as np  # not installed on the Modal GPUs, which do not filter

        with np.load(path) as saved:
            return dict(zip(saved["texts"].tolist(), saved["vectors"].astype(np.float32)))

    def similarity(self, conditions: list, texts: list):
        """One row per condition, one column per text."""
        import numpy as np

        missing = [t for t in [*conditions, *texts] if t not in self.vectors]
        if missing:
            raise MissingVectors(missing[0])
        rows, columns = (np.array([self.vectors[t] for t in x]) for x in (conditions, texts))
        return rows @ columns.T

    def signals(self, note: str, conditions: list, trial: dict) -> list:
        if not conditions:
            return super().signals(note, conditions, trial)
        title = self.similarity(conditions, [trial["brief_title"]])[:, 0]
        diseases = self.similarity(conditions, trial["diseases_list"] or [trial["brief_title"]])
        match = diseases.max(axis=1)  # each condition with its closest target disease
        signals = [
            match[0],  # main condition
            match[:3].max(),  # best of the first three
            sum(m / (i + 1) for i, m in enumerate(match)),  # all, later ones count less
            diseases.max(axis=0).mean(),  # are all target diseases covered by the patient?
            title[0],  # title and main condition
            title[:3].max(),  # title and the best of the first three
        ]
        return [round(float(s), 4) for s in signals]  # so that tiny differences stay ties
