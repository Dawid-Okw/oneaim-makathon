"""The two trial sets, their filters, and the order for one patient."""

import re
import threading
from collections import Counter

from api import config  # noqa: F401  (first: makes the demo's modules importable)

import pipeline as P
from trial_categories import HELPS, OTHER

from api import fetch_trials
from trialgpt.prefilter import to_years

CATEGORIES = [*HELPS, *OTHER]
_loading = threading.RLock()
_sets = {}
warming = threading.Event()  # set while the first minute's loading slows everything down


class TrialSet:
    def __init__(self, name: str, label: str, trials: list, meta: dict, fetched: str, top: int):
        self.name, self.label, self.fetched, self.top = name, label, fetched, top
        self.trials, self.meta = trials, meta
        self._sorter = None

    def passes(self, nct: str, filters: dict) -> bool:
        """Several values of one filter mean "any of these"; different filters must all match."""
        m = self.meta[nct]
        wanted = filters.get("countries")
        if wanted and not set(wanted) & set(m["countries"]) and not (filters.get("unknown_country") and not m["countries"]):
            return False
        if filters.get("cities") and not set(filters["cities"]) & set(m["cities"]):
            return False
        if filters.get("categories") and m["category"] not in filters["categories"]:
            return False
        return not filters.get("statuses") or m["status"] in filters["statuses"]

    def count(self, filters: dict) -> int:
        return sum(self.passes(t["NCTID"], filters) for t in self.trials)

    def facets(self) -> dict:
        meta = self.meta.values()
        listed = lambda c: [{"value": v, "count": n} for v, n in c.most_common()]
        kinds = Counter(m["category"] for m in meta)
        return {
            "countries": listed(Counter(c for m in meta for c in m["countries"])),
            "no_country": sum(not m["countries"] for m in meta),
            "cities": listed(Counter(c for m in meta for c in m["cities"])),
            "categories": [{"value": c, "count": kinds[c], "helps": c in HELPS} for c in CATEGORIES if kinds[c]],
            "statuses": listed(Counter(m["status"] for m in meta)),
        }

    def sorter(self) -> tuple:
        """(filter, its name). Embeddings, or shared words if the vectors or torch are missing."""
        with _loading:
            if self._sorter is None:
                self._sorter = self._load_sorter()
            return self._sorter

    def _load_sorter(self) -> tuple:
        if self.name == "research":
            found = P.embedding_filter()
            return (found, "embeddings") if found else (P.word_filter(), "words")
        patients = [{"trials": self.trials}]
        try:
            P.encoder()
            return P.EmbeddingPrefilter(patients, P.EmbeddingPrefilter.load_vectors(fetch_trials.GERMANY_VECTORS)), "embeddings"
        except (ImportError, OSError) as e:
            print(f"No embedding filter, using the word filter: {type(e).__name__}: {e}", flush=True)
            return P.Prefilter(patients), "words"

    def wrong_group(self, note: str, trial: dict, age, sex) -> bool:
        """Wrong age or sex: by the registry's own fields if we have them, and by the text."""
        m = self.meta[trial["NCTID"]]
        if sex and m.get("sex") in ("FEMALE", "MALE") and m["sex"][0] != sex:
            return True
        if age is not None:
            low, high = years(m.get("min_age")), years(m.get("max_age"))
            if (low is not None and age < low) or (high is not None and age >= high + 1):
                return True
        return P.demographics_mismatch(note, trial, age, sex)

    def find(self, note: str, profile: dict, filters: dict, top: int) -> dict:
        """The best trials for the profile the doctor confirmed. The whole set is put in order
        first and filtered before the cut, so a narrow filter still fills all places."""
        wanted = P.filter_input(profile)
        sorter, name = self.sorter()
        if name == "embeddings":
            P.add_vectors(sorter.vectors, wanted["conditions"])
        ordered = sorter.order({"patient": note, "trials": self.trials}, **wanted)
        passed = [t for t in ordered if self.passes(t["NCTID"], filters)]
        fitting = [t for t in passed if not self.wrong_group(note, t, wanted["age"], wanted["sex"])]
        return {"total": len(self.trials), "passed": len(passed), "wrong_age_or_sex": len(passed) - len(fitting),
                "filter": name, "top": fitting[:top]}


def years(text):
    """"18 Years" -> 18.0, None if the registry has no limit."""
    m = re.match(r"(\d+)\s*(\w+)", text or "")
    return to_years(m[1], m[2]) if m else None


def _research() -> TrialSet:
    saved = fetch_trials.load(fetch_trials.RESEARCH)
    return TrialSet("research", "Research dataset", P.database(), saved["trials"], saved["fetched"], P.TOP)


def _germany() -> TrialSet:
    saved = fetch_trials.load(fetch_trials.GERMANY)
    meta = {t["NCTID"]: t["meta"] for t in saved["trials"]}
    return TrialSet("germany", "Recruiting in Germany", saved["trials"], meta, saved["fetched"], 25)


def get(name: str) -> TrialSet:
    with _loading:  # two requests at once must not load the same set twice
        if name not in _sets:
            _sets[name] = {"germany": _germany, "research": _research}[name]()
        return _sets[name]


def refresh_germany() -> TrialSet:
    fetch_trials.germany()
    with _loading:
        _sets.pop("germany", None)
        return get("germany")


def warm_up() -> None:
    """Fills the word caches, so that the first patient is fast."""
    profile = P.from_old_read({"conditions": ["hypertension"]})
    try:
        for name in ("germany", "research"):
            get(name).find("A 50 year old man with hypertension.", profile, {}, 1)
        print("Ready: both trial sets are loaded.", flush=True)
    finally:
        warming.clear()
