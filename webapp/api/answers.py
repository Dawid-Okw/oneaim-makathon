"""Model answers that are already calculated, so that no trial is checked twice.

The model runs at temperature 0: the same input gives the same kind of answer. So an answer is
stored under a hash of everything the model saw (note, trial text, prompts, model, LoRA). If
any of it changes, the hash changes and the model is asked again. Filters and the profile are
not part of the input of a trial's check, so changing them keeps all answers.

Where answers come from, newest first:
    memory   every answer since the backend started
    disk     webapp/cache/, only for the public example patients. Other notes are never written
    saved    the saved runs (demo/replays/, webapp/runs/) and the experiments on TREC 2021

    python webapp/api/answers.py      # once, after new experiments: collects their LoRA scores
"""

import gzip
import hashlib
import json
import sqlite3
import sys
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import config, fetch_trials

import pipeline as P

from trialgpt import aggregation, lora_score, matching, patient_profile, prefilter

MODEL = P.resolve("medgemma-26b")
BENCHMARK = config.ROOT / "benchmarks" / "trec_2021_medgemma-26b_v0"
PROFILES = config.ROOT / "results" / "profiles_medgemma-26b.json"
SCORES = config.DATA / "known_scores.json.gz"
DISK = config.WEBAPP / "cache" / "answers.sqlite"
KEEP = 20_000  # answers in memory
_code = "".join(Path(m.__file__).read_text(encoding="utf-8") for m in (matching, aggregation))


# --- Keys: a hash of everything the model saw ----------------------------------------

def key(kind: str, *parts) -> str:
    return hashlib.sha256(json.dumps([kind, MODEL, *parts], ensure_ascii=False).encode()).hexdigest()


def profile_key(note: str) -> str:
    return key("profile", note, prefilter.SYSTEM, patient_profile.SYSTEM)


def match_key(prompts, numbered: str, trial: dict, size) -> str:
    """size: criteria per call for long lists, None for everything in one call"""
    asked = []
    for part in ("inclusion", "exclusion"):
        criteria = matching.split_criteria(trial[f"{part}_criteria"])
        asked.append(matching.get_matching_prompt(prompts, trial, part, criteria, numbered) if criteria else None)
    return key("match", asked, size)


def score_key(messages: list, adapters: list) -> str:
    return key("score", messages, adapters)


def explanation_key(messages: list, value: int, adapter: str) -> str:
    return key("explanation", messages, value, adapter)


def adapter_name(patient) -> str:
    """The LoRA a patient is ranked with, as in pipeline.Model.adapter_ids()."""
    return f"fold{P.folds()[patient]}" if patient in P.folds() else "final"


# --- Already calculated before -------------------------------------------------------

def chunk_size(trial: dict):
    from api.matching import LONG
    from trialgpt import chunked

    return LONG if "meta" in trial and chunked.has_long_list(trial, LONG) else None


@lru_cache(8)
def saved(patient: str) -> dict:
    """{key: answer} for one example patient."""
    note, prompts, name = P.examples()[patient], P.Prompts("trialgpt"), adapter_name(patient)
    numbered, out = matching.number_sentences(note), {}

    def add(trial, matched, p=None, explanation=None, value=None):
        k = match_key(prompts, numbered, trial, chunk_size(trial))
        if k in out and out[k] != matched:
            return  # an earlier source has another answer: its score belongs to that one
        out[k] = matched
        if p:
            messages = lora_score.messages(numbered, trial, matched)
            out.setdefault(score_key(messages, [name]), p)
            if explanation:
                value = max(range(3), key=p.__getitem__) if value is None else value
                out.setdefault(explanation_key(messages, value, name), explanation)

    # Saved runs first: they are complete, so a repeated search needs no model at all.
    for path in (config.RUNS / "research" / f"{patient}.json", config.DEMO_REPLAYS / f"{patient}.json",
                 config.RUNS / "germany" / f"{patient}.json"):
        if not path.exists():
            continue
        events = json.loads(path.read_text(encoding="utf-8"))["events"]
        profile = events[0][2]
        if profile["conditions"] and isinstance(profile["conditions"][0], dict):
            out.setdefault(profile_key(note), profile)
        texts = {v["trial_id"]: v["text"] for kind, _, v in events if kind == "explanation"}
        for kind, _, v in events:
            if kind == "trial" and "matching" in v:
                add(v["trial"], v["matching"], v.get("p"), texts.get(v["trial"]["NCTID"]))

    if patient in P.folds():  # the experiments, on TREC 2021
        fingerprint = json.loads((BENCHMARK / "config.json").read_text(encoding="utf-8"))
        code = hashlib.sha256(_code.encode()).hexdigest()[:12]
        if fingerprint["model"] == MODEL and fingerprint["prompt_text"] == prompts.fingerprint() and fingerprint["prompt_code"] == code:
            trials = {t["NCTID"]: t for t in P.database()}
            scores = fetch_trials.load(SCORES).get(patient, {}) if SCORES.exists() else {}
            with gzip.open(BENCHMARK / "predictions.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    if f'"{patient}"' in line[:60]:
                        r = json.loads(line)
                        add(trials[r["trial_id"]], r["matching"], **scores.get(r["trial_id"], {}))
    if profile_key(note) not in out and PROFILES.exists():
        for r in json.loads(PROFILES.read_text(encoding="utf-8")):
            if r["patient_id"] == patient:
                out[profile_key(note)] = r["profile"]
    return out


# --- The store -------------------------------------------------------------------------

_memory, _lock = OrderedDict(), threading.Lock()


def _disk() -> sqlite3.Connection:
    DISK.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DISK, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return db


class Answers:
    """The answers for one note. fresh: ignore earlier ones, but store the new ones."""

    def __init__(self, note: str, fresh: bool = False):
        self.patient, self.fresh, self._new = P.known_patient(note), fresh, set()

    def get(self, k: str):
        if self.fresh and k not in self._new:
            return None
        with _lock:
            if k in _memory:
                _memory.move_to_end(k)
                return _memory[k]
            if self.patient and DISK.exists():
                db = _disk()
                try:
                    row = db.execute("SELECT value FROM answers WHERE key = ?", (k,)).fetchone()
                finally:
                    db.close()
                if row:
                    return json.loads(row[0])
            return saved(self.patient).get(k) if self.patient else None

    def put(self, k: str, value) -> None:
        with _lock:
            self._new.add(k)
            _memory[k] = value
            while len(_memory) > KEEP:
                _memory.popitem(last=False)
            if self.patient:
                db = _disk()
                try:
                    with db:
                        db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)", (k, json.dumps(value, ensure_ascii=False)))
                finally:
                    db.close()


# --- Collect the LoRA scores of the experiments ------------------------------------------

def collect() -> None:
    """Scores and explanations of modal_lora_explain.py ("value_first"): the same prompt, model
    and LoRA as the app. They belong to the criterion answers in benchmarks/."""
    from trialgpt.data import load_cohort

    runs = config.ROOT / "results" / "trec_2021_medgemma-26b_lora_v1_explain"
    own = {t["NCTID"]: t for p in load_cohort("trec_2021") for t in p["trials"]}
    same = {t["NCTID"] for t in P.database() if own.get(t["NCTID"]) == t}
    out, left_out = {}, 0
    for k in range(5):
        read = lambda name: json.loads((runs / f"fold{k}_{name}.json").read_text(encoding="utf-8"))
        texts = {(r["patient_id"], r["trial_id"]): r for r in read("json")}
        for r in read("value_first"):
            patient, trial = r["patient_id"], r["trial_id"]
            if P.folds()[patient] != k:
                raise ValueError(f"{patient} was scored by fold {k}, but the app uses fold {P.folds()[patient]}")
            if trial not in same:  # another cohort has another version of the text
                left_out += 1
                continue
            entry = {"p": r["p"]}
            if t := texts.get((patient, trial)):
                entry |= {"explanation": t["explanation"], "value": int(t["value"])}
            out.setdefault(patient, {})[trial] = entry
    fetch_trials.save(SCORES, out)
    print(f"{sum(map(len, out.values())):,} scores of {len(out)} patients saved in {SCORES}, {left_out} left out")


if __name__ == "__main__":
    collect()
