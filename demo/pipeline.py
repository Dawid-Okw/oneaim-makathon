"""The demo pipeline: one patient note against the whole trial database.

    Read     one call: the patient's conditions (trialgpt/prefilter.py)
    Filter   no call: age/sex rules and word overlap pick the best TOP trials
    Match    two calls per trial: inclusion and exclusion criteria (trialgpt/matching.py)
    Rank     one call per trial: the LoRA's 0/1/2 answer (prompts/lora_score.toml),
             or, without an adapter on the server, TrialGPT's R/E call and formula

Same code and prompts as the experiments, so the demo shows the real system.
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trialgpt import aggregation, matching  # noqa: E402
from trialgpt.data import load_labels  # noqa: E402
from trialgpt.llm import LLM  # noqa: E402
from trialgpt.models import resolve  # noqa: E402
from trialgpt.patient_profile import create_profile, filter_input  # noqa: E402
from trialgpt.prefilter import Prefilter, demographics_mismatch  # noqa: E402
from trialgpt.prompts import PLACEHOLDER, PROMPTS, Prompts  # noqa: E402
from trialgpt.ranker import assign_folds  # noqa: E402

COHORTS = ["sigir", "trec_2021", "trec_2022"]
TOP = 75
LABEL_NAMES = {0: "irrelevant", 1: "excluded", 2: "eligible"}


# --- Data ---------------------------------------------------------------------

@lru_cache(1)
def database() -> list:
    """Every trial of every cohort's candidate lists, once each, sorted by id."""
    trials = {}
    for cohort in COHORTS:
        with open(ROOT / "dataset" / cohort / "retrieved_trials.json", encoding="utf-8") as f:
            for entry in json.load(f):
                for label in ("0", "1", "2"):
                    for t in entry.get(label, []):
                        trials.setdefault(t["NCTID"], t)
    return sorted(trials.values(), key=lambda t: t["NCTID"])


import trialgpt.prefilter as _prefilter  # noqa: E402

# The filter turns every trial's text into words on each run. Cached, a second patient
# takes a few seconds instead of half a minute. The cached values are only read, never changed.
for _name in ("words", "age_ranges", "patient_age", "patient_sex"):
    setattr(_prefilter, _name, lru_cache(maxsize=None)(getattr(_prefilter, _name)))


@lru_cache(1)
def sorter() -> Prefilter:
    return Prefilter([{"trials": database()}])


@lru_cache(1)
def warm_up() -> None:
    """Fills the word cache, so the first patient on stage is fast too."""
    filter_trials("A 50 year old man with hypertension.", from_old_read({"conditions": ["hypertension"]}))


@lru_cache(1)
def examples() -> dict:
    """Preset patients: {patient_id: note}. Never TREC 2022, the final test."""
    out = {}
    for cohort in ("trec_2021", "sigir"):
        with open(ROOT / "dataset" / cohort / "queries.jsonl", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                out[q["_id"]] = q["text"]
    return out


@lru_cache(1)
def all_labels() -> dict:
    """Ground truth for the preset patients, to show next to the results. Never used
    by the pipeline itself, and never for TREC 2022."""
    return load_labels("trec_2021") | load_labels("sigir")


def known_patient(note: str):
    """The id of a preset patient whose note this is, else None."""
    note = " ".join(note.split())
    for pid, text in examples().items():
        if " ".join(text.split()) == note:
            return pid
    return None


@lru_cache(1)
def folds() -> dict:
    with open(ROOT / "dataset" / "trec_2021" / "queries.jsonl", encoding="utf-8") as f:
        ids = [json.loads(line)["_id"] for line in f]
    return assign_folds(ids)


# --- Model calls ----------------------------------------------------------------

class Model:
    """The llama.cpp server: chat calls through LLM, the LoRA score through its
    native /completion endpoint. Adapters are loaded off (--lora-init-without-apply)
    and switched on only for the score."""

    def __init__(self, base_url: str, model: str = "medgemma-26b"):
        self.llm = LLM(resolve(model), base_url)
        self.native = base_url.rstrip("/").removesuffix("/v1")
        key = os.environ.get("VLLM_API_KEY", "local")
        self.http = httpx.Client(base_url=self.native, timeout=600, headers={"Authorization": f"Bearer {key}"})
        self.prompts = Prompts("trialgpt")  # the LoRA was trained on answers to these prompts
        self._adapters = None
        self._digits = None

    def adapters(self) -> list:
        """[{"id", "path"}] loaded on the server; empty: rank with R/E instead."""
        if self._adapters is None:
            try:
                r = self.http.get("/lora-adapters")
                self._adapters = r.json() if r.status_code == 200 else []
            except httpx.HTTPError:
                self._adapters = []
        return self._adapters

    def adapter_ids(self, patient_id) -> list:
        """The adapter that never saw this TREC 2021 patient, else all five (averaged)."""
        found = {}
        for a in self.adapters():
            for fold in range(5):
                if f"fold{fold}_" in a["path"] or f"fold{fold}." in a["path"]:
                    found[fold] = a["id"]
        if patient_id in folds() and folds()[patient_id] in found:
            return [found[folds()[patient_id]]]
        return list(found.values()) or [a["id"] for a in self.adapters()]

    def digits(self) -> list:
        if self._digits is None:
            self._digits = [self.http.post("/tokenize", json={"content": c}).json()["tokens"][0] for c in "012"]
        return self._digits

    def lora_score(self, note: str, trial: dict, matched: dict, ids: list) -> list:
        """Chances of 0 (irrelevant), 1 (excluded), 2 (eligible), averaged over ids."""
        import tomllib

        text = tomllib.loads((PROMPTS / "lora_score.toml").read_text(encoding="utf-8"))
        values = {
            "patient": note,
            "title": trial["brief_title"],
            "diseases": ", ".join(trial["diseases_list"]),
            "interventions": ", ".join(trial["drugs_list"]),
            "summary": trial["brief_summary"],
            "predictions": aggregation.matching_to_text(matched, trial),
        }
        user = PLACEHOLDER.sub(lambda m: values[m[1]], text["user"]).strip()
        messages = [{"role": "system", "content": text["system"].strip()}, {"role": "user", "content": user}]
        prompt = self.http.post("/apply-template", json={
            "messages": messages, "chat_template_kwargs": {"enable_thinking": False},
        }).json()["prompt"]
        digits, total = self.digits(), [0.0, 0.0, 0.0]
        for i in ids:
            r = self.http.post("/completion", json={
                "prompt": prompt, "n_predict": 1, "n_probs": 100, "temperature": 0,
                "lora": [{"id": a["id"], "scale": 1.0 if a["id"] == i else 0.0} for a in self.adapters()],
            })
            r.raise_for_status()
            found = {t["id"]: t["logprob"] for t in r.json()["completion_probabilities"][0]["top_logprobs"]}
            lowest = min(found.values())
            z = [max(found.get(t, lowest), -1e3) for t in digits]
            p = [math.exp(v - max(z)) for v in z]
            total = [a + b / sum(p) / len(ids) for a, b in zip(total, p)]
        return total


# --- Pipeline -------------------------------------------------------------------

def read(model: Model, note: str) -> dict:
    """Step 1: Dawid's patient profile (trialgpt/patient_profile.py), two calls. The first
    is the filter's own call and decides the conditions; the second adds evidence quoted
    from the note, age, sex and symptoms for the doctor to check."""
    t = time.time()
    profile = create_profile(model.llm, note)
    profile["seconds"] = round(time.time() - t, 1)
    return profile


def from_old_read(r: dict) -> dict:
    """A profile from the read step of replays saved before the profile existed."""
    plain = lambda name, role, synonyms=(): {"name": name, "role": role, "synonyms": list(synonyms), "basis": None,
                                             "named_as": None, "reasoning": "", "evidence": [], "needs_review": False}
    other = r["other"] if "other" in r else r["conditions"][1:]
    return {
        "age": {"value": r.get("age"), "evidence": [], "needs_review": False},
        "sex": {"value": r.get("sex"), "evidence": [], "needs_review": False},
        "conditions": [plain(r.get("main", r["conditions"][0]), "main", r.get("synonyms", [])),
                       *(plain(c, "other") for c in other)],
        "symptoms": [], "error": None, "seconds": r.get("seconds"),
    }


def filter_trials(note: str, profile: dict, top: int = TOP) -> dict:
    """Step 2: the whole database, best first, for the profile the doctor confirmed.
    No model. The word filter: Dawid's embedding filter needs vectors for all 26,628
    trials and a live encoder for edited conditions; with the LoRA both filters score
    the same on TREC 2021 (0.869 vs 0.868, results/README.md)."""
    t = time.time()
    wanted = filter_input(profile)
    trials = database()
    ordered = sorter().order({"patient": note, "trials": trials}, **wanted)
    wrong_group = sum(demographics_mismatch(note, x, wanted["age"], wanted["sex"]) for x in trials)
    return {"total": len(trials), "wrong_age_or_sex": wrong_group, "top": ordered[:top],
            "seconds": round(time.time() - t, 1)}


def check_trial(model: Model, note: str, trial: dict, ids: list) -> dict:
    """Steps 3 and 4 for one trial."""
    t = time.time()
    numbered = matching.number_sentences(note)
    matched = matching.match(model.llm, model.prompts, numbered, trial)
    out = {"trial": trial, "matching": matched}
    if ids:
        p = model.lora_score(numbered, trial, matched, ids)
        out |= {"p": p, "score": p[1] + 2 * p[2], "verdict": LABEL_NAMES[max(range(3), key=p.__getitem__)]}
    else:
        from trialgpt.scoring import trial_score

        agg = aggregation.aggregate(model.llm, model.prompts, numbered, matched, trial)
        out |= {"aggregation": agg, "score": trial_score({"matching": matched, "aggregation": agg})}
        # Badge only; the ranking uses the score. A criterion that rules the patient out
        # wins, then the relevance score decides between eligible and not relevant.
        ruled_out = any(a[2] == "excluded" for a in matched["exclusion"].values()) or any(
            a[2] == "not included" for a in matched["inclusion"].values())
        relevant = float(agg.get("relevance_score_R", 0)) >= 50
        out["verdict"] = "excluded" if relevant and ruled_out else "eligible" if relevant else "irrelevant"
    out["seconds"] = round(time.time() - t, 1)
    return out


def check_all(model: Model, note: str, trials: list, patient_id=None, workers: int = 32):
    """Yields each trial's result as soon as it is done."""
    ids = model.adapter_ids(patient_id) if model.adapters() else []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(check_trial, model, note, t, ids): t for t in trials}
        for job in as_completed(jobs):
            try:
                yield job.result()
            except Exception as e:  # one failed trial must not stop the demo
                yield {"trial": jobs[job], "error": f"{type(e).__name__}: {e}", "score": -9, "verdict": "failed"}


def sentences(note: str) -> list:
    """The note's sentences, numbered as the model sees them."""
    # Built like matching.number_sentences(), so number i is the sentence the model saw
    # as i. Splitting that function's output on line breaks fails when a sentence has
    # a line break inside, as some notes do.
    from nltk.tokenize import sent_tokenize

    consent = matching.number_sentences("").rsplit("\n", 1)[-1].split(". ", 1)[1]
    return sent_tokenize(note) + [consent]
