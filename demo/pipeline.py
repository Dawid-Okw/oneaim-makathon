"""The demo pipeline: one patient note against the whole trial database.

    Read     one call: the patient's conditions (trialgpt/prefilter.py)
    Filter   no call: age/sex rules and the embedding filter pick the best TOP trials
    Match    two calls per trial: inclusion and exclusion criteria (trialgpt/matching.py)
    Rank     one call per trial: the LoRA's 0/1/2 answer as JSON (trialgpt/lora_score.py),
             or, without an adapter on the server, TrialGPT's R/E call and formula
    Explain  one call for each of the 10 best trials: the JSON's explanation

Same code, prompts and settings as the final test run (modal_final_score.py), but over the
whole database instead of each patient's candidate list.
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

from trialgpt import aggregation, lora_score, matching  # noqa: E402
from trialgpt.data import load_labels  # noqa: E402
from trialgpt.llm import LLM  # noqa: E402
from trialgpt.models import resolve  # noqa: E402
from trialgpt.patient_profile import create_profile, filter_input  # noqa: E402
from trialgpt.prefilter import EmbeddingPrefilter, Prefilter, demographics_mismatch  # noqa: E402
from trialgpt.prompts import Prompts  # noqa: E402
from trialgpt.ranker import assign_folds  # noqa: E402

COHORTS = ["sigir", "trec_2021", "trec_2022"]
TOP = 75
EXPLAINED = 10  # trials with an explanation
VECTORS = ROOT / "prefilter" / "cache" / "demo_short.npz"  # from demo/embed_trials.py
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
def word_filter() -> Prefilter:
    return Prefilter([{"trials": database()}])


@lru_cache(1)
def embedding_filter():
    """The filter of the final system, or None if its vectors or torch are missing."""
    try:
        encoder()
        return EmbeddingPrefilter([{"trials": database()}], EmbeddingPrefilter.load_vectors(VECTORS))
    except (ImportError, OSError) as e:
        print(f"No embedding filter, using the word filter: {type(e).__name__}: {e}", flush=True)
        return None


@lru_cache(1)
def encoder():
    """MedCPT on the CPU, for the patient's conditions. Downloaded once (about 440 MB)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = "ncbi/MedCPT-Query-Encoder"
    try:  # from the disk first, so that the demo needs no internet for it
        load = lambda cls: cls.from_pretrained(name, local_files_only=True)
        return torch, load(AutoTokenizer), load(AutoModel).eval()
    except OSError:
        return torch, AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()


def add_vectors(vectors: dict, texts: list) -> None:
    """The same vectors as prefilter/embed_short.py, for conditions that have none yet."""
    import numpy as np

    texts = [t for t in dict.fromkeys(texts) if t not in vectors]
    if texts:
        torch, tokenizer, model = encoder()
        with torch.inference_mode():
            tokens = tokenizer(texts, truncation=True, padding=True, max_length=512, return_tensors="pt")
            new = model(**tokens).last_hidden_state[:, 0].float().numpy()
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        vectors.update(zip(texts, new.astype(np.float16).astype(np.float32)))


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
    native /completion endpoint. Adapters are loaded with scale 0 (off) and switched on
    only for the score and the explanation."""

    def __init__(self, base_url: str, model: str = "medgemma-26b"):
        self.llm = LLM(resolve(model), base_url)
        self.native = base_url.rstrip("/").removesuffix("/v1")
        key = os.environ.get("VLLM_API_KEY", "local")
        self.http = httpx.Client(base_url=self.native, timeout=600, headers={"Authorization": f"Bearer {key}"})
        self.prompts = Prompts("trialgpt")  # the LoRA was trained on answers to these prompts
        self._adapters = None
        self._digits = None

    def call(self, method: str, path: str, **options):
        """Like LLM._complete(): a server copy that is still loading answers 503, so wait."""
        deadline = time.time() + 10 * 60
        while True:
            try:
                r = self.http.request(method, path, **options)
                if r.status_code not in (502, 503, 504) or time.time() > deadline:
                    return r
            except httpx.TransportError as e:
                if isinstance(e, httpx.ReadTimeout) or time.time() > deadline:
                    raise
            time.sleep(3)

    def adapters(self) -> list:
        """[{"id", "path"}] loaded on the server; empty: rank with R/E instead."""
        if self._adapters is None:
            r = self.call("GET", "/lora-adapters")
            self._adapters = r.json() if r.status_code == 200 else []
        return self._adapters

    def adapter_ids(self, patient_id) -> list:
        """The final LoRA. But it was trained on the TREC 2021 patients, so for an example
        patient of TREC 2021: the fold LoRA that never saw them."""
        found = {}
        for a in self.adapters():
            for name in ("final", *(f"fold{k}" for k in range(5))):
                if f"{name}_adapter" in a["path"]:
                    found[name] = a["id"]
        if patient_id in folds():
            own = f"fold{folds()[patient_id]}"
            return [found[own]] if own in found else []  # never a LoRA that knows the patient
        if "final" in found:
            return [found["final"]]
        return list(found.values())

    def post(self, path: str, body: dict) -> dict:
        r = self.call("POST", path, json=body)
        r.raise_for_status()
        return r.json()

    def digits(self) -> list:
        if self._digits is None:
            self._digits = [self.post("/tokenize", {"content": c, "add_special": False})["tokens"][0] for c in "012"]
        return self._digits

    def complete(self, messages: list, start: str, adapter: int, **options) -> dict:
        """Continues the model's answer after start, with one LoRA switched on."""
        prompt = self.post("/apply-template", {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        # The template comes back without the start token. The LoRA was trained with exactly one.
        tokens = self.post("/tokenize", {"content": prompt + start, "add_special": True, "parse_special": True})["tokens"]
        answer = self.post("/completion", {
            "prompt": tokens, "temperature": 0,
            "lora": [{"id": a["id"], "scale": 1.0 if a["id"] == adapter else 0.0} for a in self.adapters()], **options,
        })
        if answer.get("truncated"):
            raise ValueError("the prompt was cut off")
        return answer

    def lora_score(self, messages: list, ids: list) -> list:
        """Chances of 0 (irrelevant), 1 (excluded), 2 (eligible), averaged over ids."""
        total = [0.0, 0.0, 0.0]
        for i in ids:
            answer = self.complete(messages, lora_score.VALUE_START, i, n_predict=1, n_probs=100)
            found = {t["id"]: t["logprob"] for t in answer["completion_probabilities"][0]["top_logprobs"]}
            lowest = min(found.values())
            z = [max(found.get(t, lowest), -1e3) for t in self.digits()]
            p = [math.exp(v - max(z)) for v in z]
            total = [a + b / sum(p) / len(ids) for a, b in zip(total, p)]
        return total

    def explain(self, messages: list, value: int, adapter: int) -> str:
        """The explanation the LoRA gives for this value."""
        answer = self.complete(messages, lora_score.explanation_start(value), adapter,
                               n_predict=lora_score.MAX_EXPLANATION_TOKENS, stop=lora_score.EXPLANATION_STOP)
        return answer["content"].strip()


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
    No language model. The embedding filter, or the word filter if its vectors are missing."""
    t = time.time()
    wanted = filter_input(profile)
    trials, sorter = database(), embedding_filter()
    name = "embeddings" if sorter else "words"
    if sorter:
        add_vectors(sorter.vectors, wanted["conditions"])
    else:
        sorter = word_filter()
    ordered = sorter.order({"patient": note, "trials": trials}, **wanted)
    wrong_group = sum(demographics_mismatch(note, x, wanted["age"], wanted["sex"]) for x in trials)
    return {"total": len(trials), "wrong_age_or_sex": wrong_group, "top": ordered[:top], "filter": name,
            "seconds": round(time.time() - t, 1)}


def rank_without_lora(model: Model, numbered: str, trial: dict, matched: dict) -> dict:
    """TrialGPT's R/E call and formula."""
    from trialgpt.scoring import trial_score

    agg = aggregation.aggregate(model.llm, model.prompts, numbered, matched, trial)
    # Badge only; the ranking uses the score. A criterion that rules the patient out
    # wins, then the relevance score decides between eligible and not relevant.
    ruled_out = any(a[2] == "excluded" for a in matched["exclusion"].values()) or any(
        a[2] == "not included" for a in matched["inclusion"].values())
    relevant = float(agg.get("relevance_score_R", 0)) >= 50
    return {"aggregation": agg, "score": trial_score({"matching": matched, "aggregation": agg}),
            "verdict": "excluded" if relevant and ruled_out else "eligible" if relevant else "irrelevant"}


def check_all(model: Model, note: str, trials: list, ids: list, workers: int = 32):
    """Steps 3 to 5. Yields ("checked", trial id) after the criteria of a trial,
    ("trial", result) after its score, and ("explanation", {"trial_id", "text"}) for the
    best ones. Step by step, because the server cannot work on requests with and
    without a LoRA at the same time."""
    numbered = matching.number_sentences(note)
    failure = lambda t, e: {"trial": t, "error": f"{type(e).__name__}: {e}", "score": -9, "verdict": "failed"}

    def score(trial, matched):
        out = {"trial": trial, "matching": matched}
        if not ids:
            return out | rank_without_lora(model, numbered, trial, matched)
        p = model.lora_score(lora_score.messages(numbered, trial, matched), ids)
        return out | {"p": p, "score": p[1] + 2 * p[2], "verdict": LABEL_NAMES[max(range(3), key=p.__getitem__)]}

    matched, results = {}, []
    place = {t["NCTID"]: i for i, t in enumerate(trials)}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(matching.match, model.llm, model.prompts, numbered, t): t for t in trials}
        for job in as_completed(jobs):
            t = jobs[job]
            try:
                matched[t["NCTID"]] = job.result()
            except Exception as e:  # one failed trial must not stop the demo
                yield "trial", failure(t, e)
            yield "checked", t["NCTID"]
        jobs = {pool.submit(score, t, matched[t["NCTID"]]): t for t in trials if t["NCTID"] in matched}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as e:
                yield "trial", failure(jobs[job], e)
                continue
            yield "trial", results[-1]
        if ids:
            results.sort(key=lambda r: (-r["score"], place[r["trial"]["NCTID"]]))
            jobs = {
                pool.submit(model.explain, lora_score.messages(numbered, r["trial"], r["matching"]),
                            max(range(3), key=r["p"].__getitem__), ids[0]): r["trial"]["NCTID"]
                for r in results[:EXPLAINED]
            }
            for job in as_completed(jobs):
                try:
                    yield "explanation", {"trial_id": jobs[job], "text": job.result()}
                except Exception as e:  # the ranking is complete without it
                    print(f"No explanation for {jobs[job]}: {type(e).__name__}: {e}", flush=True)


def sentences(note: str) -> list:
    """The note's sentences, numbered as the model sees them."""
    # Built like matching.number_sentences(), so number i is the sentence the model saw
    # as i. Splitting that function's output on line breaks fails when a sentence has
    # a line break inside, as some notes do.
    from nltk.tokenize import sent_tokenize

    consent = matching.number_sentences("").rsplit("\n", 1)[-1].split(". ", 1)[1]
    return sent_tokenize(note) + [consent]
