"""The live search: demo/pipeline.py with a stop button, long criteria lists in parts, and
without asking again for what is already calculated."""

import os
import threading
from types import SimpleNamespace

import httpx

from api import answers, config

import pipeline as P

from trialgpt import chunked, lora_score, matching

LONG = 20  # criteria per call for longer lists; 8,192 tokens are all a request has


class Stopped(Exception):
    pass


def match(llm, prompts, patient: str, trial: dict) -> dict:
    """German trials have up to about 100 criteria in one list, too many for one answer. The
    research trials are checked exactly as in the evaluation. Only German trials have "meta"."""
    size = answers.chunk_size(trial)
    key = answers.match_key(prompts, patient, trial, size)
    found = llm.answers.get(key)
    if found is None:
        found = chunked.match(llm, prompts, patient, trial, size) if size else matching.match(llm, prompts, patient, trial)
        llm.answers.put(key, found)
    return found


# Only check_all() of this process sees this; Streamlit runs in its own.
P.matching = SimpleNamespace(**{k: v for k, v in vars(matching).items() if not k.startswith("__")} | {"match": match})


class Model(P.Model):
    """The pipeline's model with two additions: answers that are already calculated are not
    asked for again (answers.py), and after stop() every waiting call fails at once, so that
    it never reaches the server. Here, LoRAs go by name ("fold3", "final") instead of the
    server's number, so that a known answer needs no server."""

    def __init__(self, note: str, fresh: bool = False):
        super().__init__(config.BASE_URL)
        self.answers = self.llm.answers = answers.Answers(note, fresh)
        self.patient, self.reused = self.answers.patient, 0
        self.stopping = threading.Event()
        ask = self.llm.json

        def json_(*args, **options):
            self.check_stop()
            return ask(*args, **options)

        self.llm.json = json_

    def check_stop(self) -> None:
        if self.stopping.is_set():
            raise Stopped("stopped")

    def call(self, *args, **options):
        self.check_stop()
        return super().call(*args, **options)

    def stop(self) -> None:
        self.stopping.set()

    # --- What is already there ---

    def known_profile(self, note: str):
        return self.answers.get(answers.profile_key(note))

    def read(self, note: str) -> dict:
        profile = P.read(self, note)
        if not profile["error"]:
            self.answers.put(answers.profile_key(note), profile)
        return profile

    def missing(self, note: str, trials: list) -> int:
        """How many of these trials still need the model."""
        numbered, names = matching.number_sentences(note), [answers.adapter_name(self.patient)]
        n = 0
        for t in trials:
            matched = self.answers.get(answers.match_key(self.prompts, numbered, t, answers.chunk_size(t)))
            n += matched is None or self.answers.get(answers.score_key(lora_score.messages(numbered, t, matched), names)) is None
        return n

    # --- LoRA calls, by name ---

    def number(self, name: str) -> int:
        return next(a["id"] for a in self.adapters() if f"{name}_adapter" in a["path"])

    def adapter_names(self) -> list:
        """The LoRAs this patient is ranked with, from the server. Empty: it has none."""
        names = {self.number(n): n for n in ("final", *(f"fold{k}" for k in range(5))) if any(f"{n}_adapter" in a["path"] for a in self.adapters())}
        return [names[i] for i in self.adapter_ids(self.patient)]

    def lora_score(self, messages: list, names: list) -> list:
        key = answers.score_key(messages, names)
        found = self.answers.get(key)
        if found is None:
            found = super().lora_score(messages, [self.number(n) for n in names])
            self.answers.put(key, found)
        else:
            self.reused += 1
        return found

    def explain(self, messages: list, value: int, name: str) -> str:
        key = answers.explanation_key(messages, value, name)
        found = self.answers.get(key)
        if found is None:
            found = super().explain(messages, value, self.number(name))
            self.answers.put(key, found)
        return found


def server_state() -> str:
    """"ready", "starting", "unauthorized" or "offline". Wakes the server if it sleeps, and
    that costs GPU time: so the app only asks when the doctor uses live mode."""
    if not config.BASE_URL:
        return "offline"
    try:
        r = httpx.get(f"{config.BASE_URL.rstrip('/')}/models", timeout=8, follow_redirects=True,
                      headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'local')}"})
    except httpx.TimeoutException:
        return "starting"  # Modal holds the request until the server is up
    except httpx.HTTPError:
        return "offline"
    if r.status_code == 200:
        return "ready"
    return {401: "unauthorized", 403: "unauthorized", 502: "starting", 503: "starting", 504: "starting"}.get(r.status_code, "offline")
