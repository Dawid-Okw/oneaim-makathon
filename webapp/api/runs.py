"""Searches, live or saved. Each one collects its events, so a browser that loses the
connection can go on where it stopped. Notes stay in memory and are never written to disk."""

import json
import os
import threading
import time
import uuid

from api import config, trials
from api.answers import adapter_name
from api.matching import Model, Stopped, server_state

import pipeline as P

REPLAY_SECONDS = float(os.environ.get("REPLAY_SECONDS", 30))  # how long a saved search takes
KEEP = 20  # finished searches in memory
START_MINUTES = 6  # how long a sleeping model server may take
SERVER_PROBLEM = {
    "unauthorized": "The model server rejected the access key.",
    "starting": "The model server takes unusually long to start.",
    "offline": "The model server cannot be reached.",
}


# --- Saved runs --------------------------------------------------------------------

def saved_file(set_name: str, patient: str):
    """webapp/runs/ first, then the recordings of the Streamlit demo (research set only)."""
    if patient not in P.examples():
        return None
    places = [config.RUNS / set_name / f"{patient}.json"]
    if set_name == "research":
        places.append(config.DEMO_REPLAYS / f"{patient}.json")
    return next((p for p in places if p.exists()), None)


def load_saved(set_name: str, note: str) -> dict:
    patient = P.known_patient(note)
    path = saved_file(set_name, patient) if patient else None
    if not path:
        raise LookupError("There is no saved run for this note and trial set.")
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved.setdefault("recorded", time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime)))
    return saved


def profile_of(saved: dict) -> dict:
    profile = saved["events"][0][2]
    return profile if profile["conditions"] and isinstance(profile["conditions"][0], dict) else P.from_old_read(profile)


# --- What the browser gets ------------------------------------------------------------

def criteria(trial: dict, matched: dict) -> dict:
    """Every criterion with the model's answer, or without one if it gave none."""
    out = {}
    for part in ("inclusion", "exclusion"):
        out[part] = []
        for i, text in enumerate(P.matching.split_criteria(trial[f"{part}_criteria"])):
            reason, sentences, label = matched.get(part, {}).get(str(i), ["", [], None])
            out[part].append({"text": text, "label": label, "reason": reason, "sentences": sentences})
    return out


def result(value: dict, meta: dict, label) -> dict:
    trial = value["trial"]
    return {
        "id": trial["NCTID"], "title": trial["brief_title"], "phase": trial["phase"], "summary": trial["brief_summary"],
        "drugs": trial["drugs_list"], "diseases": trial["diseases_list"],
        "enrollment": trial["enrollment"].removesuffix(".0"), "meta": meta,
        "verdict": value["verdict"], "score": value["score"], "p": value.get("p"), "error": value.get("error"),
        "criteria": criteria(trial, value.get("matching", {})), "label": label,
    }


# --- One search ---------------------------------------------------------------------

class Run:
    def __init__(self, request: dict):
        self.id, self.request = uuid.uuid4().hex[:12], request
        self.events, self.over = [], False
        self.model, self.stopped = None, threading.Event()
        self.recorded_seconds = None  # how long a saved search really took

    def add(self, kind: str, value) -> None:
        self.events.append({"kind": kind, "value": value})
        if kind in ("done", "failed"):
            self.over = True

    def stop(self) -> None:
        self.stopped.set()
        if self.model:
            self.model.stop()

    def source(self):
        """Raw events of the pipeline, live or from the saved run."""
        r = self.request
        if r["saved"]:
            events = load_saved(r["set"], r["note"])["events"][1:]
            speed = max(1.0, (events[-1][1] if events else 0) / REPLAY_SECONDS)
            self.recorded_seconds = events[-1][1] if events else None
            start = time.time()
            for kind, at, value in events:
                self.stopped.wait(max(0.0, at / speed - (time.time() - start)))
                yield kind, value
            return
        self.model = Model(r["note"], r["fresh"])
        found = trials.get(r["set"]).find(r["note"], r["profile"], r["filters"], r["top"])
        yield "filter", found
        if not found["top"]:
            return
        missing = self.model.missing(r["note"], found["top"])
        if missing:
            yield from self.wait_for_server(len(found["top"]) - missing, len(found["top"]))
            names = self.model.adapter_names()
        else:  # everything is known: no need to wake the server
            names = [adapter_name(self.model.patient)]
        yield "ranker", {"lora": bool(names)}
        yield from P.check_all(self.model, r["note"], found["top"], names)

    def wait_for_server(self, known: int, n: int):
        deadline, told = time.time() + START_MINUTES * 60, False
        while (state := server_state()) != "ready":
            if state != "starting" or time.time() > deadline:
                have = f" {known} of {n} trials are already calculated, the others need it." if known else ""
                raise LookupError(SERVER_PROBLEM[state] + have)
            if not told:
                yield "waiting", {"known": known}
                told = True
            if self.stopped.wait(4):
                raise Stopped

    def work(self) -> None:
        r, start = self.request, time.time()
        known = P.known_patient(r["note"])
        # The expert labels exist for the research set only. Never an input of the search.
        labels = P.all_labels().get(known, {}) if known and r["set"] == "research" else {}
        failed = checked = 0
        try:
            meta = trials.get(r["set"]).meta
            for kind, value in self.source():
                if self.stopped.is_set():
                    raise Stopped
                if kind == "filter":
                    top = value["top"]
                    value = {
                        "total": value["total"], "passed": value.get("passed", value["total"]),
                        "wrong_age_or_sex": value.get("wrong_age_or_sex", 0), "filter": value.get("filter", "words"),
                        "candidates": [{"id": t["NCTID"], "title": t["brief_title"]} for t in top],
                    }
                elif kind == "trial":
                    nct = value["trial"]["NCTID"]
                    checked += 1
                    failed += "error" in value
                    # The snapshot may have changed since a run was saved: its own tags come first.
                    value = result(value, value["trial"].get("meta") or meta.get(nct, {}), P.LABEL_NAMES.get(labels.get(nct)))
                self.add(kind, value)
            if checked and failed == checked:
                self.add("failed", "The model server could not check any trial. Please check the connection and try again.")
            else:
                self.add("done", {"seconds": round(self.recorded_seconds or time.time() - start), "failed": failed, "reused": self.model.reused if self.model else 0})
        except Stopped:
            self.add("failed", "Search stopped.")
        except Exception as e:
            print(f"Search failed: {type(e).__name__}: {e}", flush=True)
            self.add("failed", str(e) if isinstance(e, LookupError) else f"The search failed ({type(e).__name__}).")


_runs = {}


def start(request: dict) -> Run:
    for old in [k for k, r in _runs.items() if r.over][: max(0, len(_runs) - KEEP + 1)]:
        del _runs[old]
    run = Run(request)
    _runs[run.id] = run
    threading.Thread(target=run.work, daemon=True).start()
    return run


def get(run_id: str):
    return _runs.get(run_id)
