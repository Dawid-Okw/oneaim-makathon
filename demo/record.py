#!/usr/bin/env python3
"""Records the replays of the demo without the browser: a live run per example patient.

    python demo/record.py trec-202137 trec-202145 trec-202159

Needs BASE_URL and VLLM_API_KEY, like the live mode. Takes the profile as the model made
it, as if the doctor had confirmed it without changes. Overwrites demo/replays/<patient>.json."""

import json
import os
import sys
import time

import pipeline as P

REPLAYS = P.ROOT / "demo" / "replays"


def record(model: P.Model, pid: str) -> None:
    note, events = P.examples()[pid], []
    t = time.time()
    profile = P.read(model, note)
    events.append(["read", round(time.time() - t, 1), profile])
    t = time.time()
    add = lambda kind, value: events.append([kind, round(time.time() - t, 1), value])
    found = P.filter_trials(note, profile)
    add("filter", found)
    ids = model.adapter_ids(pid)
    add("ranker", {"lora": bool(ids)})
    for kind, value in P.check_all(model, note, found["top"], ids):
        add(kind, value)
    results = {v["trial"]["NCTID"]: v for k, _, v in events if k == "trial"}
    failed = [f"{i}: {r['error']}" for i, r in results.items() if "error" in r]
    print(f"{pid}: {events[-1][1]:.0f} s, {len(results)} trials, {len(failed)} failed, "
          f"{sum(k == 'explanation' for k, _, _ in events)} explanations, LoRA {[a['path'].split('/')[-2] for a in model.adapters() if a['id'] in ids]}")
    print("\n".join(failed))
    if len(failed) > 3:
        sys.exit("Too many failed trials: not saved.")
    REPLAYS.mkdir(exist_ok=True)
    (REPLAYS / f"{pid}.json").write_text(json.dumps({"speed": 4, "events": events}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    unknown = [p for p in sys.argv[1:] if p not in P.examples()]
    if unknown or not sys.argv[1:]:
        sys.exit(f"Usage: python demo/record.py <patient> ...   Unknown: {unknown}")
    server = P.Model(os.environ["BASE_URL"])
    for patient in sys.argv[1:]:
        record(server, patient)
