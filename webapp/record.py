#!/usr/bin/env python3
"""Records saved runs, the backup for the stage. Needs the model server, 1 to 4 minutes each.

    python webapp/record.py germany trec-202137 trec-202145

Takes the profile as the model made it, without filters. Overwrites webapp/runs/<set>/<patient>.json."""

import json
import sys
import time

from api import config, trials
from api.matching import Model, server_state

import pipeline as P


def record(name: str, patient: str) -> None:
    note, events, trial_set = P.examples()[patient], [], trials.get(name)
    model = Model(note, fresh=True)  # a recording shows what a real search took
    start = time.time()
    add = lambda kind, value: events.append([kind, round(time.time() - start, 1), value])
    profile = model.read(note)
    add("read", profile)
    start = time.time()
    found = trial_set.find(note, profile, {}, trial_set.top)
    add("filter", found)
    ids = model.adapter_names()
    add("ranker", {"lora": bool(ids)})
    for kind, value in P.check_all(model, note, found["top"], ids):
        add(kind, value)
    errors = [f"  {v['trial']['NCTID']}: {v['error']}" for k, _, v in events if k == "trial" and "error" in v]
    print(f"{name} {patient}: {events[-1][1]:.0f} s, {len(found['top'])} trials, {len(errors)} failed, LoRA {bool(ids)}")
    print("\n".join(errors))
    if len(errors) > 3:
        sys.exit("Too many failed trials: not saved.")
    path = config.RUNS / name / f"{patient}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recorded": time.strftime("%Y-%m-%d"), "events": events}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    set_name, patients = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if set_name not in ("germany", "research") or not patients or any(p not in P.examples() for p in patients):
        sys.exit(__doc__)
    state = server_state()
    if state not in ("ready", "starting"):
        sys.exit(f"The model server is {state}.")
    for p in patients:
        record(set_name, p)
