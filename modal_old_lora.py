#!/usr/bin/env python3
"""TREC 2022 with the older LoRAs (v1) instead of the final one. Everything else is the same.

    python modal_old_lora.py start    # the computer can be turned off afterwards
    python modal_old_lora.py status
    python modal_old_lora.py fetch    # download and compare with the final LoRA

As in modal_lora_sigir.py, all five fold LoRAs score every pair and their chances are
averaged. The prompts are those of the final test (the same conditions, best 75 trials and
criterion answers), so the LoRA is the only difference. Uses the function "score" of
modal_more_runs.py, which has to be deployed. One GPU per LoRA.

An analysis after the final test: don't choose the LoRA of the system with it.
"""

import argparse
import io
import json
import os
import subprocess
import sys

import modal_more_runs as more  # first: it chooses the Modal workspace
import modal

import modal_final_score as fs

RUN = "trec_2022_medgemma-26b_lora_v1_scores"
FOLDS = 5
RESULTS = more.ROOT / "results"
FINAL = RESULTS / fs.RUNS["final-test"]


def start() -> None:
    if more.read_lines(fs.volume, f"runs/{RUN}/part0.log"):
        print("Already started before: finished LoRAs are skipped.")
    pairs = fs.read_json(FINAL / "job.json")["pairs"]
    job = {
        "adapters": [f"{fs.LORA_RUN}/fold{k}_adapter" for k in range(FOLDS)],
        "pairs": [x | {"part": k} for k in range(FOLDS) for x in pairs],
    }
    for adapter in job["adapters"]:
        if not any(e.path.endswith("adapter.gguf") for e in fs.volume.listdir(f"runs/{adapter}")):
            sys.exit(f"{adapter} has no adapter.gguf")
    with fs.volume.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(json.dumps(job, ensure_ascii=False).encode()), f"runs/{RUN}/job.json")
    score = modal.Function.from_name(more.APP, "score")
    for k in range(FOLDS):
        print(f"LoRA {k}: {score.spawn(k, RUN).object_id}")
    print(f"Started {len(pairs)} pairs with {FOLDS} LoRAs. You can turn this computer off.")


def status() -> None:
    for k in range(FOLDS):
        print((more.read_lines(fs.volume, f"runs/{RUN}/part{k}.log") or [f"part{k}: not started"])[-1])


def fetch() -> None:
    from trialgpt.data import load_labels

    for k in range(FOLDS):
        if "FINISHED" not in (more.read_lines(fs.volume, f"runs/{RUN}/part{k}.log") or [""])[-1]:
            sys.exit(f"LoRA {k} is not finished yet, see status")
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "trialgpt-lora", f"runs/{RUN}", str(RESULTS)], env=os.environ | {"PYTHONUTF8": "1"}, check=True)
    folder = RESULTS / RUN
    read = lambda path: {(r["patient_id"], r["trial_id"]): fs.expected(r) for r in fs.read_json(path)}
    old = [read(folder / f"part{k}_value.json") for k in range(FOLDS)]
    final = {key: fs.expected(r) for key, r in more.load_scores(FINAL).items()}
    everywhere = set(final).intersection(*old)
    scores = {"Final LoRA": final, "LoRA v1, average of five": {key: sum(s[key] for s in old) / FOLDS for key in everywhere}}
    scores |= {f"LoRA v1, {k} alone": s for k, s in enumerate(old)}
    order, labels = fs.read_json(RESULTS / fs.ANSWERS / "order.json"), load_labels("trec_2022")
    rankings = {name: fs.rank(order, s, more.ft.TOP) for name, s in scores.items()}
    per = {name: more.metrics(r, labels) for name, r in rankings.items()}
    text = f"TREC 2022, {len(order)} patients, best 75 trials\n\n{more.table(per)}\n\n- {len(everywhere)} of {len(final)} pairs scored by every LoRA\n"
    (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "rankings.json").write_text(json.dumps(rankings, indent=1), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    {"start": start, "status": status, "fetch": fetch}[ap.parse_args().command]()
