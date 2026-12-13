#!/usr/bin/env python3
"""Check the top trials of a finished run a second time, and compare the two rankings.

    python recheck_run.py trec_2021_medgemma-26b_v0 --top 20 --model medgemma-26b \\
        --base-url https://.../v1 --workers 32

The answers of the first run are reused and not changed. New answers are saved in
results/<run>_recheck<top>/ as soon as they are made: run the same command to continue.
"""

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

from run_experiment import ROOT, connect, load_predictions
from trialgpt.data import TEST_COHORT, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.models import DEFAULT_MODEL, resolve
from trialgpt.recheck import fingerprint, recheck, reorder


def check(llm, patient: dict, trial: dict) -> dict:
    start = time.time()
    answer = recheck(llm, patient["patient"], trial)
    return {"patient_id": patient["patient_id"], "trial_id": trial["NCTID"], **answer,
            "seconds": round(time.time() - start, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="finished run, a folder name in results/")
    ap.add_argument("--top", type=int, default=20, help="trials per patient to check again (default: %(default)s)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--num-ctx", type=int, default=8192, help="context length (Ollama only)")
    ap.add_argument("--base-url", help="OpenAI-compatible server instead of Ollama")
    ap.add_argument("--limit", type=int, help="stop after this many new checks, to try it out")
    args = ap.parse_args()
    args.model = resolve(args.model)

    source = ROOT / "results" / Path(args.run).name
    if not (source / "rankings.json").exists():
        sys.exit(f"No finished run in {source}")
    cohort = json.loads((source / "config.json").read_text(encoding="utf-8"))["cohort"]
    if cohort == TEST_COHORT:
        sys.exit(f"{TEST_COHORT} is the final test, and this script is for development.")
    first = {
        pid: [t["trial_id"] for t in ranked]
        for pid, ranked in json.loads((source / "rankings.json").read_text(encoding="utf-8")).items()
    }

    out = ROOT / "results" / f"{source.name}_recheck{args.top}"
    config = {"cohort": cohort, "run": source.name, "top": args.top, "model": args.model, "recheck_prompt": fingerprint()}
    path = out / "config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            sys.exit(f"{out} holds answers made with another model or prompt. Rename or delete it.")
    else:
        out.mkdir(parents=True)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    patients = [p for p in load_cohort(cohort) if p["patient_id"] in first]
    answers = load_predictions(out / "answers.jsonl")
    todo = []
    for p in patients:
        trials = {t["NCTID"]: t for t in p["trials"]}
        todo += [(p, trials[t]) for t in first[p["patient_id"]][: args.top] if (p["patient_id"], t) not in answers]
    todo = todo[: args.limit]
    failed = 0
    if todo:
        llm = connect(SimpleNamespace(model=args.model, base_url=args.base_url, num_ctx=args.num_ctx))
        with (out / "answers.jsonl").open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(check, llm, p, t): (p["patient_id"], t["NCTID"]) for p, t in todo}
            for job in tqdm(as_completed(jobs), total=len(jobs), unit="trial"):
                try:
                    answers[jobs[job]] = job.result()
                except Exception as e:  # one bad answer must not stop the run
                    failed += 1
                    tqdm.write(f"{' '.join(jobs[job])} failed: {type(e).__name__}: {e}")
                    continue
                f.write(json.dumps(answers[jobs[job]], ensure_ascii=False) + "\n")
                f.flush()

    labels = load_labels(cohort)
    before, after, rankings = {}, {}, {}
    for pid, ranking in first.items():
        scores = {t: answers[pid, t]["score"] for t in ranking[: args.top] if (pid, t) in answers}
        rankings[pid] = reorder(ranking, scores, args.top)
        before[pid] = evaluate_patient(ranking, labels[pid])
        after[pid] = evaluate_patient(rankings[pid], labels[pid])
    old, new = mean_metrics(list(before.values())), mean_metrics(list(after.values()))
    diffs = [after[p]["NDCG@10"] - before[p]["NDCG@10"] for p in first]
    (out / "rankings.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"failed": failed, "before": old, "after": new, "per_patient": after}, indent=2), encoding="utf-8")

    print(f"\n{cohort}: {len(first)} patients, {len(answers)} trials checked again, {failed} failed")
    print(f"{'':<24}{'before':>10}{'after':>10}")
    for metric in old:
        print(f"{metric:<24}{old[metric]:>10.4f}{new[metric]:>10.4f}")
    if len(diffs) > 1:
        error = statistics.stdev(diffs) / math.sqrt(len(diffs))
        print(f"NDCG@10 change {statistics.mean(diffs):+.4f} (standard error {error:.4f}); patients: "
              f"{sum(d > 1e-9 for d in diffs)} better, {sum(d < -1e-9 for d in diffs)} worse")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
