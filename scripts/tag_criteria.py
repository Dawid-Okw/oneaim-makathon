#!/usr/bin/env python3
"""Tags every criterion of the selected trials with a category (trialgpt/categories.py).

    python scripts/tag_criteria.py --cohort trec_2021 --patients 20 --model medgemma-26b \
        --base-url https://<workspace>--trialgpt-llamacpp-serve.us-east.modal.run/v1 --workers 128

One model call per trial, no patient involved. Tags are appended to
tags/<cohort>.jsonl as they come in; trials already tagged are skipped, so a stopped
run continues where it left off. Select the same patients as the run that will use
the tags (--patients, --trials, --seed). Never tag trec_2022 before the final run.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trialgpt.categories import TAGS, load_tags, tag_trial  # noqa: E402
from trialgpt.data import DEV_COHORTS, load_cohort  # noqa: E402
from trialgpt.llm import LLM, ModelUnavailable  # noqa: E402
from trialgpt.models import DEFAULT_MODEL, resolve  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=DEV_COHORTS, required=True)
    ap.add_argument("--patients", type=int)
    ap.add_argument("--trials", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    model = resolve(args.model)

    trials = {t["NCTID"]: t for p in load_cohort(args.cohort, args.patients, args.trials, args.seed)
              for t in p["trials"]}
    todo = [t for k, t in trials.items() if k not in load_tags()]
    print(f"{len(trials)} trials, {len(trials) - len(todo)} already tagged, {len(todo)} to do")
    if not todo:
        return
    llm = LLM(model, args.base_url, args.num_ctx)
    try:
        llm.check()
    except ModelUnavailable as e:
        sys.exit(str(e))

    TAGS.mkdir(exist_ok=True)
    failed = 0
    with (TAGS / f"{args.cohort}.jsonl").open("a", encoding="utf-8") as f, \
            ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(tag_trial, llm, t): t["NCTID"] for t in todo}
        for job in tqdm(as_completed(jobs), total=len(jobs), unit="trial"):
            try:
                tags = job.result()
            except Exception as e:  # one bad answer must not stop the run
                failed += 1
                tqdm.write(f"{jobs[job]} failed: {type(e).__name__}: {e}")
                continue
            f.write(json.dumps({"trial_id": jobs[job], "model": model} | tags) + "\n")
            f.flush()
    if failed:
        print(f"{failed} trials failed. Run again to retry them.")


if __name__ == "__main__":
    main()
