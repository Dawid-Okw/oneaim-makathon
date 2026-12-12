#!/usr/bin/env python3
"""Run TrialGPT on a cohort with a local model, then score the ranking.

    python run_experiment.py --cohort sigir --patients 2 --trials 10

Every prediction is saved as soon as it is made, in results/<name>/. Stop at any
time and run the same command to continue.
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nltk
from tqdm import tqdm

from trialgpt import aggregation, matching
from trialgpt.data import DEV_COHORTS, TEST_COHORT, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.llm import LLM, ModelUnavailable
from trialgpt.scoring import trial_score

ROOT = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cohort", choices=DEV_COHORTS + [TEST_COHORT], default="sigir")
    ap.add_argument("--model", default="qwen3.5:2b", help="default: %(default)s")
    ap.add_argument("--patients", type=int, help="use a random subset of patients")
    ap.add_argument("--trials", type=int, help="use a random subset of trials per patient")
    ap.add_argument("--seed", type=int, default=0, help="picks the subsets")
    ap.add_argument("--workers", type=int, default=1, help="patient-trial pairs to run in parallel")
    ap.add_argument("--num-ctx", type=int, default=8192, help="context length (Ollama only)")
    ap.add_argument("--base-url", help="use an OpenAI-compatible server instead of Ollama, e.g. http://localhost:8000/v1")
    ap.add_argument("--name", help="results folder name (default: <cohort>_<model>)")
    ap.add_argument("--final-test", action="store_true", help=f"required to run {TEST_COHORT}, the final-score cohort")
    args = ap.parse_args()
    if args.cohort == TEST_COHORT and not args.final_test:
        ap.error(
            f"{TEST_COHORT} is the final test. Run it once, with your finished system, "
            "by adding --final-test."
        )
    for option in ("patients", "trials", "workers"):
        value = getattr(args, option)
        if value is not None and value < 1:
            ap.error(f"--{option} must be at least 1")
    return args


def ensure_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        if not nltk.download("punkt_tab", quiet=True):
            sys.exit("Could not download NLTK's punkt_tab. It is needed once, with internet.")


def check_config(out: Path, args):
    """Keeps predictions from different models or prompts out of the same folder."""
    prompts = b"".join(
        Path(m.__file__).read_bytes().replace(b"\r\n", b"\n") for m in (matching, aggregation)
    )
    config = {
        "cohort": args.cohort,
        "model": args.model,
        "prompt_code": hashlib.sha256(prompts).hexdigest()[:12],
    }
    path = out / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in config if saved.get(k) != config[k]]
        if changed:
            sys.exit(
                f"{out} holds predictions made with a different {' and '.join(changed)}.\n"
                "Use --name to save this run in a new folder, or delete the old one."
            )
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_predictions(path: Path) -> dict:
    predictions = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    p = json.loads(line)
                except json.JSONDecodeError:  # half-written line of a stopped run
                    continue
                predictions[p["patient_id"], p["trial_id"]] = p
    return predictions


def predict(llm, patient: dict, trial: dict) -> dict:
    start = time.time()
    note = matching.number_sentences(patient["patient"])
    matched = matching.match(llm, note, trial)
    aggregated = aggregation.aggregate(llm, note, matched, trial)
    return {
        "patient_id": patient["patient_id"],
        "trial_id": trial["NCTID"],
        "matching": matched,
        "aggregation": aggregated,
        "seconds": round(time.time() - start, 1),
    }


def run_model(args, patients: list, predictions: dict, path: Path) -> int:
    """Fills in the missing predictions. Returns how many failed."""
    todo = [
        (p, t) for p in patients for t in p["trials"]
        if (p["patient_id"], t["NCTID"]) not in predictions
    ]
    if not todo:
        return 0
    llm = LLM(args.model, args.base_url, args.num_ctx)
    try:
        llm.check()
    except ModelUnavailable as e:
        sys.exit(str(e))

    # A stopped run can leave a half-written last line: start on a fresh one.
    torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    failed = 0
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        if torn:
            f.write("\n")
        jobs = {pool.submit(predict, llm, p, t): (p["patient_id"], t["NCTID"]) for p, t in todo}
        try:
            for job in tqdm(as_completed(jobs), total=len(jobs), unit="pair"):
                key = jobs[job]
                try:
                    predictions[key] = job.result()
                except Exception as e:  # one bad answer must not stop the run
                    failed += 1
                    tqdm.write(f"{key[0]} {key[1]} failed: {type(e).__name__}: {e}")
                    continue
                f.write(json.dumps(predictions[key], ensure_ascii=False) + "\n")
                f.flush()
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit("\nStopped. Run the same command to continue.")
    return failed


def main():
    args = parse_args()
    ensure_nltk_data()
    name = args.name or f"{args.cohort}_{args.model}".replace(":", "-").replace("/", "-")
    out = ROOT / "results" / name
    check_config(out, args)

    patients = load_cohort(args.cohort, args.patients, args.trials, args.seed)
    predictions = load_predictions(out / "predictions.jsonl")
    failed = run_model(args, patients, predictions, out / "predictions.jsonl")

    labels = load_labels(args.cohort)
    rankings, per_patient = {}, []
    for patient in patients:
        pid = patient["patient_id"]
        # Trials without a prediction go last. Ties keep the shuffled order.
        scores = {
            t["NCTID"]: trial_score(predictions[pid, t["NCTID"]])
            if (pid, t["NCTID"]) in predictions else None
            for t in patient["trials"]
        }
        order = sorted(scores, key=lambda t: float("inf") if scores[t] is None else -scores[t])
        rankings[pid] = [{"trial_id": t, "score": scores[t]} for t in order]
        per_patient.append(evaluate_patient(order, labels[pid]))
    metrics = mean_metrics(per_patient)

    n_pairs = sum(len(p["trials"]) for p in patients)
    summary = {
        "patients": len(patients),
        "pairs": n_pairs,
        "failed_pairs": failed,
        "full_cohort": args.patients is None and args.trials is None,
        "metrics": metrics,
        "per_patient": {p["patient_id"]: m for p, m in zip(patients, per_patient)},
    }
    (out / "rankings.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{args.cohort}, {args.model}: {len(patients)} patients, {n_pairs} pairs")
    for metric, value in metrics.items():
        print(f"  {metric:<22}{value:.4f}")
    if failed:
        print(f"  {failed} pairs failed and were ranked last. Run again to retry them.")
    if not summary["full_cohort"]:
        print("  Subset only: scores are not comparable with a full run.")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
