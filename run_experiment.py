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
from trialgpt.models import DEFAULT_MODEL, resolve
from trialgpt.categories import load_tags
from trialgpt.prompts import DEFAULT_PROMPT, PromptError, Prompts
from trialgpt.scoring import trial_score

ROOT = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cohort", choices=DEV_COHORTS + [TEST_COHORT], default="sigir")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="short name or Ollama tag (default: %(default)s, set in models.toml)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt version, a file in prompts/ (default: %(default)s)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--patients", type=int, help="use a random subset of patients")
    which.add_argument("--patient", help="use only this patient, e.g. sigir-20141")
    ap.add_argument("--trials", type=int, help="use a random subset of trials per patient")
    ap.add_argument("--seed", type=int, default=0, help="picks the subsets")
    ap.add_argument("--workers", type=int, default=1, help="patient-trial pairs to run in parallel")
    ap.add_argument("--num-ctx", type=int, default=8192, help="context length (Ollama only)")
    ap.add_argument("--base-url", help="use an OpenAI-compatible server instead of Ollama, e.g. http://localhost:8000/v1")
    ap.add_argument("--name", help="results folder name (default: <cohort>_<model>, plus the prompt version if it is not the default)")
    ap.add_argument("--final-test", action="store_true", help=f"required to run {TEST_COHORT}, the final-score cohort")
    args = ap.parse_args()
    args.model = resolve(args.model)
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


def check_config(out: Path, args, prompts, patients):
    """Keeps predictions from different models or prompts out of the same folder."""
    code = b"".join(
        Path(m.__file__).read_bytes().replace(b"\r\n", b"\n") for m in (matching, aggregation)
    )
    config = {
        "cohort": args.cohort,
        "model": args.model,
        "prompt": prompts.name,
        "prompt_text": prompts.fingerprint(),
        "prompt_code": hashlib.sha256(code).hexdigest()[:12],
    }
    if prompts.categories:
        # The criterion categories are part of the prompt: other tags, other answers.
        used = {t["NCTID"]: prompts.tags[t["NCTID"]] for p in patients for t in p["trials"]}
        config["tags"] = hashlib.sha256(
            json.dumps({k: [v["inclusion"], v["exclusion"]] for k, v in sorted(used.items())}).encode()
        ).hexdigest()[:12]
        config["tags_model"] = sorted({v.get("model", "?") for v in used.values()})
    path = out / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        # A subset run keeps the tags of fewer trials: only compare the tag models.
        changed = [k for k in config if k != "tags" and saved.get(k) != config[k]]
        if changed:
            sys.exit(
                f"{out} holds predictions made with a different {' and '.join(changed)}.\n"
                "Changed a prompt? Save it as a new file in prompts/ and select it with --prompt.\n"
                "Otherwise use --name to save this run in a new folder, or delete the old one."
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


def predict(llm, prompts, patient: dict, trial: dict) -> dict:
    start = time.time()
    llm.start_usage()
    note = matching.number_sentences(patient["patient"])
    matched = matching.match(llm, prompts, note, trial)
    aggregated = aggregation.aggregate(llm, prompts, note, matched, trial)
    return {
        "patient_id": patient["patient_id"],
        "trial_id": trial["NCTID"],
        "matching": matched,
        "aggregation": aggregated,
        "seconds": round(time.time() - start, 1),
        # Per model call, in order: inclusion and exclusion (skipped when a trial has
        # none), then scores. Tokens as reported by the server.
        "usage": dict(zip(
            [k for k in ("inclusion", "exclusion") if matched[k]] + ["scores"], llm.usage()
        )),
    }


def run_model(args, prompts, patients: list, predictions: dict, path: Path) -> int:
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
        jobs = {pool.submit(predict, llm, prompts, p, t): (p["patient_id"], t["NCTID"]) for p, t in todo}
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
    try:
        prompts = Prompts(args.prompt)
    except PromptError as e:
        sys.exit(str(e))
    name = args.name or f"{args.cohort}_{args.model}".replace(":", "-").replace("/", "-")
    if not args.name and args.prompt != DEFAULT_PROMPT:
        name += f"_{args.prompt}"
    out = ROOT / "results" / name

    patients = load_cohort(args.cohort, args.patients, args.trials, args.seed)
    if prompts.categories:
        prompts.tags = load_tags()
        missing = {t["NCTID"] for p in patients for t in p["trials"]} - prompts.tags.keys()
        if missing:
            sys.exit(
                f"Prompt '{prompts.name}' needs criterion categories, but {len(missing)} trials "
                "have none. Tag them first with the same selection:\n"
                f"  python scripts/tag_criteria.py --cohort {args.cohort} ... (see its --help)"
            )
    check_config(out, args, prompts, patients)
    if args.patient:
        patients = [p for p in patients if p["patient_id"] == args.patient]
        if not patients:
            sys.exit(f"No patient {args.patient} in {args.cohort}.")
    predictions = load_predictions(out / "predictions.jsonl")
    failed = run_model(args, prompts, patients, predictions, out / "predictions.jsonl")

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
        "full_cohort": not (args.patients or args.patient or args.trials),
        "metrics": metrics,
        "per_patient": {p["patient_id"]: m for p, m in zip(patients, per_patient)},
    }
    (out / "rankings.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{args.cohort}, {args.model}, prompt {args.prompt}: {len(patients)} patients, {n_pairs} pairs")
    for metric, value in metrics.items():
        print(f"  {metric:<22}{value:.4f}")
    if failed:
        print(f"  {failed} pairs failed and were ranked last. Run again to retry them.")
    if not summary["full_cohort"]:
        print("  Subset only: scores are not comparable with a full run.")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
