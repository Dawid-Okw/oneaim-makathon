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

from trialgpt import aggregation, chunked, matching
from trialgpt.data import DEV_COHORTS, TEST_COHORT, load_cohort, load_labels
from trialgpt.evaluation import evaluate_patient, mean_metrics
from trialgpt.llm import LLM, ModelUnavailable
from trialgpt.models import DEFAULT_MODEL, resolve
from trialgpt.prefilter import MAX_CONDITIONS, EmbeddingPrefilter, MissingVectors, Prefilter, list_conditions
from trialgpt.prompts import DEFAULT_PROMPT, PromptError, Prompts
from trialgpt.scoring import trial_score

ROOT = Path(__file__).resolve().parent
FILTERS = ["embeddings", "words"]  # the first is the default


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
    ap.add_argument("--prefilter", type=int, metavar="N", help="check only each patient's N most promising trials; the others are ranked below them")
    ap.add_argument("--filter", choices=FILTERS, help=f"how --prefilter compares patient and trial (default: {FILTERS[0]}, which needs prefilter/embed_short.py first)")
    ap.add_argument("--max-conditions", type=int, metavar="N", help=f"with --prefilter: how many other conditions the model may list per patient, besides the main one and its synonyms (default: {MAX_CONDITIONS})")
    ap.add_argument("--chunk", type=int, metavar="N", help="trials with more than N inclusion or exclusion criteria: answer N per call, each tied to its own text (see trialgpt/chunked.py)")
    ap.add_argument("--seed", type=int, default=0, help="picks the subsets")
    ap.add_argument("--workers", type=int, default=1, help="patient-trial pairs to run in parallel")
    ap.add_argument("--num-ctx", type=int, default=8192, help="context length (Ollama only)")
    ap.add_argument("--base-url", help="use an OpenAI-compatible server instead of Ollama, e.g. http://localhost:8000/v1")
    ap.add_argument("--name", help="results folder name (default: <cohort>_<model>, plus the prompt version if it is not the default)")
    ap.add_argument("--score-only", action="store_true", help="call no model: score the saved answers, and rank missing ones last")
    ap.add_argument("--final-test", action="store_true", help=f"required to run {TEST_COHORT}, the final-score cohort")
    args = ap.parse_args()
    args.model = resolve(args.model)
    if args.cohort == TEST_COHORT and not args.final_test:
        ap.error(
            f"{TEST_COHORT} is the final test. Run it once, with your finished system, "
            "by adding --final-test."
        )
    for option in ("patients", "trials", "workers", "prefilter", "max_conditions", "chunk"):
        value = getattr(args, option)
        if value is not None and value < 1:
            ap.error(f"--{option.replace('_', '-')} must be at least 1")
    if args.filter and not args.prefilter:
        ap.error("--filter needs --prefilter")
    if args.max_conditions and not args.prefilter:
        ap.error("--max-conditions needs --prefilter")
    if args.prefilter:
        args.filter = args.filter or FILTERS[0]
    return args


def ensure_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        if not nltk.download("punkt_tab", quiet=True):
            sys.exit("Could not download NLTK's punkt_tab. It is needed once, with internet.")


def check_config(out: Path, args, prompts):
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
        "prefilter": args.prefilter,
    }
    if args.filter == "embeddings":  # no entry means words, as in older runs
        config["filter"] = args.filter
    if args.chunk:
        code = Path(chunked.__file__).read_bytes().replace(b"\r\n", b"\n")
        config |= {"chunk": args.chunk, "chunk_code": hashlib.sha256(code).hexdigest()[:12]}
    path = out / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in config | saved if saved.get(k) != config.get(k)]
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


def predict(llm, prompts, patient: dict, trial: dict, chunk=None) -> dict:
    start = time.time()
    note = matching.number_sentences(patient["patient"])
    if chunk and chunked.has_long_list(trial, chunk):
        matched = chunked.match(llm, prompts, note, trial, chunk)
    else:
        matched = matching.match(llm, prompts, note, trial)
    aggregated = aggregation.aggregate(llm, prompts, note, matched, trial)
    return {
        "patient_id": patient["patient_id"],
        "trial_id": trial["NCTID"],
        "matching": matched,
        "aggregation": aggregated,
        "seconds": round(time.time() - start, 1),
    }


def connect(args):
    llm = LLM(args.model, args.base_url, args.num_ctx)
    try:
        llm.check()
    except ModelUnavailable as e:
        sys.exit(str(e))
    return llm


def prefilter(args, patients: list, path: Path) -> dict:
    """{patient_id: all their trials, most promising first}"""
    conditions = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [p for p in patients if p["patient_id"] not in conditions]
    limit = getattr(args, "max_conditions", None)  # modal_experiment.py has no such option
    if limit and len(todo) < len(patients):
        print(f"--max-conditions has no effect on {len(patients) - len(todo)} patients: their conditions are already in {path}")
    if todo:
        llm = connect(args)
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(list_conditions, llm, p["patient"], limit or MAX_CONDITIONS): p["patient_id"] for p in todo}
            for job in tqdm(as_completed(jobs), total=len(jobs), unit="patient"):
                try:
                    conditions[jobs[job]] = job.result()
                except Exception as e:  # the note's own words still give an order
                    tqdm.write(f"{jobs[job]}: no conditions, using the note only: {type(e).__name__}: {e}")
        path.write_text(json.dumps(conditions, indent=1, ensure_ascii=False), encoding="utf-8")
    # Word weights come from the whole cohort, so they do not depend on --patients.
    cohort = load_cohort(args.cohort)
    if args.filter == "embeddings":
        file = ROOT / "prefilter" / "cache" / f"{args.cohort}_short.npz"
        hint = f"Run first: prefilter/.venv/Scripts/python prefilter/embed_short.py --cohort {args.cohort} --conditions \"{path}\""
        if args.cohort == TEST_COHORT:
            hint += " --final-test"
        if not file.exists():
            sys.exit(f"{file} is missing. {hint}")
        sorter = EmbeddingPrefilter(cohort, EmbeddingPrefilter.load_vectors(file))
    else:
        sorter = Prefilter(cohort)
    try:
        return {p["patient_id"]: sorter.order(p, conditions.get(p["patient_id"], [])) for p in patients}
    except MissingVectors as e:
        sys.exit(f"No vector for {str(e)!r}. {hint}")


def run_model(args, prompts, patients: list, predictions: dict, path: Path) -> int:
    """Fills in the missing predictions. Returns how many failed."""
    todo = [
        (p, t) for p in patients for t in p["trials"]
        if (p["patient_id"], t["NCTID"]) not in predictions
    ]
    if not todo:
        return 0
    llm = connect(args)

    # A stopped run can leave a half-written last line: start on a fresh one.
    torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
    failed = 0
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        if torn:
            f.write("\n")
        jobs = {pool.submit(predict, llm, prompts, p, t, args.chunk): (p["patient_id"], t["NCTID"]) for p, t in todo}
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
    if not args.name and args.prefilter:
        name += f"_top{args.prefilter}"
        if args.filter == "embeddings":  # _topN alone is the word filter, as in older runs
            name += "_embeddings"
    if not args.name and args.chunk:
        name += f"_chunk{args.chunk}"
    out = ROOT / "results" / name
    check_config(out, args, prompts)

    patients = load_cohort(args.cohort, args.patients, args.trials, args.seed)
    if args.patient:
        patients = [p for p in patients if p["patient_id"] == args.patient]
        if not patients:
            sys.exit(f"No patient {args.patient} in {args.cohort}.")
    n_pairs = sum(len(p["trials"]) for p in patients)
    skipped = {p["patient_id"]: [] for p in patients}
    if args.prefilter:
        ordered = prefilter(args, patients, out / "conditions.json")
        skipped = {pid: trials[args.prefilter :] for pid, trials in ordered.items()}
        patients = [p | {"trials": ordered[p["patient_id"]][: args.prefilter]} for p in patients]
    predictions = load_predictions(out / "predictions.jsonl")
    if args.score_only:
        failed = sum((p["patient_id"], t["NCTID"]) not in predictions for p in patients for t in p["trials"])
    else:
        failed = run_model(args, prompts, patients, predictions, out / "predictions.jsonl")

    labels = load_labels(args.cohort)
    rankings, per_patient = {}, []
    for patient in patients:
        pid = patient["patient_id"]
        # Failed trials go last, then those the prefilter skipped. Ties keep their order.
        scores = {
            t["NCTID"]: trial_score(predictions[pid, t["NCTID"]])
            if (pid, t["NCTID"]) in predictions else None
            for t in patient["trials"]
        }
        order = sorted(scores, key=lambda t: float("inf") if scores[t] is None else -scores[t])
        rankings[pid] = [{"trial_id": t, "score": scores[t]} for t in order]
        rankings[pid] += [
            {"trial_id": t["NCTID"], "score": None, "skipped": True} for t in skipped[pid]
        ]
        order += [t["NCTID"] for t in skipped[pid]]
        if args.prefilter:
            place = {t["NCTID"]: i for i, t in enumerate(patient["trials"] + skipped[pid])}
            for entry in rankings[pid]:
                entry["prefilter_place"] = place[entry["trial_id"]]
        per_patient.append(evaluate_patient(order, labels[pid]))
    metrics = mean_metrics(per_patient)

    n_checked = sum(len(p["trials"]) for p in patients)
    summary = {
        "patients": len(patients),
        "pairs": n_pairs,
        "checked_pairs": n_checked,
        "failed_pairs": failed,
        "full_cohort": not (args.patients or args.patient or args.trials),
        "metrics": metrics,
        "per_patient": {p["patient_id"]: m for p, m in zip(patients, per_patient)},
    }
    (out / "rankings.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{args.cohort}, {args.model}, prompt {args.prompt}: {len(patients)} patients, {n_checked} of {n_pairs} pairs checked")
    for metric, value in metrics.items():
        print(f"  {metric:<22}{value:.4f}")
    if failed:
        print(f"  {failed} pairs failed and were ranked last. Run again to retry them.")
    if not summary["full_cohort"]:
        print("  Subset only: scores are not comparable with a full run.")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
