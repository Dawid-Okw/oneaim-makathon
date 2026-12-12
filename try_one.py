#!/usr/bin/env python3
"""Run one patient against one trial and print every step.

    python try_one.py
    python try_one.py --patient sigir-20141 --trial NCT01724996
    python try_one.py --show-prompts
"""

import argparse
import sys

from run_experiment import ensure_nltk_data
from trialgpt.aggregation import aggregate, get_aggregation_prompt
from trialgpt.data import DEV_COHORTS, load_cohort, load_labels
from trialgpt.llm import LLM, ModelUnavailable
from trialgpt.matching import get_matching_prompt, match, number_sentences, split_criteria
from trialgpt.models import DEFAULT_MODEL, resolve
from trialgpt.prompts import DEFAULT_PROMPT, PromptError, Prompts
from trialgpt.scoring import aggregation_score, matching_score


def title(text):
    print(f"\n=== {text} ===")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cohort", choices=DEV_COHORTS, default="sigir")
    ap.add_argument("--patient", help="patient id (default: the first one)")
    ap.add_argument("--trial", help="trial id (default: the patient's trial with the shortest criteria)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="short name or Ollama tag (default: %(default)s, set in models.toml)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt version, a file in prompts/ (default: %(default)s)")
    ap.add_argument("--base-url")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--show-prompts", action="store_true", help="also print what the model is sent")
    args = ap.parse_args()
    ensure_nltk_data()
    try:
        prompts = Prompts(args.prompt)
    except PromptError as e:
        sys.exit(str(e))

    patients = {p["patient_id"]: p for p in load_cohort(args.cohort)}
    pid = args.patient or min(patients)
    if pid not in patients:
        sys.exit(f"No patient {pid} in {args.cohort}.")
    trials = {t["NCTID"]: t for t in patients[pid]["trials"]}
    if args.trial and args.trial not in trials:
        sys.exit(f"{args.trial} is not a candidate trial of {pid}.")
    criteria = {
        tid: {k: split_criteria(t[f"{k}_criteria"]) for k in ("inclusion", "exclusion")}
        for tid, t in trials.items()
    }
    # Shortest trial that has both kinds of criteria, so the example is quick.
    both = [t for t, c in criteria.items() if c["inclusion"] and c["exclusion"]]
    tid = args.trial or min(
        both or trials, key=lambda t: sum(len(x) for c in criteria[t].values() for x in c)
    )
    trial = trials[tid]
    note = number_sentences(patients[pid]["patient"])

    llm = LLM(resolve(args.model), args.base_url, args.num_ctx)
    try:
        llm.check()
    except ModelUnavailable as e:
        sys.exit(str(e))

    title(f"PATIENT {pid}")
    print(note)
    title(f"TRIAL {tid}")
    print(trial["brief_title"])

    if args.show_prompts:
        for kind, items in criteria[tid].items():
            if items:
                title(f"PROMPT: {kind} criteria")
                print("\n\n".join(get_matching_prompt(prompts, trial, kind, items, note)))

    print("\nChecking the criteria...", flush=True)
    matching = match(llm, prompts, note, trial)
    for kind, answers in matching.items():
        title(f"{kind.upper()} CRITERIA")
        for number, (reasoning, sentences, label) in answers.items():
            print(f"[{number}] {criteria[tid][kind][int(number)]}")
            print(f"    label:     {label}")
            print(f"    reasoning: {reasoning}")
            print(f"    evidence:  sentences {sentences}")

    if args.show_prompts:
        title("PROMPT: final scores")
        print("\n\n".join(get_aggregation_prompt(prompts, note, matching, trial)))

    print("\nScoring the trial...", flush=True)
    scores = aggregate(llm, prompts, note, matching, trial)
    title("FINAL SCORE")
    print(f"Relevance R = {scores['relevance_score_R']}: {scores['relevance_explanation']}")
    print(f"Eligibility E = {scores['eligibility_score_E']}: {scores['eligibility_explanation']}")
    rules, model = matching_score(matching), aggregation_score(scores)
    print(f"\nrules {rules:.2f} + model {model:.2f} = {rules + model:.2f}  (from -2 to 3)")
    print(f"Human label: {load_labels(args.cohort)[pid][tid]}  (0, 1 or 2, see README)")


if __name__ == "__main__":
    main()
