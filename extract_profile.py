#!/usr/bin/env python3
"""Print the profile of one patient as JSON: what the UI shows the doctor.

    python extract_profile.py --cohort trec_2021 --patient trec-202162 --model medgemma
    python extract_profile.py --note note.txt --model medgemma
"""

import argparse
import json
import sys
from pathlib import Path

from trialgpt.data import DEV_COHORTS, load_cohort
from trialgpt.llm import LLM, ModelUnavailable
from trialgpt.models import DEFAULT_MODEL, resolve
from trialgpt.patient_profile import create_profile
from trialgpt.prefilter import MAX_CONDITIONS


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note", type=Path, help="a text file with the patient note")
    ap.add_argument("--cohort", choices=DEV_COHORTS, default="trec_2021")
    ap.add_argument("--patient", help="patient id (default: the first one)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-conditions", type=int, default=MAX_CONDITIONS, metavar="N", help="how many other conditions the model may list per patient, besides the main one and its synonyms (default: %(default)s)")
    ap.add_argument("--base-url")
    ap.add_argument("--num-ctx", type=int, default=8192)
    args = ap.parse_args()
    if args.max_conditions < 1:
        ap.error("--max-conditions must be at least 1")
    if args.note:
        note = args.note.read_text(encoding="utf-8")
    else:
        notes = {p["patient_id"]: p["patient"] for p in load_cohort(args.cohort)}
        pid = args.patient or min(notes)
        if pid not in notes:
            sys.exit(f"No patient {pid} in {args.cohort}.")
        note = notes[pid]
    llm = LLM(resolve(args.model), args.base_url, args.num_ctx)
    try:
        llm.check()
    except ModelUnavailable as e:
        sys.exit(str(e))
    print(json.dumps({"note": note, **create_profile(llm, note, args.max_conditions)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
