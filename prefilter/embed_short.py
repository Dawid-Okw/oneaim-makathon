#!/usr/bin/env python3
"""Vectors for the prefilter: every condition of the patients, and every title and
target disease of their trials, each on its own. Saved in prefilter/cache/<cohort>_short.npz.

    python prefilter/embed_short.py --cohort trec_2021 --conditions results/trec_2021_medgemma-26b_conditions.json

Texts that already have a vector are skipped, so running it for new conditions takes seconds.
Uses the environment of this folder (see README.md). The filter itself only reads the file.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefilter.embed import encode
from trialgpt.data import DEV_COHORTS, TEST_COHORT, load_cohort


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=DEV_COHORTS + [TEST_COHORT], required=True)
    ap.add_argument("--conditions", type=Path, required=True, help="the conditions.json of a run")
    ap.add_argument("--final-test", action="store_true", help=f"required for {TEST_COHORT}")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    if args.cohort == TEST_COHORT and not args.final_test:
        ap.error(f"{TEST_COHORT} is the final test. Add --final-test, once, with the finished system.")

    conditions = json.loads(args.conditions.read_text(encoding="utf-8"))
    texts = {c for listed in conditions.values() for c in listed}
    for p in load_cohort(args.cohort):
        for t in p["trials"]:
            texts |= {t["brief_title"], *t["diseases_list"]}
    path = HERE / "cache" / f"{args.cohort}_short.npz"
    known, old = [], None
    if path.exists():
        with np.load(path) as saved:
            known, old = saved["texts"].tolist(), saved["vectors"]
    texts = sorted(texts - set(known))
    if not texts:
        sys.exit(f"Nothing to do: {path} already has every text.")
    # The query encoder for both sides: it is the one trained on short texts.
    vectors = encode("ncbi/MedCPT-Query-Encoder", texts, args.batch_size)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors.astype(np.float16)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        path,
        texts=np.array(known + texts),
        vectors=vectors if old is None else np.concatenate([old, vectors]),
    )
    print(f"{len(texts)} new texts saved in {path}, {len(known) + len(texts)} in total")


if __name__ == "__main__":
    main()
