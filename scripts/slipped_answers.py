#!/usr/bin/env python3
"""How often does a saved answer talk about a neighbouring criterion?

    python scripts/slipped_answers.py trec_2021_medgemma-26b_top75 <other run> ...

A rough estimate from word overlap, to compare runs: an answer counts as slipped if its
reasoning shares almost no words with its own criterion (at most 15%) but at least half
of the words that are special to one of the two criteria before or after it. Only pairs
that all runs answered are counted. Reads no labels and calls no model.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run_experiment import load_predictions  # noqa: E402
from trialgpt.data import load_cohort  # noqa: E402
from trialgpt.matching import split_criteria  # noqa: E402

COMMON = set(
    "patient patients the and for with not that this have has any are was from note criterion which does than "
    "other who will must been mention inclusion exclusion information there trial study".split()
)
GROUPS = [(5, "up to 5"), (10, "6 to 10"), (20, "11 to 20"), (40, "21 to 40"), (10**9, "over 40")]


def words(text: str) -> set:
    return {w[:7] for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in COMMON}


def slipped(criteria: list, i: int, reasoning: set) -> bool:
    own = criteria[i]
    if not own or len(own & reasoning) / len(own) > 0.15:
        return False
    for j in (i - 2, i - 1, i + 1, i + 2):
        if 0 <= j < len(criteria):
            special = criteria[j] - own
            if len(special) >= 2 and len(special & reasoning) / len(special) >= 0.5:
                return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="folder names in results/")
    args = ap.parse_args()
    runs, cohorts = {}, set()
    for name in args.runs:
        folder = ROOT / "results" / Path(name).name
        if not (folder / "config.json").exists():
            sys.exit(f"No run in {folder}")
        cohorts.add(json.loads((folder / "config.json").read_text(encoding="utf-8"))["cohort"])
        runs[name] = load_predictions(folder / "predictions.jsonl")
    if len(cohorts) > 1:
        sys.exit("These runs use different cohorts.")
    trials = {t["NCTID"]: t for p in load_cohort(cohorts.pop()) for t in p["trials"]}
    shared = set.intersection(*(set(r) for r in runs.values()))
    print(f"{len(shared)} pairs in common\n")
    print(f"{'slipped answers by list length':<46}" + "".join(f"{g:>10}" for _, g in GROUPS) + f"{'all':>10}{'pairs':>10}")
    for name, predictions in runs.items():
        total, bad, pairs = Counter(), Counter(), set()
        for pair in shared:
            for kind, answers in predictions[pair]["matching"].items():
                criteria = [words(c) for c in split_criteria(trials[pair[1]][f"{kind}_criteria"])]
                group = next(g for limit, g in GROUPS if len(criteria) <= limit)
                for i in range(len(criteria)):
                    total[group] += 1
                    if slipped(criteria, i, words(answers[str(i)][0])):
                        bad[group] += 1
                        pairs.add(pair)
        row = [bad[g] / max(total[g], 1) for _, g in GROUPS]
        row += [sum(bad.values()) / max(sum(total.values()), 1), len(pairs) / max(len(shared), 1)]
        print(f"{name:<46}" + "".join(f"{x:>10.1%}" for x in row))


if __name__ == "__main__":
    main()
