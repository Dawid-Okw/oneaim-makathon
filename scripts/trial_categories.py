#!/usr/bin/env python3
"""Which kinds of eligible trials does the prefilter drop? (TREC 2021, best 75 per patient)

    python scripts/trial_categories.py

Sorts every trial by the study type and primary purpose that its sponsor entered on
ClinicalTrials.gov. The dataset does not have these fields, so the first run downloads them
(public, only trial ids are sent). 134 eligible trials have no clear purpose there; those that
give the patient a treatment or a prevention were sorted by hand, see BY_HAND.
Saves results/trial_categories/eligible_trials.csv, one row per eligible patient-trial pair.
"""

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trialgpt.ranker import TOP, Dataset  # noqa: E402

OUT = ROOT / "results" / "trial_categories"
REGISTRY = OUT / "registry.json"
FINAL = ROOT / "results" / "trec_2021_medgemma-26b_lora_v1_4bit_embeddings" / "rankings.json"
FIELDS = "NCTId,BriefTitle,StudyType,DesignPrimaryPurpose,InterventionType,OverallStatus,Phase,PatientRegistry"

HELPS = [
    "Drug or biologic, Phase 1 to 3", "Drug or biologic, Phase 4 or no phase", "Surgery, procedure or radiation",
    "Device", "Diet or supplement", "Exercise, therapy, self-management, other", "Supportive care (symptoms, side effects)",
]
OTHER = [
    "Observational study", "Patient registry", "Prevention (vaccines, complications)", "Diagnostic or screening",
    "Basic science", "Health services research", "Other or no purpose given",
]
PURPOSE = {
    "PREVENTION": OTHER[2], "DIAGNOSTIC": OTHER[3], "SCREENING": OTHER[3], "BASIC_SCIENCE": OTHER[4],
    "HEALTH_SERVICES_RESEARCH": OTHER[5], "SUPPORTIVE_CARE": HELPS[6],
}
# Purpose missing or "other" in the registry, read one by one. Not listed here = stays "other".
BY_HAND = {
    "TREATMENT": """NCT00088699 NCT00106938 NCT00310310 NCT00641108 NCT00655057 NCT00670202 NCT00833989 NCT00966719
        NCT01027559 NCT01085318 NCT01681641 NCT01949532 NCT02133898 NCT02223299 NCT02258217 NCT02634216 NCT02706262
        NCT02869958 NCT02960503 NCT03036267 NCT03062111 NCT03130101 NCT03133897 NCT03240731 NCT03350529 NCT03388268
        NCT03396666 NCT03559556 NCT03563313 NCT03793192 NCT03796598 NCT03840005 NCT04059679 NCT04091971 NCT04131166
        NCT04357132 NCT04604977 NCT04752202 NCT04817735 NCT00086671 NCT00139880 NCT00232557 NCT00276146 NCT00287508
        NCT00301509 NCT00466713 NCT00483912 NCT00498238 NCT00639392 NCT00718601 NCT00908804 NCT00918411 NCT00970567
        NCT01190332 NCT01241994 NCT01312025 NCT01349998 NCT01376817 NCT01421355 NCT01571141 NCT01630096 NCT01652963
        NCT01695031 NCT01750515 NCT02702947 NCT02607527 NCT03042065 NCT03214926 NCT04679662 NCT04820764 NCT00124033""",
    "PREVENTION": """NCT00178451 NCT00203255 NCT00475514 NCT00814385 NCT00987350 NCT01178372 NCT01385215 NCT01596153
        NCT01652066 NCT01818180""",
}
BY_HAND = {t: purpose for purpose, ids in BY_HAND.items() for t in ids.split()}


def registry(ids: list) -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    out = {}
    for i in range(0, len(ids), 150):
        query = urllib.parse.urlencode({"filter.ids": ",".join(ids[i : i + 150]), "fields": FIELDS, "pageSize": 1000})
        request = urllib.request.Request("https://clinicaltrials.gov/api/v2/studies?" + query, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as r:
            for s in json.load(r)["studies"]:
                s = s["protocolSection"]
                design = s.get("designModule", {})
                out[s["identificationModule"]["nctId"]] = {
                    "title": s["identificationModule"]["briefTitle"], "type": design.get("studyType"),
                    "purpose": design.get("designInfo", {}).get("primaryPurpose"),
                    "registry": bool(design.get("patientRegistry")), "phases": design.get("phases", []),
                    "interventions": sorted({x["type"] for x in s.get("armsInterventionsModule", {}).get("interventions", [])}),
                    "status": s["statusModule"]["overallStatus"],
                }
        time.sleep(0.3)
    missing = set(ids) - set(out)
    if missing:
        sys.exit(f"{len(missing)} trials not found on ClinicalTrials.gov: {sorted(missing)[:10]}")
    OUT.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(out, indent=0), encoding="utf-8")
    return out


def category(trial_id: str, s: dict, by_hand: bool = True) -> str:
    if s["type"] == "OBSERVATIONAL":
        return OTHER[1] if s["registry"] else OTHER[0]
    purpose = "TREATMENT" if s["type"] == "EXPANDED_ACCESS" else s["purpose"]
    if by_hand and trial_id in BY_HAND:
        purpose = BY_HAND[trial_id]
    if purpose != "TREATMENT":
        return PURPOSE.get(purpose, OTHER[6])
    kinds = set(s["interventions"])
    if kinds & {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}:
        return HELPS[0] if set(s["phases"]) & {"EARLY_PHASE1", "PHASE1", "PHASE2", "PHASE3"} else HELPS[1]
    if kinds & {"PROCEDURE", "RADIATION"}:
        return HELPS[2]
    return HELPS[3] if "DEVICE" in kinds else HELPS[4] if "DIETARY_SUPPLEMENT" in kinds else HELPS[5]


def lost(rows: list) -> tuple:
    """(share of all rows, mean of the patients' shares)"""
    per = {}
    for r in rows:
        per.setdefault(r["patient"], []).append(not r["kept"])
    return np.mean([not r["kept"] for r in rows]), np.mean([np.mean(v) for v in per.values()])


def line(name: str, rows: list) -> str:
    pooled, mean = lost(rows)
    gone = sum(not r["kept"] for r in rows)
    return f"{name:45}{len(rows):9}{len(rows) - gone:7}{gone:9}{pooled:9.1%}{mean:13.1%}"


def main():
    d = Dataset("embeddings")
    info = registry(sorted({t for ids in d.order.values() for t in ids}))

    def eligible(order: dict) -> list:
        return [
            {"patient": p, "trial": t, "place": i + 1, "kept": i < TOP, "category": category(t, info[t])}
            for p, ids in order.items() for i, t in enumerate(ids) if d.labels[p][t] == 2
        ]

    rows = eligible(d.order)
    helps = [r for r in rows if r["category"] in HELPS]
    rest = [r for r in rows if r["category"] in OTHER]
    print(f"{'Eligible trials':45}{'all':>9}{'kept':>7}{'dropped':>9}{'lost':>9}{'per patient':>13}")
    for title, names, part in (("COULD HELP THE PATIENT", HELPS, helps), ("OTHER", OTHER, rest)):
        print(line(title, part))
        for c in names:
            print(line("  " + c, [r for r in part if r["category"] == c]))
    print(line("ALL", rows))

    diff = []
    for p in d.order:
        a, b = ([not r["kept"] for r in part if r["patient"] == p] for part in (helps, rest))
        if a and b:
            diff.append(np.mean(a) - np.mean(b))
    print(f"\nLoss of helpful minus loss of other, same patient: {np.mean(diff):+.1%} (standard error {np.std(diff, ddof=1) / len(diff) ** 0.5:.1%}, {len(diff)} patients)")

    count = lambda part, p: sum(r["patient"] == p for r in part)
    total = {p: count(helps, p) for p in d.order}
    kept = {p: count([r for r in helps if r["kept"]], p) for p in d.order}
    print(f"Helpful trials per patient: median {np.median(list(total.values())):.0f} before, {np.median(list(kept.values())):.0f} after the filter")
    for n in (1, 5, 10):
        print(f"  patients with at least {n}: {sum(v >= n for v in total.values())} before, {sum(v >= n for v in kept.values())} after")
    for low, high in ((1, 10), (11, 30), (31, 60), (61, 999)):
        ps = [p for p in total if low <= total[p] <= high]
        a, k = sum(total[p] for p in ps), sum(kept[p] for p in ps)
        print(f"  {low} to {high} helpful trials: {len(ps)} patients, {a} trials, {a - k} dropped ({1 - k / a:.0%})")
    print(f"Most that 75 places could keep: {sum(min(v, TOP) for v in total.values())} of {len(helps)} helpful, "
          f"{sum(min(sum(r['patient'] == p for r in rows), TOP) for p in d.order)} of {len(rows)} in total")

    # What the doctor sees: the top 10 of the final system.
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    top = [(p, t) for p, ids in final.items() for t in ids[:10]]
    good = [(p, t) for p, t in top if d.labels[p][t] == 2]
    print(f"\nFinal top 10: {len(top)} places, {len(good)} eligible, {sum(category(t, info[t]) in HELPS for _, t in good)} eligible and helpful, "
          f"{sum(category(t, info[t]) in HELPS for _, t in top)} helpful with any label")

    shown = {p: sorted(ids[:TOP], key=lambda t: category(t, info[t], by_hand=False) in OTHER[:6])[:10] for p, ids in final.items()}
    both = sum(d.labels[p][t] == 2 and category(t, info[t]) in HELPS for p, ids in shown.items() for t in ids)
    print(f"Same scores, trials that cannot help moved down: {both} eligible and helpful")

    # The same filter, but trials that cannot help go to the end. Registry fields only, no hand sorting.
    first = {p: sorted(ids, key=lambda t: category(t, info[t], by_hand=False) in OTHER[:6]) for p, ids in d.order.items()}
    again = eligible(first)
    print("\nIf the filter put trials that could help first:")
    print(line("COULD HELP THE PATIENT", [r for r in again if r["category"] in HELPS]))
    print(line("OTHER", [r for r in again if r["category"] in OTHER]))

    still = {"RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION", "AVAILABLE"}
    print("\nHelpful and open today:", line("", [r for r in helps if info[r["trial"]]["status"] in still]).split())

    with open(OUT / "eligible_trials.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["patient", "trial", "title", "could help", "category", "filter place", "kept", "registry purpose", "sorted by hand", "status"])
        for r in sorted(rows, key=lambda r: (int(r["patient"][9:]), r["place"])):
            s = info[r["trial"]]
            w.writerow([r["patient"], r["trial"], s["title"], "yes" if r["category"] in HELPS else "no", r["category"], r["place"],
                        "yes" if r["kept"] else "no", s["purpose"] or s["type"], "yes" if r["trial"] in BY_HAND else "", s["status"]])


if __name__ == "__main__":
    main()
