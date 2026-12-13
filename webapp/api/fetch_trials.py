#!/usr/bin/env python3
"""Downloads what our dataset does not have from ClinicalTrials.gov (public, no key).
Only trial ids and the search for Germany are sent, never anything about a patient.

    python webapp/api/fetch_trials.py research   # country, status, category of our 26,628 trials
    python webapp/api/fetch_trials.py germany    # all trials recruiting in Germany, complete
"""

import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.config import CACHE, DATA  # noqa: E402

from trial_categories import HELPS, category  # noqa: E402

API = "https://clinicaltrials.gov/api/v2/studies"
RESEARCH = DATA / "research_tags.json.gz"
GERMANY = DATA / "germany.json.gz"
GERMANY_VECTORS = CACHE / "germany_short.npz"
TAG_FIELDS = ("NCTId,OverallStatus,StudyType,DesignPrimaryPurpose,InterventionType,Phase,PatientRegistry,"
              "LeadSponsorName,StartDate,LastUpdatePostDate,LocationCountry,LocationCity")
FULL_FIELDS = TAG_FIELDS + (",BriefTitle,OfficialTitle,BriefSummary,Condition,InterventionName,EnrollmentCount,"
                            "EligibilityCriteria,Sex,MinimumAge,MaximumAge,HealthyVolunteers,PrimaryOutcomeMeasure,"
                            "LocationFacility,LocationStatus,CentralContactName,CentralContactPhone,CentralContactEMail")
RECRUITING_IN_GERMANY = "SEARCH[Location](AREA[LocationCountry]Germany AND AREA[LocationStatus]RECRUITING)"


# --- Download -------------------------------------------------------------------

def get(url: str) -> dict:
    """Tries three times: a single lost connection must not stop a long download."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))


def search(**query) -> list:
    studies, query = [], query | {"pageSize": 1000}
    while True:
        page = get(f"{API}?{urllib.parse.urlencode(query)}")
        studies += page["studies"]
        if not page.get("nextPageToken"):
            return studies
        query["pageToken"] = page["nextPageToken"]


def save(path: Path, value) -> None:
    """Written next to the old file first, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    # mtime=0: the same content gives the same file, so git only sees real changes.
    new.write_bytes(gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0))
    new.replace(path)


def load(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()))


# --- One registry record ----------------------------------------------------------

def tags(nct: str, study: dict) -> dict:
    """What the filters and the tags on a result need."""
    s = study["protocolSection"]
    design = s.get("designModule", {})
    places = s.get("contactsLocationsModule", {}).get("locations", [])
    kind = category(nct, {
        "type": design.get("studyType"), "purpose": design.get("designInfo", {}).get("primaryPurpose"),
        "registry": bool(design.get("patientRegistry")), "phases": design.get("phases", []),
        "interventions": [x["type"] for x in s.get("armsInterventionsModule", {}).get("interventions", []) if "type" in x],
    })
    status = s["statusModule"]
    return {
        "status": status["overallStatus"],
        "category": kind,
        "helps": kind in HELPS,
        "study_type": design.get("studyType"),
        "countries": sorted({p["country"] for p in places if p.get("country")}),
        "cities": sorted({p["city"] for p in places if p.get("country") == "Germany" and p.get("city")}),
        "sponsor": s.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name"),
        "start": status.get("startDateStruct", {}).get("date"),
        "updated": status.get("lastUpdatePostDateStruct", {}).get("date"),
    }


BULLET = re.compile(r"^(\s*)(?:[*•-]|\d{1,2}[.)])\s+")
NUMBERING = re.compile(r"^[\s*•#-]*(?:\d{1,2}[.)]?)*\s*")  # "* ", "5.2. ", "7.1.2 "
HEADER = re.compile(r"^(?:[\w/&()-]+[\s-]+){0,5}?(inclusion|exclusion)s?\b(?:\s*criteri(?:a|on))?", re.I)
EXCLUDES = re.compile(r"\b(exclusions?|excluded|ineligible|not (?:be )?eligible|not be (?:included|enrolled))\b", re.I)


def header(line: str):
    """("inclusion" or "exclusion", text after it) if the line starts a section."""
    text = line[NUMBERING.match(line).end():].strip()
    plain = text.strip("*_# ")
    both = re.search(r"inclusion", plain, re.I) and re.search(r"exclusion", plain, re.I)
    if re.search(r"(:|\bfollowing|\bbelow)$", plain) and EXCLUDES.search(plain) and not both:
        return "exclusion", ""  # "Patients are excluded if any of the following applies:"
    m = HEADER.match(plain)
    if not m or both or re.search(r"\b(no|not|any|with|of|fulfil\w*|meet\w*)\b", plain[: m.start(1)], re.I):
        return None  # "Lack of compliance with any inclusion criterion"
    part, rest = m[1].lower(), plain[m.end():]
    if not rest.strip(" :-"):
        return part, ""
    if re.match(r"\s*\([^)]{1,60}\)\s*:?$|[^:.]{1,60}:$", rest):  # "(PD)", " for part A:"
        return part, ""
    if not BULLET.match(line) and re.match(r"\s+(applicable|for)\b[^.]{1,50}$", rest):
        return part, ""
    if "criteri" in m[0].lower() and len(m[0].split()) <= 3:
        if rest.lstrip().startswith(":"):  # "Exclusion criteria: none"
            return part, rest.strip(" :")
        if re.match(r"\s+[A-Z][a-z]", rest) and not BULLET.match(line):  # "Exclusion Criteria Failure to ..."
            return part, rest.strip()
    return None


def split_eligibility(text: str) -> dict:
    """{"inclusion": [criterion], "exclusion": [criterion]}. A sub-item stays with the line
    that introduces it, because "one of the following:" means nothing alone."""
    text = re.sub(r"\\([^\w\s])", r"\1", text.replace("\r", ""))  # "\>" in the registry's markdown
    found, part = {"inclusion": [], "exclusion": []}, "inclusion"
    base, new = None, True
    for line in text.split("\n"):
        if not line.strip():
            new = True
            continue
        start = header(line)
        if start:
            part, base, new = start[0], None, True
            if len(start[1]) >= 5:
                found[part].append(start[1])
            continue
        bullet, items = BULLET.match(line), found[part]
        content = line[bullet.end():].strip() if bullet else line.strip()
        if bullet:
            indent = len(bullet[1])
            base = indent if base is None else min(base, indent)
            if indent > base and items:
                items[-1] += f"\n- {content}"
            else:
                items.append(content)
        elif new or not items:
            items.append(content)
            base = None
        else:
            items[-1] += " " + content
        new = False
    return found


def age_and_sex(e: dict) -> list:
    """The registry keeps age and sex in their own fields, often not in the criteria text.
    As criteria, they reach both the age filter and the model."""
    low, high = e.get("minimumAge"), e.get("maximumAge")
    out = []
    if low and high:
        out.append(f"Age {low.lower()} to {high.lower()}")
    elif low or high:
        out.append(f"Age at least {low.lower()}" if low else f"Age up to {high.lower()}")
    if e.get("sex") in ("FEMALE", "MALE"):
        out.append(f"Sex: {e['sex'].lower()} only")
    return out


PHASES = {"EARLY_PHASE1": "Early Phase 1", "PHASE1": "Phase 1", "PHASE2": "Phase 2", "PHASE3": "Phase 3", "PHASE4": "Phase 4"}


def full_trial(study: dict) -> dict:
    """A trial in the form of our dataset, with the tags and details under "meta"."""
    s = study["protocolSection"]
    ids, e = s["identificationModule"], s.get("eligibilityModule", {})
    design, outcomes = s.get("designModule", {}), s.get("outcomesModule", {})
    contacts = s.get("contactsLocationsModule", {})
    criteria = split_eligibility(e.get("eligibilityCriteria", ""))
    drugs = list(dict.fromkeys(x["name"] for x in s.get("armsInterventionsModule", {}).get("interventions", []) if x.get("name")))
    diseases = s.get("conditionsModule", {}).get("conditions", [])
    nct = ids["nctId"]
    german = [p for p in contacts.get("locations", []) if p.get("country") == "Germany"]
    return {
        "NCTID": nct,
        "brief_title": ids["briefTitle"],
        "phase": "/".join(PHASES[p] for p in design.get("phases", []) if p in PHASES),
        "drugs": str(drugs), "drugs_list": drugs,
        "diseases": str(diseases), "diseases_list": diseases,
        "enrollment": str(design.get("enrollmentInfo", {}).get("count", "")),
        "inclusion_criteria": "\n\n".join(["inclusion criteria:", *age_and_sex(e), *criteria["inclusion"]]),
        "exclusion_criteria": "\n\n".join(criteria["exclusion"]),
        "brief_summary": re.sub(r"\\([^\w\s])", r"\1", s.get("descriptionModule", {}).get("briefSummary", "")),
        "meta": tags(nct, study) | {
            # Only where a patient can take part now: a trial also lists closed and withdrawn sites.
            "cities": sorted({p["city"] for p in german if p.get("city") and p.get("status") == "RECRUITING"}),
            "official_title": ids.get("officialTitle"),
            "sex": e.get("sex"), "min_age": e.get("minimumAge"), "max_age": e.get("maximumAge"),
            "outcomes": [x["measure"] for x in outcomes.get("primaryOutcomes", []) if x.get("measure")][:5],
            "sites": [{"facility": p.get("facility"), "city": p.get("city"), "status": p.get("status")}
                      for p in german],
            "contacts": [{k: c.get(k) for k in ("name", "phone", "email")} for c in contacts.get("centralContacts", [])],
        },
    }


# --- The two downloads --------------------------------------------------------------

def research() -> dict:
    import pipeline

    ids = [t["NCTID"] for t in pipeline.database()]
    out = {}
    for i in range(0, len(ids), 150):
        for study in search(**{"filter.ids": ",".join(ids[i : i + 150]), "fields": TAG_FIELDS}):
            nct = study["protocolSection"]["identificationModule"]["nctId"]
            out[nct] = tags(nct, study)
        print(f"\r{min(i + 150, len(ids)):,} of {len(ids):,}", end="", flush=True)
        time.sleep(0.2)
    print()
    wanted = set(ids)
    for nct in sorted(wanted - set(out)):  # renamed trials: the registry redirects to the new id
        try:
            study = get(f"{API}/{nct}")
            new = study["protocolSection"]["identificationModule"]["nctId"]
            out[nct] = tags(nct, study) | {"new_id": new}
            print(f"{nct} is now {new}")
        except urllib.error.HTTPError as e:
            print(f"{nct}: not found ({e.code})")
    out = {nct: out[nct] for nct in sorted(wanted & set(out))}
    save(RESEARCH, {"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "trials": out})
    print(f"{len(out):,} of {len(ids):,} trials saved in {RESEARCH}")
    return out


def germany() -> dict:
    studies = search(**{"filter.overallStatus": "RECRUITING", "query.locn": RECRUITING_IN_GERMANY, "fields": FULL_FIELDS})
    trials = sorted((full_trial(s) for s in studies), key=lambda t: t["NCTID"])
    if not trials:
        raise RuntimeError("ClinicalTrials.gov returned no trials: the old snapshot is kept")
    vectors(trials)  # first: a snapshot without its vectors would be useless
    value = {"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "trials": trials}
    save(GERMANY, value)
    print(f"{len(trials):,} trials saved in {GERMANY}")
    return value


def vectors(trials: list, batch: int = 64) -> None:
    """MedCPT vectors of titles and diseases, like demo/embed_trials.py. Only new texts are computed."""
    import numpy as np

    import pipeline

    texts = sorted({x for t in trials for x in (t["brief_title"], *t["diseases_list"])}, key=lambda x: (len(x), x))
    known = pipeline.EmbeddingPrefilter.load_vectors(GERMANY_VECTORS) if GERMANY_VECTORS.exists() else {}
    missing = [t for t in texts if t not in known]
    for i in range(0, len(missing), batch):
        pipeline.add_vectors(known, missing[i : i + batch])
        print(f"\rVectors: {min(i + batch, len(missing)):,} of {len(missing):,}", end="", flush=True)
    if missing:
        print()
    GERMANY_VECTORS.parent.mkdir(parents=True, exist_ok=True)
    new = GERMANY_VECTORS.with_name("germany_short.new.npz")
    np.savez(new, texts=np.array(texts), vectors=np.array([known[t] for t in texts]).astype(np.float16))
    new.replace(GERMANY_VECTORS)


if __name__ == "__main__":
    jobs = {"research": research, "germany": germany}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
