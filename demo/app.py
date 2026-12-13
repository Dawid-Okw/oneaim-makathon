"""Clinical trial matching demo.

    streamlit run demo/app.py

Live mode needs the model server (BASE_URL, VLLM_API_KEY in .env). Replay mode plays
back a saved run from demo/replays/, with no server: the backup for the stage.
"""

import json
import os
import time
from pathlib import Path

import streamlit as st

import pipeline as P

HERE = Path(__file__).resolve().parent
REPLAYS = HERE / "replays"
# TREC 2021 patients only, never TREC 2022 (the final test).
PRESETS = {
    "Multiple sclerosis, 20 y/o woman (trec-202137)": "trec-202137",
    "Sickle cell disease, 34 y/o man (trec-202145)": "trec-202145",
    "Asthma attack, 15 y/o boy (trec-202159)": "trec-202159",
    "Aortic stenosis, 48 y/o man (trec-20212)": "trec-20212",
    "Multiple myeloma, 64 y/o woman (trec-202117)": "trec-202117",
}
SHOW_SYMPTOMS = False  # the profile has them, but the filter does not use them: hidden for now
REPLAY_SECONDS = 30  # how long a replayed search takes
BASE_URL = os.environ.get("BASE_URL", "https://piringhologram--trialgpt-llamacpp-serve.us-east.modal.run/v1")

BADGE = {"eligible": ("Eligible", "#1a7f37"), "excluded": ("Excluded", "#b35900"),
         "irrelevant": ("Not relevant", "#6e7781"), "failed": ("Failed", "#cf222e")}
MARK = {"included": "✅", "not excluded": "✅", "not included": "❌", "excluded": "❌",
        "not enough information": "❔", "not applicable": "➖"}

st.set_page_config(page_title="Trial matching demo", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading 26,628 trials...")
def warm_up():
    P.warm_up()


warm_up()
st.markdown("""<style>
.badge{display:inline-block;padding:2px 10px;border-radius:12px;color:white;font-weight:600;font-size:0.85rem}
.truth{display:inline-block;padding:2px 8px;border-radius:12px;border:1px solid #888;font-size:0.8rem;margin-left:6px}
.chip{display:inline-block;padding:4px 12px;margin:3px;border-radius:16px;background:#e1e7f6;color:#1b2a5c;font-weight:600}
.record{background:#f1f4fb;border-radius:12px;padding:16px 22px;margin:6px 0 14px 0}
.record h4{margin:0 0 10px 0;color:#1b2a5c}
.record table{border-collapse:collapse;width:100%}
.record td{padding:5px 10px 5px 0;vertical-align:top;border:none}
.record td.k{color:#5b6478;width:170px;font-weight:600}
</style>""", unsafe_allow_html=True)


def badge(verdict: str) -> str:
    text, color = BADGE[verdict]
    return f'<span class="badge" style="background:{color}">{text}</span>'


def truth(patient_id, trial_id) -> str:
    if not patient_id:
        return ""
    label = P.all_labels().get(patient_id, {}).get(trial_id)
    text = "Ground truth: not labelled" if label is None else f"Ground truth: {P.LABEL_NAMES[label]}"
    return f'<span class="truth">{text}</span>'


# --- Input ------------------------------------------------------------------------

ss = st.session_state
st.title("From doctor's note to ranked trials")
left, right = st.columns([3, 1])
with right:
    preset = st.selectbox("Example patient", ["(write your own)", *PRESETS])
    mode = st.radio("Mode", ["Live", "Replay"], horizontal=True,
                    help="Replay plays a saved run of an example patient, without the model server.")
    top = st.number_input("Trials to check", 5, 150, P.TOP, step=5)
patient_id = PRESETS.get(preset)
if ss.get("preset") != preset:  # a new example fills the note box
    ss.preset, ss.note_text = preset, P.examples()[patient_id] if patient_id else ""
with left:
    import queue

    import voice
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    st.markdown("🎙️ **Dictate the note**")
    ctx = webrtc_streamer(
        key="dictate", mode=WebRtcMode.SENDONLY, audio_receiver_size=1024,
        media_stream_constraints={"audio": True, "video": False},
        rtc_configuration={"iceServers": []},  # localhost only: no outside server
        translations={"start": "Start dictation", "stop": "Stop"},
    )
    live_box = st.empty()
    if ctx.audio_receiver:  # recording: transcribe while the doctor speaks
        ss.live = voice.Live()
        last = time.time()
        while True:
            try:
                frames = ctx.audio_receiver.get_frames(timeout=1)
            except queue.Empty:
                if not ctx.state.playing:
                    break
                continue
            for frame in frames:
                ss.live.add(voice.frame_to_16k(frame))
            if time.time() - last > 1.5:
                text = ss.live.update()
                live_box.info(("📝 " + text) if text else "🎙️ Listening...")
                last = time.time()
    elif ss.get("live") is not None:  # just stopped: one clean pass, into the note box
        with st.spinner("Finishing the transcript..."):
            try:
                text = ss.live.final()
                if text:
                    ss.note_text = text
            except Exception as e:
                st.error(f"Could not transcribe: {e}")
        ss.live = None
    note = st.text_area("Patient note", key="note_text", height=200,
                        help="Type, paste, pick an example or dictate. You can correct a dictated note here.")

# A new note or mode starts over.
if ss.get("note") != note or ss.get("mode") != mode:
    ss.stage, ss.note, ss.mode, ss.results = None, note, mode, None
read_clicked = st.button("Read note", type="primary", disabled=not note.strip())


BASIS = {"stated": "named in the note", "inferred": "inferred from signs", "unsupported": "not supported by the note"}
SEXES = {"F": "Female", "M": "Male", None: "Not stated"}


def profile_of(r: dict) -> dict:
    """ss.read as a profile, also for replays saved before the profile existed."""
    return r if r["conditions"] and isinstance(r["conditions"][0], dict) else P.from_old_read(r)


# One color per extracted item: (soft, strong). Soft in the note, strong on hover.
PALETTE = [("#dbe4ff", "#3a5bd0"), ("#d3f9d8", "#2b8a3e"), ("#ffe8cc", "#d9480f"), ("#f3d9fa", "#9c36b5"),
           ("#c5f6fa", "#0c8599"), ("#fff3bf", "#e67700"), ("#ffdeeb", "#c2255c"), ("#e5dbff", "#6741d9"),
           ("#d0ebff", "#1971c2"), ("#e6fcf5", "#087f5b"), ("#fff4e6", "#e8590c"), ("#f8f0fc", "#ae3ec9")]


def items_of(profile: dict) -> list:
    """[(key, kind, value, item)] in display order; key names the form field."""
    sex = {"F": "Female", "M": "Male"}.get(profile["sex"]["value"], "not stated")
    age = profile["age"]["value"]
    out = [("age", "Age", f"{age:g} years" if age is not None else "not stated", profile["age"]),
           ("sex", "Sex", sex, profile["sex"])]
    others = 0
    for c in profile["conditions"]:
        if c["role"] == "main":
            out.append(("main", "Main diagnosis", c["name"], c))
        else:
            out.append((f"cond{others}", "Condition", c["name"], c))
            others += 1
    if SHOW_SYMPTOMS:
        for j, x in enumerate(profile.get("symptoms", [])):
            out.append((f"sym{j}", "Symptom", x["name"], x))
    return out


def note_html(note: str, items: list) -> str:
    """The note, each quoted passage in the color of the item it supports."""
    import html

    marks = {}
    for i, (_, _, _, item) in enumerate(items):
        for e in item.get("evidence", []):
            marks.setdefault((e["start"], e["end"]), []).append(i)
    cuts = sorted({0, len(note), *(b for span in marks for b in span)})
    text = ""
    for a, b in zip(cuts, cuts[1:]):
        ids = [i for (s0, e0), found in marks.items() if s0 <= a and b <= e0 for i in found]
        piece = html.escape(note[a:b])
        if ids:
            soft = PALETTE[ids[0] % len(PALETTE)][0]
            only_symptoms = all(items[i][0].startswith("sym") for i in ids)
            classes = " ".join(f"i{i}" for i in ids) + (" sym" if only_symptoms else "")
            text += f'<mark class="{classes}" style="--soft:{soft}">{piece}</mark>'
        else:
            text += piece
    return f'<div class="evnote">{text}</div>'


def link_css(items: list) -> str:
    """Ties each form field to its passages: hover one, the other lights up. Streamlit
    gives a container with key k the class st-key-k, so plain CSS (:has) can do it."""
    rules = [
        ".evnote{background:#f8f9fc;border-radius:12px;padding:16px 20px;line-height:1.8;font-size:15.5px;"
        "}",
        ".evnote mark{background:var(--soft);color:inherit;border-radius:4px;padding:1px 2px;transition:all .15s}",
        ".stApp:has([class*='st-key-ev_']:hover) .evnote mark,.stApp:has(.evnote mark:hover) .evnote mark{opacity:.35}",
        # Heading and note follow the page while the form scrolls. Streamlit wraps the keyed
        # block in an stLayoutWrapper as tall as the block itself, so that wrapper is the one
        # that sticks, inside the column, which is as tall as the form (checked in Chrome).
        "[data-testid='stLayoutWrapper']:has(> .st-key-evnote_col){position:sticky;top:3.75rem;z-index:2;"
        "background:white}",
        ".evnote{max-height:calc(100vh - 13rem);overflow-y:auto}",
        # Symptoms folded away: their passages in the note are not marked either.
        ".stApp:has(.st-key-symptoms_box details:not([open])) .evnote mark.sym{background:transparent;box-shadow:none}",
        "[class*='st-key-ev_']{border-radius:10px;padding:2px 8px 2px 26px;position:relative;"
        "border:1.5px solid transparent;transition:all .15s}",
        "[class*='st-key-ev_']::before{content:'';position:absolute;left:8px;top:14px;width:11px;height:11px;"
        "border-radius:50%;background:var(--strong)}",
    ]
    for i, (key, _, _, item) in enumerate(items):
        soft, strong = PALETTE[i % len(PALETTE)]
        box = f".st-key-ev_{key}"
        rules.append(f"{box}{{--strong:{strong}}}")
        if not item.get("evidence"):
            rules.append(f"{box}::before{{background:#fff;box-shadow:inset 0 0 0 2px {strong}}}")  # hollow: no quote
        rules.append(f".stApp:has({box}:hover) mark.i{i},.stApp:has(mark.i{i}:hover) mark.i{i}"
                     f"{{background:{strong};color:white;box-shadow:0 0 0 2px {strong};opacity:1}}")
        rules.append(f"{box}:hover,.stApp:has(mark.i{i}:hover) {box}{{background:{soft};border-color:{strong}}}")
    return "<style>" + "\n".join(rules) + "</style>"


def explain(item: dict) -> str:
    """Evidence line under a field: basis, reasoning and the quotes."""
    bits = []
    if item.get("basis"):
        bits.append(f"**{BASIS[item['basis']]}**")
    if item.get("reasoning"):
        bits.append(item["reasoning"])
    quotes = " ".join(f"“{e['text']}”" for e in item.get("evidence", []))
    if quotes:
        bits.append(f"Evidence: {quotes}")
    return " · ".join(bits)


def record(r: dict, original=None) -> str:
    """The patient information card; what the doctor changed is marked."""
    tag = ' <span class="truth">✏️ edited</span>'
    main = next(c for c in r["conditions"] if c["role"] == "main")
    others = [c for c in r["conditions"] if c["role"] != "main"]
    age = r["age"]["value"]
    rows = [("Age", f"{age:g} years" if age is not None else "Not stated", original and age != original["age"]["value"]),
            ("Sex", SEXES.get(r["sex"]["value"]), original and r["sex"]["value"] != original["sex"]["value"])]
    o_main = original and next(c for c in original["conditions"] if c["role"] == "main")
    rows.append(("Main diagnosis", f"<b>{main['name']}</b>", original and main["name"] != o_main["name"]))
    if main.get("synonyms") or (o_main and o_main.get("synonyms")):
        rows.append(("Also known as", ", ".join(main.get("synonyms", [])) or "None",
                     original and main.get("synonyms") != o_main.get("synonyms")))
    chips = "".join(f'<span class="chip">{c["name"]}{" ✏️" if c.get("added") else ""}</span>' for c in others)
    removed = [c["name"] for c in (original["conditions"] if original else []) if c["role"] != "main"
               and c["name"] not in {x["name"] for x in others}]
    chips += "".join(f'<span class="chip" style="text-decoration:line-through;opacity:.5">{n}</span>' for n in removed)
    rows.append(("Other conditions", chips or "None found", bool(removed) or any(c.get("added") for c in others)))
    if SHOW_SYMPTOMS and r.get("symptoms"):
        rows.append(("Symptoms", ", ".join(x["name"] for x in r["symptoms"]), False))
    body = "".join(f'<tr><td class="k">{k}</td><td>{v}{tag if edited else ""}</td></tr>' for k, v, edited in rows)
    title = "🗂️ Patient information" + (" · verified" if original else "")
    return f'<div class="record"><h4>{title}</h4><table>{body}</table></div>'


def replay_file(pid):
    return REPLAYS / f"{pid}.json" if pid else None


known = P.known_patient(note)

# --- Step 1: read -------------------------------------------------------------------

if read_clicked:
    ss.results = None
    if mode == "Replay":
        if not (known and replay_file(known).exists()):
            st.error("No saved run for this note. Use Live, or pick an example patient with a replay.")
            st.stop()
        saved = json.loads(replay_file(known).read_text(encoding="utf-8"))
        kind, at, value = saved["events"][0]
        with st.spinner("Reading the patient note..."):
            time.sleep(min(at, 2.0))  # the read step: at most 2 s in a replay
        ss.read, ss.read_at = value, at
    else:
        with st.spinner("Reading the patient note..."):
            t0 = time.time()
            ss.read = P.read(P.Model(BASE_URL), note)
            ss.read_at = round(time.time() - t0, 1)
    ss.stage = "review"

# --- Step 2: the doctor checks the information --------------------------------------

if ss.get("stage") == "review":
    r = profile_of(ss.read)
    items = items_of(r)
    flag = lambda item: " ⚠️" if item.get("needs_review") else ""
    tip = lambda item: explain(item) or "No passage of the note was quoted for this."
    st.html(link_css(items))
    if r.get("error"):
        st.warning(f"The explanations are missing ({r['error']}). The conditions are still there.")
    left, right = st.columns([3, 2], gap="large")
    with left.container(key="evnote_col"):  # heading and note: follow the page while the form scrolls
        st.markdown("#### 🗂️ Patient Information: Verification")
        st.caption("⚠️ Key information extracted from the clinical note. Please verify it before searching for trials. "
                   "Hover over a field to see where it comes from in the note. A hollow dot: nothing was quoted.")
        st.html(note_html(note, items))
    by_key = {key: item for key, _, _, item in items}
    main = by_key["main"]
    with right, st.form("verify", border=False):
        with st.container(key="ev_age"):
            age = st.text_input("Age (years)" + flag(r["age"]), "" if r["age"]["value"] is None else f"{r['age']['value']:g}",
                                help=tip(r["age"]))
        with st.container(key="ev_sex"):
            sexes = list(SEXES.values())
            sex = st.selectbox("Sex" + flag(r["sex"]), sexes, index=list(SEXES).index(r["sex"]["value"]), help=tip(r["sex"]))
        with st.container(key="ev_main"):
            new_main = st.text_input("Main diagnosis" + flag(main), main["name"], help=tip(main))
            synonyms = st.text_input("Also known as", ", ".join(main.get("synonyms", [])))
        st.markdown("**Other conditions** · untick to remove")
        keep = []
        for key, _, value, item in items:
            if key.startswith("cond"):
                with st.container(key=f"ev_{key}"):
                    keep.append(st.checkbox(value + flag(item), value=True, key=f"keep_{key}", help=tip(item)))
        added = st.text_area("Add conditions (one per line)", "", height=68)
        symptoms = [(key, value, item) for key, _, value, item in items if key.startswith("sym")]
        if symptoms:
            with st.container(key="symptoms_box"), st.expander(f"Symptoms ({len(symptoms)}) · not used by the trial filter"):
                for key, value, item in symptoms:
                    with st.container(key=f"ev_{key}"):
                        st.markdown(value + flag(item), help=tip(item))
        submitted = st.form_submit_button("Confirm and search", type="primary", use_container_width=True)
    if submitted:
        try:
            age_value = float(age) if age.strip() else None
        except ValueError:
            st.error("Age must be a number.")
            st.stop()
        import copy

        v = copy.deepcopy(r)
        v["age"]["value"] = age_value
        v["sex"]["value"] = {name: code for code, name in SEXES.items()}[sex]
        vmain = next(c for c in v["conditions"] if c["role"] == "main")
        vmain["name"] = new_main.strip() or main["name"]
        vmain["synonyms"] = [x.strip() for x in synonyms.split(",") if x.strip()]
        v["conditions"] = [vmain] + [c for c, k in zip([c for c in v["conditions"] if c["role"] != "main"], keep) if k]
        v["conditions"] += [{"name": x.strip(), "role": "other", "synonyms": [], "basis": None, "named_as": None,
                             "reasoning": "", "evidence": [], "needs_review": False, "added": True}
                            for x in added.splitlines() if x.strip()]
        ss.verified, ss.original, ss.stage = v, r, "search"
        st.rerun()

# --- Steps 3 and 4: search, match, rank ---------------------------------------------

def events_live():
    """After confirmation: the search uses the profile as the doctor confirmed it."""
    model = P.Model(BASE_URL)
    found = P.filter_trials(note, ss.verified, int(top))
    yield "filter", found
    ids = model.adapter_ids(known)
    yield "ranker", {"lora": bool(ids)}
    yield from P.check_all(model, note, found["top"], ids)


def events_replay():
    """Plays the saved search in REPLAY_SECONDS, whatever it took live; the order and
    the rhythm in which trials finished stay as recorded."""
    saved = json.loads(replay_file(known).read_text(encoding="utf-8"))
    events = saved["events"][1:]
    speed = max(1.0, (events[-1][1] if events else 0) / REPLAY_SECONDS)
    start = time.time()
    for kind, at, value in events:
        time.sleep(max(0.0, at / speed - (time.time() - start)))
        yield kind, value


if ss.get("stage") == "search":
    st.markdown(record(ss.verified, ss.original), unsafe_allow_html=True)
    if mode == "Replay" and P.filter_input(ss.verified) != P.filter_input(ss.original):
        st.caption("Replay shows the saved search. Edits change the search in Live mode.")

    if ss.results is None:
        search_box, progress = st.empty(), st.empty()
        search_box.info(f"Searching {len(P.database()):,} trials in the database...")
        results, recorded, t0, ranker, total, n = [], [], time.time(), {}, 0, 0
        checked, places, filtered = 0, {}, "words"
        for kind, value in (events_replay() if mode == "Replay" else events_live()):
            recorded.append([kind, round(time.time() - t0, 1), value])
            if kind == "filter":
                search_box.empty()
                total, n, filtered = value["total"], len(value["top"]), value.get("filter", "words")
                places = {t["NCTID"]: i for i, t in enumerate(value["top"])}
                progress.progress(0.0, text=f"Searched {total:,} trials. Checking the {n} best matches criterion by criterion...")
            elif kind == "ranker":
                ranker = value
            elif kind == "checked":
                checked += 1
                progress.progress(checked / n, text=f"Searched {total:,} trials. Checking the {n} best matches: {checked} of {n} done")
            elif kind == "trial":
                results.append(value)
                if checked:
                    progress.progress(len(results) / n, text=f"Ranking the {n} checked trials: {len(results)} of {n} done")
                else:  # replays saved before the LoRA: checked and ranked in one step
                    progress.progress(len(results) / n, text=f"Searched {total:,} trials. Checking the {n} best matches: {len(results)} of {n} done")
            elif kind == "explanation":
                next(r for r in results if r["trial"]["NCTID"] == value["trial_id"])["explanation"] = value["text"]
                progress.progress(1.0, text="Writing the explanations for the top 10...")
        progress.empty()
        # Ties keep the filter's order, as in the evaluation.
        results.sort(key=lambda x: (-x["score"], places.get(x["trial"]["NCTID"], 0)))
        ss.results, ss.ranker, ss.total, ss.n, ss.filtered = results, ranker, total, n, filtered
        if mode == "Live" and known:
            REPLAYS.mkdir(exist_ok=True)
            events = [["read", ss.read_at, ss.read], *recorded]
            replay_file(known).write_text(json.dumps({"speed": 4, "events": events}, ensure_ascii=False), encoding="utf-8")
            st.toast(f"Saved for replay: demo/replays/{known}.json")

    # --- Results ----------------------------------------------------------------------
    results, sents = ss.results, P.sentences(note)
    how = "fine-tuned LoRA" if ss.ranker.get("lora") else "TrialGPT's relevance and eligibility scores"
    st.subheader("Top 10 trials")
    st.caption(f"Searched {ss.total:,} trials, checked the {ss.n} best matches "
               f"({'embedding' if ss.filtered == 'embeddings' else 'word'} filter), ranked by {how}.")
    for i, r in enumerate(results[:10], 1):
        t = r["trial"]
        with st.expander(f"{i}. {t['brief_title']}", expanded=i <= 3):
            st.markdown(f"{badge(r['verdict'])}{truth(known, t['NCTID'])} &nbsp; "
                        f"[{t['NCTID']}](https://clinicaltrials.gov/study/{t['NCTID']})", unsafe_allow_html=True)
            if "error" in r:
                st.error(r["error"])
                continue
            if "p" in r:
                st.caption("Model's confidence: eligible {:.0%} · excluded {:.0%} · not relevant {:.0%}".format(r["p"][2], r["p"][1], r["p"][0]))
            if r.get("explanation"):
                st.info(r["explanation"])
            for inc_exc in ("inclusion", "exclusion"):
                criteria = P.matching.split_criteria(t[f"{inc_exc}_criteria"])
                answers = r["matching"][inc_exc]
                if not answers:
                    continue
                st.markdown(f"**{inc_exc.capitalize()} criteria**")
                for k, c in enumerate(criteria):
                    if str(k) not in answers:
                        continue
                    reason, ids, label = answers[str(k)]
                    st.markdown(f"{MARK.get(label, '')} {c[:300]}")
                    evidence = " ".join(f"“{sents[j]}”" for j in ids if 0 <= j < len(sents) - 1)
                    st.caption(reason + (f"  \nEvidence: {evidence}" if evidence else ""))
