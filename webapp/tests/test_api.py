import json
import time

import pipeline as P
import pytest
from api import answers, main, matching, runs, trials
from fastapi.testclient import TestClient
from stand_in import StandIn

MS = "trec-202137"
NOTE = "A 20 year old woman has multiple sclerosis."


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)  # without "with": no warm-up


def profile(*names, age=20.0, sex="F"):
    p = P.from_old_read({"conditions": list(names)})
    p["age"]["value"], p["sex"]["value"] = age, sex
    return p


def events(client, run_id, after=0):
    text = client.get(f"/api/runs/{run_id}/events?after={after}").text
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_config(client):
    c = client.get("/api/config").json()
    assert [s["name"] for s in c["sets"]] == ["germany", "research"]
    assert c["sets"][1]["total"] == 26628 and c["sets"][0]["total"] > 2000
    assert all(e["id"].startswith("trec-2021") for e in c["examples"])
    assert "research" in c["examples"][0]["saved"]


def test_filters():
    s = trials.get("research")
    assert s.count({}) == 26628
    germany = s.count({"countries": ["Germany"]})
    assert 1000 < germany < 2000
    both = s.count({"countries": ["Germany", "France"]})
    assert germany < both <= germany + s.count({"countries": ["France"]})  # any of these
    assert s.count({"countries": ["Germany"], "statuses": ["RECRUITING"]}) < 100  # both must match
    assert s.count({"countries": ["Germany"], "unknown_country": True}) == germany + s.facets()["no_country"]


def test_same_order_as_streamlit():
    note = P.examples()[MS]
    read = runs.profile_of(runs.load_saved("research", note))
    ours = trials.get("research").find(note, read, {}, P.TOP)["top"]
    theirs = P.filter_trials(note, read)["top"]
    assert [t["NCTID"] for t in ours] == [t["NCTID"] for t in theirs]


def test_filter_before_the_cut_and_age():
    s = trials.get("germany")
    found = s.find(NOTE, profile("multiple sclerosis"), {"cities": ["Berlin"]}, 25)
    assert len(found["top"]) == 25
    assert all("Berlin" in s.meta[t["NCTID"]]["cities"] for t in found["top"])
    assert "sclerosis" in json.dumps(found["top"][0]).lower()
    child = s.find("A 5 year old girl.", profile("asthma", age=5.0), {}, 50)["top"]
    assert child and all((trials.years(s.meta[t["NCTID"]]["min_age"]) or 0) <= 5 for t in child)


def test_registry_age_replaces_the_text():
    trial = {"NCTID": "N", "brief_title": "Heart valve", "diseases_list": [], "inclusion_criteria": "Aged 1 to 2 years"}
    wrong = lambda age, **m: trials.TrialSet("x", "x", [trial], {"N": m}, "", 1).wrong_group("", trial, age, "M")
    assert wrong(48)  # no limits in the registry: the text decides
    assert not wrong(48, min_age="18 Years", max_age=None, sex="ALL")
    assert wrong(17, min_age="18 Years") and wrong(48, min_age="18 Years", sex="FEMALE")
    assert not wrong(65.9, max_age="65 Years") and wrong(66, max_age="65 Years")
    assert wrong(0.5, max_age="1 Month")


def test_saved_run(client, monkeypatch):
    monkeypatch.setattr(runs, "REPLAY_SECONDS", 0.01)
    note = P.examples()[MS]
    read = client.post("/api/read", json={"note": note, "set": "research", "saved": True}).json()
    assert read["recorded"] and read["profile"]["conditions"][0]["evidence"]
    body = {"note": note, "set": "research", "saved": True, "profile": read["profile"]}
    run_id = client.post("/api/runs", json=body).json()["id"]
    got = events(client, run_id)
    kinds = [e["kind"] for e in got]
    assert kinds[0] == "filter" and kinds[-1] == "done" and kinds.count("trial") == 75 and kinds.count("explanation") == 10
    assert got[-1]["value"]["seconds"] > 60  # the real search, not the playback
    results = [e["value"] for e in got if e["kind"] == "trial"]
    assert all(r["meta"]["status"] for r in results) and any(r["label"] == "eligible" for r in results)
    assert any(c["reason"] for c in results[0]["criteria"]["inclusion"])
    assert events(client, run_id, after=len(got) - 1) == got[-1:]  # a lost connection goes on


def test_no_saved_run(client):
    r = client.post("/api/read", json={"note": "Some other note.", "set": "research", "saved": True})
    assert r.status_code == 404 and "no saved run" in r.json()["detail"]


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """The live path with a stand-in for the server, and an empty store on disk."""
    monkeypatch.setattr(runs, "Model", StandIn)
    monkeypatch.setattr(main, "Model", StandIn)
    monkeypatch.setattr(runs, "server_state", lambda: "ready")
    monkeypatch.setattr(main, "server_state", lambda: "ready")
    monkeypatch.setattr(answers, "DISK", tmp_path / "answers.sqlite")
    answers._memory.clear()
    StandIn.calls = 0


def search(client, note, conditions=("multiple sclerosis",), **options):
    body = {"note": note, "set": "germany", "profile": profile(*conditions), "top": 12} | options
    got = events(client, client.post("/api/runs", json=body).json()["id"])
    return [e["value"] for e in got if e["kind"] == "trial"], got


def test_live_run(client, stand_in):
    results, got = search(client, NOTE)
    assert got[-1]["kind"] == "done" and len(results) == 12 and not any(r["error"] for r in results)
    assert all(c["label"] for r in results for part in r["criteria"].values() for c in part)
    assert sum(e["kind"] == "explanation" for e in got) == 10
    assert results[0]["meta"]["sites"] and results[0]["label"] is None


def test_nothing_is_calculated_twice(client, stand_in):
    first, got = search(client, NOTE)
    assert got[-1]["value"]["reused"] == 0 and StandIn.calls > 12
    StandIn.calls = 0
    again, got = search(client, NOTE)
    assert StandIn.calls == 0 and got[-1]["value"]["reused"] == 12
    by_id = lambda rs: {r["id"]: (r["p"], r["criteria"]) for r in rs}
    assert by_id(again) == by_id(first)
    # Another profile and filter: trials that were checked before stay known.
    more, got = search(client, NOTE, conditions=("multiple sclerosis", "fatigue"), filters={"cities": ["Berlin"]}, top=20)
    shared = {r["id"] for r in more} & {r["id"] for r in first}
    assert shared and got[-1]["value"]["reused"] == len(shared)
    StandIn.calls = 0
    _, got = search(client, NOTE + " She smokes.")  # another note: everything is new
    assert got[-1]["value"]["reused"] == 0 and StandIn.calls > 12
    StandIn.calls = 0
    _, got = search(client, NOTE, fresh=True)
    assert got[-1]["value"]["reused"] == 0 and StandIn.calls > 12
    assert not answers.DISK.exists()  # a doctor's note never reaches the disk


def test_example_patients_need_no_server(client, stand_in, monkeypatch):
    monkeypatch.setattr(runs, "server_state", lambda: pytest.fail("the server was contacted"))
    monkeypatch.setattr(main, "server_state", lambda: pytest.fail("the server was contacted"))
    for pid in (MS, "trec-202145", "trec-202159"):
        note = P.examples()[pid]
        read = client.post("/api/read", json={"note": note, "set": "research"}).json()["profile"]
        body = {"note": note, "set": "research", "profile": read, "top": 75}
        got = events(client, client.post("/api/runs", json=body).json()["id"])
        assert got[-1]["kind"] == "done" and got[-1]["value"]["reused"] == 75, got[-1]
        assert StandIn.calls == 0
        # The same scores and texts as in the recorded run
        recorded = {v["trial"]["NCTID"]: v for k, _, v in runs.load_saved("research", note)["events"] if k == "trial"}
        assert all(e["value"]["p"] == recorded[e["value"]["id"]]["p"] for e in got if e["kind"] == "trial")
        assert sum(e["kind"] == "explanation" for e in got) == 10


def test_experiments_fill_the_rest(client, stand_in):
    """No recorded run for this patient: the answers come from benchmarks/."""
    note = P.examples()["trec-20212"]
    read = client.post("/api/read", json={"note": note, "set": "research"}).json()["profile"]
    assert StandIn.calls == 0 and read["conditions"][0]["evidence"]
    body = {"note": note, "set": "research", "profile": read, "top": 75}
    got = events(client, client.post("/api/runs", json=body).json()["id"])
    assert 40 < got[-1]["value"]["reused"] < 75
    assert answers.DISK.exists()  # a public example: kept for the next start
    answers._memory.clear()
    got = events(client, client.post("/api/runs", json=body).json()["id"])
    assert got[-1]["value"]["reused"] == 75


def test_server_problem_is_explained(client, stand_in, monkeypatch):
    monkeypatch.setattr(runs, "server_state", lambda: "unauthorized")
    _, got = search(client, NOTE)
    assert got[-1] == {"kind": "failed", "value": "The model server rejected the access key."}
    monkeypatch.setattr(main, "server_state", lambda: "starting")
    assert client.post("/api/read", json={"note": NOTE}).status_code == 503


def test_long_lists_are_split(stand_in):
    count = lambda t: len(P.matching.split_criteria(t["exclusion_criteria"]))
    long = max(trials.get("germany").trials, key=count)
    model = StandIn(NOTE)
    assert count(long) > 60
    assert len(matching.match(model.llm, model.prompts, "0. Note.", long)["exclusion"]) == count(long)


def test_stop(client, stand_in):
    body = {"note": NOTE, "set": "germany", "profile": profile("multiple sclerosis"), "top": 150}
    run_id = client.post("/api/runs", json=body).json()["id"]
    while not runs.get(run_id).events:
        time.sleep(0.02)
    client.delete(f"/api/runs/{run_id}")
    assert events(client, run_id)[-1] == {"kind": "failed", "value": "Search stopped."}


def test_cities_are_recruiting():
    for t in trials.get("germany").trials:
        open_ = {s["city"] for s in t["meta"]["sites"] if s["status"] == "RECRUITING"}
        assert t["meta"]["cities"] and set(t["meta"]["cities"]) <= open_


def test_dictation_is_off_without_mlx(client):
    if not client.get("/api/config").json()["dictation"]:
        assert client.post("/api/dictation").status_code == 501
