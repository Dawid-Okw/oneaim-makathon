"""TrialScout backend. From the repo folder:

    .venv/Scripts/python -m uvicorn api.main:app --app-dir webapp --port 8600
"""

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import config, dictation, runs, trials
from api.matching import Model, server_state

import pipeline as P

# The example patients of the Streamlit demo. TREC 2021 only, never TREC 2022 (the final test).
EXAMPLES = [
    ("trec-202137", "Multiple sclerosis", "20-year-old woman"),
    ("trec-202145", "Sickle cell disease", "34-year-old man"),
    ("trec-202159", "Asthma attack", "15-year-old boy"),
    ("trec-20212", "Aortic stenosis", "48-year-old man"),
    ("trec-202117", "Multiple myeloma", "64-year-old woman"),
]
SetName = Literal["germany", "research"]


@asynccontextmanager
async def lifespan(_):
    trials.warming.set()
    threading.Thread(target=trials.warm_up, daemon=True).start()
    yield


app = FastAPI(title="TrialScout", lifespan=lifespan)


class Filters(BaseModel):
    countries: list[str] = []
    cities: list[str] = []
    categories: list[str] = []
    statuses: list[str] = []
    unknown_country: bool = False


class Read(BaseModel):
    note: str = Field(min_length=1, max_length=20_000)
    set: SetName = "germany"
    saved: bool = False


class Search(Read):
    profile: dict
    filters: Filters = Filters()
    fresh: bool = False  # calculate everything again
    top: int = Field(25, ge=5, le=150)


class Count(BaseModel):
    set: SetName
    filters: Filters


def set_info(name: str) -> dict:
    s = trials.get(name)
    return {"name": s.name, "label": s.label, "total": len(s.trials), "fetched": s.fetched, "top": s.top, "facets": s.facets()}


@app.get("/api/config")
def get_config():
    while trials.warming.is_set():  # the app shows that it is loading, instead of a page that hangs
        time.sleep(0.2)
    return {
        "examples": [
            {"id": i, "title": title, "who": who, "note": P.examples()[i],
             "saved": [s for s in ("germany", "research") if runs.saved_file(s, i)]}
            for i, title, who in EXAMPLES
        ],
        "sets": [set_info("germany"), set_info("research")],
        "dictation": dictation.available(),
    }


@app.get("/api/server")
def get_server():
    return {"state": server_state()}


@app.post("/api/read")
def read(r: Read):
    sentences = P.sentences(r.note)
    if r.saved:
        try:
            saved = runs.load_saved(r.set, r.note)
        except LookupError as e:
            raise HTTPException(404, str(e))
        time.sleep(1.2)  # a saved run still shows the reading step
        return {"profile": runs.profile_of(saved), "sentences": sentences, "recorded": saved["recorded"]}
    model = Model(r.note)
    if known := model.known_profile(r.note):
        return {"profile": known, "sentences": sentences, "recorded": None}
    state = server_state()
    if state != "ready":  # 503: the app wakes the server and asks again
        raise HTTPException(503, runs.SERVER_PROBLEM[state])
    try:
        return {"profile": model.read(r.note), "sentences": sentences, "recorded": None}
    except openai.APIError as e:
        raise HTTPException(502, f"The model server did not answer ({type(e).__name__}).")


@app.post("/api/count")
def count(r: Count):
    return {"count": trials.get(r.set).count(r.filters.model_dump())}


@app.post("/api/runs")
def start(r: Search):
    if not r.saved and not any(c.get("name") for c in r.profile.get("conditions", [])):
        raise HTTPException(422, "Please enter a main diagnosis first.")
    return {"id": runs.start(r.model_dump()).id}


@app.get("/api/runs/{run_id}/events")
async def events(run_id: str, request: Request, after: int = 0):
    run = runs.get(run_id)
    if not run:
        raise HTTPException(404, "This search is no longer available.")
    last = request.headers.get("last-event-id", "")  # sent by the browser when it reconnects
    position = int(last) + 1 if last.isdigit() else after

    async def stream():
        n = position
        while True:
            over = run.over  # read before the events, so that the last one is never missed
            for event in run.events[n:]:
                yield f"id: {n}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                n += 1
            if over:
                return
            await asyncio.sleep(0.1)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.delete("/api/runs/{run_id}", status_code=204)
def stop(run_id: str):
    if run := runs.get(run_id):
        run.stop()


@app.post("/api/refresh")
def refresh():
    try:
        trials.refresh_germany()
    except Exception as e:
        print(f"Refresh failed: {type(e).__name__}: {e}", flush=True)
        raise HTTPException(502, "ClinicalTrials.gov could not be loaded. The saved trials stay in use.")
    return set_info("germany")


@app.post("/api/dictation")
def dictation_start():
    if not dictation.available():
        raise HTTPException(501, "Dictation needs a Mac with mlx-whisper.")
    return {"id": dictation.start()}


@app.post("/api/dictation/{key}/audio")
async def dictation_audio(key: str, request: Request):
    audio = await request.body()
    try:
        return {"text": await asyncio.to_thread(dictation.add, key, audio)}
    except KeyError:
        raise HTTPException(404, "This recording has ended.")


@app.post("/api/dictation/{key}/stop")
def dictation_stop(key: str):
    try:
        return {"text": dictation.stop(key)}
    except KeyError:
        raise HTTPException(404, "This recording has ended.")


if config.FRONTEND.exists():  # last: everything that is not /api is the built app
    app.mount("/", StaticFiles(directory=config.FRONTEND, html=True))
