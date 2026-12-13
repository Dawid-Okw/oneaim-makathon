# TrialScout web app

Patient note in, ranked clinical trials out, with the reason for every answer. The React app in `frontend/` talks to a small Python backend in `api/`, which uses the same pipeline, prompts and model server as the Streamlit demo in `demo/`.

Plan, decisions and open steps: [PLAN.md](PLAN.md).

## Once per computer

Run everything in Git Bash (Windows) or a terminal (Mac), from the repo folder. On a Mac, replace `.venv/Scripts/` with `.venv/bin/`. You also need [Node.js](https://nodejs.org) 22 or newer.

```bash
.venv/Scripts/python -m pip install -r requirements.txt -r webapp/requirements.txt
.venv/Scripts/python demo/embed_trials.py                  # if you have not done this for Streamlit
.venv/Scripts/python webapp/api/fetch_trials.py germany    # German trials and their vectors, about 4 minutes
(cd webapp/frontend && npm install && npm run build)
```

For dictation, on a Mac only: `.venv/bin/python -m pip install mlx-whisper soundfile`. The first dictation downloads the model (1.6 GB), so try it once before the pitch.

Put the model server into `.env`, without committing it. These two lines are used before `BASE_URL` and `VLLM_API_KEY`, so experiments can keep another server:

```
TRIALSCOUT_BASE_URL=https://piringhologram--trialgpt-llamacpp-serve.us-east.modal.run/v1
TRIALSCOUT_API_KEY=...
```

## Start

```bash
.venv/Scripts/python -m uvicorn api.main:app --app-dir webapp --port 8600
```

Open http://localhost:8600. After a start, the page shows "Loading the trials" for about a minute.

## On stage

| Mode | Needs | Notes |
|---|---|---|
| **Live** | internet, model server (not for answers that are [already calculated](#already-calculated-answers)) | Click **Connect model server** a few minutes before. The server sleeps after 5 minutes without requests |
| **Saved run** | nothing | Plays a real earlier search in 30 seconds. The header says that it is a saved run |

Saved runs exist for multiple sclerosis, sickle cell disease and asthma on the research dataset. To record the German trials (needs the model server):

```bash
.venv/Scripts/python webapp/record.py germany trec-202137 trec-202145 trec-202159
```

## Already calculated answers

Live mode does not ask the model again for what it already answered. An answer is reused only if the model would see exactly the same input: note, trial text, prompts, model and LoRA. Changing the note therefore calculates everything again. Changing the profile or the filters only calculates trials that were not checked before.

| Patient, best 75 of the research dataset | Already there |
|---|---|
| Multiple sclerosis, sickle cell disease, asthma | Everything. No model server needed, a few seconds |
| Aortic stenosis | 53 trials |
| Multiple myeloma | 24 trials |

On the German trials almost nothing is there yet. They are calculated once and then reused.

- **To show the model working on stage:** tick **Calculate everything again** next to the search button.
- **Where answers are kept:** for the example patients in `cache/answers.sqlite`, which git ignores; delete it to start over. For any other note only in memory, until the backend stops.
- **Answers from the experiments:** `data/known_scores.json.gz` holds the LoRA scores. Build it again with `python webapp/api/answers.py` after new experiments.

## Trial sets and filters

- **Recruiting in Germany:** trials on ClinicalTrials.gov that are recruiting and have a recruiting site in Germany. A saved snapshot. Update it with the button in the app or with `fetch_trials.py germany`.
- **Research dataset:** the 26,628 trials of the benchmark. Most are completed. Country, status and category come from `fetch_trials.py research`.

Filters apply before the best trials are picked, so a narrow filter still fills all places. The categories are the ones of `scripts/trial_categories.py`.

## Develop and test

```bash
.venv/Scripts/python -m pytest webapp/tests
(cd webapp/frontend && npm run dev)                  # http://localhost:5173, the backend must run too
(cd webapp/frontend && npm test)
.venv/Scripts/python webapp/tests/fake_server.py     # live mode with made-up answers, no GPU, port 8601
(cd webapp/frontend && npx playwright install chromium && node e2e/live.mjs)
(cd webapp/frontend && node e2e/known.mjs)           # reused answers, needs the real backend on port 8600
```

## Known limits

- **Accuracy:** the measured scores (TREC 2021) are for the benchmark's candidate lists. Nobody has measured the German trials or the whole-database search. Do not quote 0.868 or 0.820 for them.
- **Privacy:** the demo's model server runs on Modal, in the cloud. Use example patients only. In a hospital, the same server would run on its own 24 GB GPU.
- **Criteria text:** inclusion and exclusion criteria are separated automatically. In about 3 of 2,594 German trials this fails, because the registry text runs both together.
- **Conflicts:** the model sometimes rates a trial as likely eligible although it marked a criterion as a conflict. The app shows a warning there.
- **Few matches:** 26 recruiting German trials list multiple sclerosis, 5 sickle cell disease. The places after that go to related diseases.
- **Explanations:** the model writes them for the top 10 only. Every checked trial has the reasons for its criteria.
