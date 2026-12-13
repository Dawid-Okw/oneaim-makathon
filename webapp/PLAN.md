# TrialScout web app: plan and to-do list

A React app for doctors: patient note in, ranked clinical trials out, with the reasons. It stands next to the Streamlit demo in `demo/`, which stays unchanged.

## How to resume

1. Read this file. The first unticked box in [To do](#to-do) is the next step.
2. Run the check of the last ticked step. If it fails, that step is not finished.
3. Tick a box only after its check passes. Add anything the next person must know to the [Log](#log).

Rules for everyone who works on this:

- **Do not commit or push.** Dawid does that.
- **Do not change `demo/`, `trialgpt/` or `scripts/`.** The web app imports them. They contain uncommitted work.
- **Model server:** only the one in the `piringhologram` workspace. The `david-okwieka` one is busy with other jobs. Do not deploy or change either.
- **Never print or save the API key.** It is read from `.env` by the backend and never reaches the browser.
- Never use TREC 2022 patients or labels. Its trials are part of the database, its patients are the final test.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Name | TrialScout | Dawid's choice; already in the deck |
| Language | English | Like the deck and the example notes |
| Look | Light workspace, the deck's navy and blue as accents | Long texts read better on light. Colors below |
| Frontend | Vite, React, TypeScript, Tailwind 4, Motion, TanStack Query, Zustand, Radix dialogs and popovers, lucide icons | The defaults of robinwieruch.de/react-libraries |
| Backend | FastAPI in `webapp/api/`, imports `demo/pipeline.py` | Same model calls, prompts and LoRA as Streamlit, no second copy |
| Trial sets | "Recruiting in Germany" (default) and "Research dataset" (26,628 trials) | Germany is what a doctor can use. The research set is the one with measured accuracy |
| German trials | Saved snapshot, refreshed by a button or script | The stage demo must not depend on ClinicalTrials.gov |
| Filters | Applied after ordering the whole set, before the cut to the best N | Filtering after the cut leaves about 4 German trials. Without filters, results stay as in Streamlit |
| Trials to check | 25 for Germany, 75 for the research set, adjustable | Only 26 recruiting German trials list multiple sclerosis; more would be poor matches that cost time |
| Saved runs | `webapp/runs/`, plus the three in `demo/replays/` (read only) | Backup for the stage. Always labelled as saved run on screen |
| Answers already calculated | Reused when the model would see the same input (`api/answers.py`). "Calculate everything again" turns it off for one search | Dawid's idea. The model runs at temperature 0, so asking again only costs time |
| Dictation | On the Mac only, with `demo/voice.py`; hidden elsewhere | Dawid's choice. Audio stays on the computer |

### Colors (from the pitch deck)

| Use | Color |
|---|---|
| Text, dark areas | `#0E2841` |
| Main action, links | `#2F5BD0` |
| Light accent on dark | `#8FB0FF` |
| Surfaces | `#F2F5FD`, `#DCE6FB` |
| Highlight, used rarely | `#8B5CF6`, `#C9B6FF` |
| Eligible / met | `#4EA72E`, darker for text |

## Structure

```
webapp/
  PLAN.md  README.md  requirements.txt
  api/       config.py  fetch_trials.py  trials.py  matching.py  answers.py  runs.py  main.py
  data/      research_tags.json.gz  germany.json.gz  known_scores.json.gz      (in git, small)
  runs/      <set>/<patient>.json                        (saved runs, from record.py)
  brand/     logo files
  tests/
  frontend/  Vite project
```

The vectors of the German trials go to `prefilter/cache/germany_short.npz`, which git ignores.

## Interface between backend and frontend

| Call | Purpose |
|---|---|
| `GET /api/config` | example patients, trial sets with their filter values, which saved runs exist, whether dictation works |
| `GET /api/server` | state of the model server: `ready`, `starting`, `offline`, `unauthorized` |
| `POST /api/read` `{note, saved, set}` | patient profile with quotes from the note |
| `POST /api/count` `{set, filters}` | number of trials that pass the filters |
| `POST /api/runs` `{note, profile, set, filters, top, saved, fresh}` | starts a search, returns `{id}` |
| `GET /api/runs/{id}/events?after=n` | events as they happen (server-sent events), can be resumed |
| `DELETE /api/runs/{id}` | stops a search |
| `POST /api/refresh` | loads the German trials again |
| `POST /api/dictation/...` | start, audio chunk, stop |

Events: `filter`, `waiting` (the model server starts), `ranker`, `checked`, `trial`, `explanation`, `done`, `failed`.

Filters: `countries`, `cities`, `categories`, `statuses` (several values mean "any of these", the groups must all match) and `unknown_country` (also show trials without a listed country).

## To do

### 1. Data
- [x] **1.1** `fetch_trials.py research`: country, German cities, status, category and study type of all 26,628 trials. Category from `scripts/trial_categories.py`. *Check: 26,628 entries; NCT04782063 is filled from its new id NCT05104073.*
- [x] **1.2** `fetch_trials.py germany`: all recruiting trials with a recruiting site in Germany, in the form of the dataset, plus sites, contacts and sponsor. *Check: about 2,594 trials; inclusion and exclusion criteria are split; registry age and sex are included.*
- [x] **1.3** Vectors for the German titles and diseases. *Check: no text is missing.*

### 2. Backend
- [x] **2.1** `trials.py`: both sets, filters, counts, order and cut. *Check: without filters, the research set gives the same best 75 as `pipeline.filter_trials()`.*
- [x] **2.2** `matching.py`: live search with `pipeline.check_all()`, long criteria lists in parts, stop button. *Check: tests with a fake model.*
- [x] **2.3** `runs.py`: saved runs, replay in 30 seconds, resumable events. *Check: the three runs in `demo/replays/` play.*
- [x] **2.4** `main.py`: all calls above, serves the built frontend. *Check: `pytest webapp/tests`.*

### 3. Frontend
- [x] **3.1** Vite project, colors, font (bundled, works offline), logo, page frame.
- [x] **3.2** Step 1, note: example patients, text field, dictation.
- [x] **3.3** Step 2, check the profile: passages in the note linked to the fields, editing, trial set, filters, live count, warning for small sets.
- [x] **3.4** Step 3, search: progress while trials are checked, stop button.
- [x] **3.5** Step 4, results: ranked list with tags; click a trial for its explanation, each criterion with reasoning and quotes, and the trial details.
- [x] **3.6** Errors, empty states, keyboard use, reduced motion, small screens. *Check for 3.x: `npm run build` without errors.*

### 4. Test and hand over
- [x] **4.1** Whole flow in a real browser with a saved run; look at screenshots of every step.
- [ ] **4.2** Live run on the German trials. **Blocked:** needs `TRIALSCOUT_BASE_URL` and `TRIALSCOUT_API_KEY` of the piringhologram server in `.env` (the key there gets 401). Then: `python webapp/record.py germany trec-202137`, and one search in the browser. *Check: few failed trials, explanations fit the German criteria.*
- [ ] **4.3** Saved runs of the example patients on the German trials (needs 4.2).
- [x] **4.6** Reuse answers that are already calculated. *Check: `pytest webapp/tests`, and `node e2e/known.mjs` finds all 75 trials without the model server.*
- [ ] **4.5** Dictate one note on the Mac that will be used on stage.
- [x] **4.4** `webapp/README.md`: setup on Windows and Mac, start commands, known limits.

Steps 1 and 2 can be done by one agent and step 3 by another, because the interface above is fixed. Step 4 needs both.

## Known risks

- **Accuracy:** 0.869 was measured on TREC 2021 candidate lists. It does not hold for the German trials, so the app never shows it.
- **Long criteria:** the model server takes 8,192 tokens per request. About 25 of 2,594 German trials may be too long. They are checked in parts; if that still fails, the app says that the trial was not checked.
- **Privacy:** the demo's model server runs in the cloud (Modal). Only example patients may be used, and the app must not claim that this demo runs inside the hospital.

## Log

- **13 Dec 2026:** Plan written. The piringhologram server answers but rejects the key in `.env`.
- **13 Dec 2026:** Steps 1 to 3, 4.1 and 4.4 done. Live mode was only tested with a stand-in model (`tests/fake_server.py`). Dictation: the browser part is tested with a simulated microphone, Whisper itself not, because it needs a Mac.
- **13 Dec 2026:** Each kind of finding has its own highlight color. Answers are reused (4.6): the multiple sclerosis patient on the research set takes about 2 s to read and 6 s to search, without the model server. After stopping a search, finished criteria checks are kept, but the page counts a trial as "already calculated" only if its score is there too.
