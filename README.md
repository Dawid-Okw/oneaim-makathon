# Patient-to-Trial Matching with Local Models
### Challenge 2

## The challenge

Build a system that reads a patient's case summary and ranks the clinical trials the patient is most likely to qualify for—without sending the patient's data to a cloud service.

Your system should check the patient against each trial's inclusion and exclusion criteria. It must distinguish trials the patient is eligible for from trials that target the right condition but exclude the patient.

You can improve the model, the harness around it, or both. The harness is the code that decides what the model is asked, in which order, and how its answers are combined into a ranking.

## What you build

**Input:** a patient summary (one paragraph) and a list of candidate clinical trials, each with its eligibility criteria.

**Output:** every candidate trial with a score, where a higher score means the patient is more likely to be eligible.

This is a research prototype, not a system for enrolling patients without human review.

## Model and hardware rules

- Your inference system must run locally within a **24 GB memory budget**.
- We impose no parameter-count limit.
- Fine-tuning is allowed, but not required. Improving only the harness is equally valid.
- Your harness may make several model calls per trial and use local tools, such as a search index or a medical terminology lookup.
- You may use larger models or cloud APIs during development, including to generate synthetic training data.
- Your final system must work without cloud APIs or internet access.

## Dataset

We use the three patient cohorts from [TrialGPT](https://github.com/ncbi-nlp/TrialGPT): synthetic patient summaries paired with real trials from ClinicalTrials.gov. Human assessors labelled each patient–trial pair.

| Cohort | Patients | Purpose |
|---|---:|---|
| SIGIR 2016 | 58 | Testing and improving your approach |
| TREC Clinical Trials 2021 | 75 | Testing and improving your approach |
| TREC Clinical Trials 2022 | 50 | Your final score |

| Label | TREC 2021 / 2022 | SIGIR 2016 |
|---:|---|---|
| 2 | Eligible | Highly likely to refer |
| 1 | Excluded: the right condition, but an exclusion criterion applies | Would consider referring |
| 0 | Irrelevant | Would not refer |

The final-test labels are publicly available. **You must not use them for training, prompt design or model selection.** Run your finished system on the final test once and report its score in your slides.

We will review submissions for potential test-data contamination, including use of final-test patients or labels during development.

### Getting the data

The data is already in this repository, copied from [TrialGPT](https://github.com/ncbi-nlp/TrialGPT). For each cohort, `dataset/<cohort>/` contains:

| File | What it holds |
|---|---|
| `queries.jsonl` | The patient summaries |
| `retrieved_trials.json` | Each patient's candidate trials, with their criteria |
| `qrels/test.tsv` | The labels, one row per patient–trial pair |

In `retrieved_trials.json`, candidate trials are grouped under their label (`"0"`, `"1"`, `"2"`); merge and shuffle them before giving them to your system.

The TrialGPT repository also contains the authors' full pipeline, written for GPT-4.

## Running the experiments

This repository contains everything needed: the three cohorts in `dataset/`, and TrialGPT's matching and ranking steps in `trialgpt/`, adapted to run on a local model.

### Setup

You need Python 3.12 and [Ollama](https://ollama.com), and Ollama must be running. All commands are for a bash-style terminal: Terminal on macOS and Linux, **Git Bash** on Windows.

Create and activate the virtual environment. This is the only step that differs between systems:

```bash
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

# Windows (Git Bash)
py -3.12 -m venv .venv
source .venv/Scripts/activate
```

Then, on every system:

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt_tab
ollama pull qwen3.5:2b
```

Activate the environment again (the `source` line) whenever you open a new terminal.

`requirements.lock.txt` holds the exact versions we tested with. After setup, everything runs offline.

### Choosing a model

```bash
python run_experiment.py --model medgemma   # MedGemma 2 E4B
python run_experiment.py --model qwen       # qwen3.5:2b
```

`--model` takes a short name or any Ollama tag, and works with `try_one.py` too. Set the default model and the short names in `models.toml`. Download MedGemma first with `ollama pull medgemma2:e4b-q4_K_M` (6.6 GB). Each model saves to its own results folder.

### Run

```bash
# One patient, one trial: prints every step
python try_one.py

# Quick check: 2 patients, 3 trials each
python run_experiment.py --cohort sigir --patients 2 --trials 3

# One patient against all of their candidate trials
python run_experiment.py --cohort sigir --patient sigir-20141

# A full development cohort, with a model of your choice
python run_experiment.py --cohort trec_2021 --model <ollama model>

# MedGemma 2 E4B for this run only
python run_experiment.py --cohort sigir --patients 2 --trials 3 --model medgemma

# A model on another local server (vLLM, llama.cpp, LM Studio), 8 pairs at a time
python run_experiment.py --cohort trec_2021 --model <model> --base-url http://localhost:8000/v1 --workers 8
```

Each patient-trial pair takes up to three model calls: inclusion criteria, exclusion criteria, and the final scores. A full run is 3,141 pairs for `sigir` and 15,437 for `trec_2021`, so start with a subset. A 2B model without a GPU can need several minutes for one long trial. Run `ollama ps` to see whether your GPU is used.

Results are saved in `results/<cohort>_<model>/`:

| File | What it holds |
|---|---|
| `predictions.jsonl` | Every model answer: reasoning, evidence sentences and label per criterion, plus the final scores |
| `rankings.json` | The ranked trials with their scores |
| `metrics.json` | NDCG@10 and P@10, on average and per patient |

You can stop a run at any time and continue it with the same command. The script stops you if a folder already holds answers from a different model or prompt, so they don't mix.

### Trying new prompts

Prompts live in `prompts/`, one file per version. `trialgpt.toml` holds the original prompts and is our baseline. To try a new version:

```bash
cp prompts/trialgpt.toml prompts/short.toml       # 1. copy, then edit the copy
python try_one.py --prompt short --show-prompts   # 2. check it on one trial

# 3. run both versions on the same patients
python run_experiment.py --cohort trec_2021 --patients 10 --trials 20
python run_experiment.py --cohort trec_2021 --patients 10 --trials 20 --prompt short

# 4. compare, baseline first
python compare_runs.py trec_2021_qwen3.5-2b trec_2021_qwen3.5-2b_short
```

Each version saves to its own results folder. Don't edit a version that already has results: make a new file, so that every result can be traced back to its prompt. `compare_runs.py` uses only the patients and trials that all runs share, and can also compare models.

### Prefilter: check fewer trials

```bash
python run_experiment.py --cohort trec_2021 --patients 10 --prefilter 50
```

`--prefilter N` runs the full check only on each patient's N most promising trials. The others are ranked below them, so every trial keeps a place. It works in three steps:

1. The model lists the patient's conditions, with one short call per patient. They are saved in `conditions.json`. `--max-conditions N` sets how many other conditions it may list besides the main one and its synonyms (default: 20). A run that already has its conditions keeps them.
2. Trials for another age group or sex go to the end, using text patterns.
3. The rest is sorted by meaning: each condition of the patient is compared with the trial's title and each target disease, using MedCPT vectors. So "heart attack" also finds "myocardial infarction".

**Make the vectors first.** This is needed once per cohort, in the [prefilter environment](prefilter/README.md), and takes about 1.5 minutes on a GTX 1650:

```bash
prefilter/.venv/Scripts/python prefilter/embed_short.py --cohort trec_2021 --conditions results/trec_2021_medgemma-26b_conditions.json
```

`--conditions` is the `conditions.json` of a run. If a condition has no vector yet, the run stops and prints the command to add it, which takes seconds.

Runs save to their own folder, ending in `_topN_embeddings`.

**Alternative: `--filter words`.** It counts important words that the conditions and the note share with the trial's title, target diseases and criteria, and needs no vectors. It was the default until 13 December 2026: its runs end in `_topN`, and continuing one needs `--filter words`. [results/README.md](results/README.md) compares the two.

### Patient profile: let a doctor check it before filtering

```bash
python extract_profile.py --cohort trec_2021 --patient trec-202162 --model medgemma
python extract_profile.py --note note.txt --model medgemma
```

Prints what the UI shows, as JSON. `--max-conditions N` works here too. It takes two model calls per patient. The first is the filter's own call, unchanged, and decides the conditions. The second only explains them and adds age, sex, symptoms and family history, so its prompt can be changed without changing the conditions the filter uses. It also fills in age or sex where the text patterns find none (the sex of 2 of the 133 development patients):

| Field | What it holds |
|---|---|
| `note` | The note. All positions refer to it |
| `age`, `sex` | `value` (age in years, so 0.5 is 6 months; sex is `"F"`, `"M"` or `null`), `evidence`, `needs_review` |
| `conditions` | `name`, `role` (`main` or `other`), `synonyms` (main condition only), `basis` (`stated`, `inferred`, `unsupported` or `null`), `named_as` (the words that name it in the note, such as `HTN`, or `null`), `reasoning`, `evidence`, `needs_review` |
| `symptoms` | `name`, `evidence`, `needs_review`. Only for display: the filter does not use them |
| `family_history` | `name`, `relative` (such as `mother`), `evidence`, `needs_review`. Only for display as well |
| `error` | `null`, or why something is missing. If the first call fails twice, `conditions` is empty and the doctor can fill it in. If the second call fails, the conditions are there without explanations |

`evidence` is a list of `{"text", "start", "end"}`, where `note[start:end]` is the text to highlight (JavaScript: `[...note].slice(start, end).join("")`). Quotes that are not in the note are removed. `needs_review` marks what the doctor should look at first: conditions the note does not name, symptoms without evidence, or an age or sex the text patterns and the model disagree on.

After the doctor's changes, filter with the profile:

```python
from trialgpt.patient_profile import create_profile, filter_input

profile = create_profile(llm, note)  # edit and approve in the UI
trials = sorter.order(patient, **filter_input(profile))
```

- If the doctor replaces the main condition, its `synonyms` must be replaced or emptied too, because the filter searches for them.
- The default filter (`EmbeddingPrefilter`) needs a vector for every condition, so a new or edited one has to be embedded first. The word filter (`Prefilter`) needs nothing.
- Changes only affect the filter. The detailed check still reads the original note.

### Second check: look at the top trials again

```bash
python recheck_run.py trec_2021_medgemma-26b_v0 --top 20 --model medgemma-26b --base-url http://localhost:8000/v1 --workers 8
```

Takes a finished run and sends each patient's top 20 trials to the model once more. This call reads the whole trial, looks for reasons against it and gives a finer score, which puts those 20 in a new order. The answers of the first run are reused unchanged. Results go to `results/<run>_recheck20/`.

### Long criteria lists: `--chunk`

With many criteria in one call, the model sometimes skips a line, and every answer after it belongs to the wrong criterion. For trials with a list of more than 10 criteria, `--chunk 10` answers at most 10 criteria per call and forces every answer to start with the first words of its criterion. `python scripts/slipped_answers.py <run> <run>` estimates how often answers slip.

### Run on Modal with the computer closed

```bash
python modal_experiment.py start --name trec_2021_medgemma-26b_top75_chunk10 --prefilter 75 --chunk 10
python modal_experiment.py status --name trec_2021_medgemma-26b_top75_chunk10
python modal_experiment.py fetch --name trec_2021_medgemma-26b_top75_chunk10
```

Everything runs on Modal, in the workspace that is active on your computer (`modal profile list`). Each GPU shuts down when its share is done, and after `--max-hours` (default 5) at the latest. At most 4 GPUs run at once: further runs wait in a queue. `--reuse <run> --only long-lists` runs only the trials with long lists and copies the other answers from a finished run (`--only list-intros`: only trials with a line that introduces a list). `stop` ends a run early. The same `start` command continues it with the missing pairs.

### Results so far, and the LoRA

[results/README.md](results/README.md) compares everything we tried on TREC 2021: filter, second check, learned weights and LoRA. The LoRA gives the final score of a trial and is our best result (NDCG@10 0.869 in 4-bit, baseline 0.790). `modal_lora.py` trains and tests it, `modal_lora_4bit.py` tests it on the 4-bit model on a 24 GB GPU.

### Where to change what

| File | What it does |
|---|---|
| `prompts/*.toml` | The prompts for all three model calls, one file per version |
| `trialgpt/matching.py` | Splits the criteria, defines the labels, runs the inclusion and exclusion calls |
| `trialgpt/chunked.py` | The inclusion and exclusion calls with `--chunk` |
| `trialgpt/ranker.py` | Learned score weights, and the comparison of all LoRA variants |
| `trialgpt/aggregation.py` | Runs the call for the relevance and eligibility scores |
| `trialgpt/prefilter.py` | Decides which trials get the full check with `--prefilter` |
| `trialgpt/recheck.py` | Prompt and answer format of the second check (`recheck_run.py`) |
| `trialgpt/scoring.py` | Combines everything into one score. Calls no model: edit it and run the same command again to re-score saved answers |
| `trialgpt/evaluation.py` | NDCG@10 and P@10 |
| `trialgpt/data.py` | Loads the cohorts; merges and shuffles the candidate trials |
| `trialgpt/llm.py` | Calls the model |
| `models.toml` | Default model, and short names for models |

Run the tests with `python -m unittest discover tests`.

### Final test

`trec_2022` only runs with `--final-test`, so nobody uses it by accident. Run it once, with your finished system:

```bash
python run_experiment.py --cohort trec_2022 --model <model> --final-test
```

### Scoring choices

- **NDCG@10** uses the labels 0, 1 and 2 as gains. The ideal ranking is the best order of the trials that were ranked.
- **P@10** is reported twice, because "relevant" can be read two ways: label 2 only, or label 1 and 2.
- Scores from a subset (`--patients`, `--trials`) are not comparable with a full run: ranking a few trials is easier than ranking hundreds.

### Differences from the original TrialGPT

The prompts and the scoring formula are unchanged. We changed the following:

- It calls a local model instead of Azure OpenAI, and the server forces the answer into the right JSON format.
- TrialGPT's parser skips a criterion written on the same line as the "inclusion criteria:" header. We keep it.
- Relevance and eligibility scores outside the range the prompt asks for are cut to that range.
- The retrieval step is left out, because the candidate trials are given.

TrialGPT is by [Jin et al. (2024)](https://www.nature.com/articles/s41467-024-53081-z) and is in the public domain (see `trialgpt/LICENSE`). The LoRA weights are derived from MedGemma and fall under Google's Health AI Developer Foundations Terms of Use (see `results/trec_2021_medgemma-26b_lora_v1/LICENSE`). The cohorts come from [SIGIR 2016](https://data.csiro.au/collection/csiro:17152), [TREC 2021](https://www.trec-cds.org/2021.html) and [TREC 2022](https://www.trec-cds.org/2022.html).

## Evaluation

Your ranking is compared with the human labels. Pairs without a label are left out.

| Metric | What it measures |
|---|---|
| NDCG@10 | Your main score: are the eligible trials at the top of your 10 highest-ranked trials? |
| P@10 | How many relevant trials are in your top 10 |

Both are computed per patient and averaged, on a 0–1 scale.

For context, the TrialGPT paper reached an NDCG@10 of 0.73 with GPT-4, against 0.48 for the best earlier method ([Jin et al., Nature Communications 2024](https://www.nature.com/articles/s41467-024-53081-z)) ("not directly comparable: the paper ranked its own top 500 retrieved trials per patient, not these candidate lists").

## Getting started

1. Get the data as described in [Getting the data](#getting-the-data).
2. Run a local model that checks one patient against one trial's criteria.
3. Combine the criterion-level answers into one score per trial and rank the trials.
4. Score your ranking on a development cohort.
5. Review eligible trials you ranked low and excluded trials you ranked high, then improve your system.

Possible directions include clearer label definitions, checking one criterion at a time, structured output, a medical synonym lookup, better score combination, a different local model and LoRA fine-tuning.

## Suggested team roles

For a team of two students with a medical background and two students with a non-medical background:

- **Medical background:** clarify how eligibility criteria should be read, review matching errors and decide what the model should do when the summary lacks information.
- **Non-medical background:** run the local model, build the harness and the scoring, and explore fine-tuning.

You can adapt these roles to your team's strengths.

## What you submit

- Your slides as a PDF, for a 6-minute presentation followed by 2 minutes of questions. If you have a demo, tell us in your submission.
- A link to your GitHub repository.
- Your AI agent sessions as a `sessions.zip` file, created with `python collect_sessions.py`. Remove any secrets, such as API keys, from the transcripts before you submit.
