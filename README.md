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

```bash
git clone https://github.com/ncbi-nlp/TrialGPT.git
```

For each cohort, `dataset/<cohort>/` contains:

| File | What it holds |
|---|---|
| `queries.jsonl` | The patient summaries |
| `retrieved_trials.json` | Each patient's candidate trials, with their criteria |
| `qrels/test.tsv` | The labels, one row per patient–trial pair |

In `retrieved_trials.json`, candidate trials are grouped under their label (`"0"`, `"1"`, `"2"`); merge and shuffle them before giving them to your system.

The repository also contains the authors' full pipeline, written for GPT-4, which you can adapt as a starting point.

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
