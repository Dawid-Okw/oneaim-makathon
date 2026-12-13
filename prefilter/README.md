# Prefilter experiment

Can embeddings remove irrelevant trials (label 0) before the LLM checks the criteria?

**Result: not yet.** The target was to drop at least 30% of trials while keeping 95% of the eligible ones. No method gets there, so `embed.py` and `evaluate.py` are not connected to the main pipeline.

`embed_short.py` is: it makes the vectors for the default filter (see the main README). It embeds only short texts (conditions, titles, target diseases), which works better than the whole note and trial used below.

## Run

This folder has its own environment, so the main one stays free of PyTorch. In Git Bash, from the repository root:

```bash
py -3.12 -m venv prefilter/.venv
prefilter/.venv/Scripts/python -m pip install -r prefilter/requirements.txt
prefilter/.venv/Scripts/python prefilter/embed.py      # about 45 min on a GTX 1650
prefilter/.venv/Scripts/python prefilter/evaluate.py   # about 1 min
```

## Method

- `embed.py` encodes patients and trials with MedCPT (frozen, not fine-tuned) and saves the vectors in `prefilter/cache/`.
- `evaluate.py` scores each pair by cosine similarity or a small trained classifier. It uses 5-fold cross-validation over patients in `sigir` and `trec_2021`. `trec_2022` is not used.

## Results

AUC: 0.5 is chance, 1.0 is perfect. "Eligible kept" is the share of label-2 trials left after dropping each patient's lowest-scoring 30%; the target is 95%.

| Method | AUC 0 vs 1+2, SIGIR | AUC, TREC 2021 | Eligible kept, SIGIR | Eligible kept, TREC 2021 |
|---|---:|---:|---:|---:|
| Random | 0.47 | 0.50 | 69% | 72% |
| Cosine, whole note | 0.53 | 0.62 | 77% | 76% |
| Pair vector + logistic | 0.60 | 0.65 | 79% | 80% |
| Pair vector + MLP | 0.59 | 0.66 | 81% | 80% |
| Control: trial only, no patient | 0.56 | 0.58 | 78% | 77% |

- **The vectors work, the candidates are hard.** Cosine separates a patient's own candidates from other patients' trials well (AUC 0.85 to 0.93). Within one patient's list, even the label-0 trials are close to the patient's topic.
- **Part of the signal is not matching.** The control never sees the patient and still beats chance, so some of the classifiers' gain may come from the trial alone.
- **Eligible vs excluded is close to chance** (AUC 0.48 to 0.55).
