# Handover: v0 baseline on Modal (12 Dec 2026)

What is done, how to use it without rerunning anything, and what to do next.

## Results so far

MedGemma 2 26B-A4B (4-bit), TrialGPT's prompts and scoring unchanged (= v0), on
TREC 2021. Saved in [benchmarks/trec_2021_medgemma-26b_v0/](benchmarks/trec_2021_medgemma-26b_v0/).

| TREC 2021 | NDCG@10 | P@10 (label 2) | P@10 (label 1 or 2) |
|---|---|---|---|
| Random order (reference) | 0.450 | 0.318 | 0.585 |
| **v0, dev set (20 patients)** | **0.820** | **0.790** | **0.860** |
| v0, all 75 patients | *see `metrics.json`* | | |

- **Dev set** = `--patients 20` (seed 0): the same 20 patients every time. Use it to
  compare versions. One of its 4,341 pairs is missing (a trial with 94 criteria,
  see below) and is ranked last.
- **Random order already reaches 0.45**: about 60% of each TREC 2021 candidate list
  is relevant. Always show it next to our numbers.
- **Don't compare with GPT-4's 0.73 as if it were the same task.** The paper ranked
  500 retrieved trials per patient, not these lists. Same pipeline, harder task.

## Where v0 goes wrong

From `python scripts/error_breakdown.py trec_2021_medgemma-26b_v0 --cohort trec_2021`
(53 complete patients):

| Ranking by | NDCG@10 |
|---|---|
| total score (v0) | 0.815 |
| model's R/E scores only | 0.827 |
| counting score only | 0.753 |
| R (relevance) only | 0.781 |

1. **The score combination is too simple.** R separates relevant from irrelevant
   trials well (AUC 0.90), but E rates *irrelevant* trials as more eligible than
   *excluded* ones (AUC 0.33, upside down). Adding them 1:1 mixes two questions.
   → v3: learn the weights. Free: it re-scores the saved answers.
2. **False penalties on eligible trials.** 27% of eligible trials (label 2) get an
   inclusion criterion "not included" and 12% an exclusion "excluded". Each costs
   −1. → label rules from the med students, criteria categories.
3. **Missed exclusions.** Only 43% of excluded trials (label 1) get any exclusion
   marked "excluded". → better exclusion rules, or a second check on the top 10 (v4).
4. **"Not enough information" is noise.** 28–32% of inclusion criteria, equally for
   labels 0, 1 and 2, so it carries no signal. → not-checkable filter.

## Using the saved run (no GPU needed)

```bash
# put the run back where the scripts expect it
mkdir -p results/trec_2021_medgemma-26b_v0
cp benchmarks/trec_2021_medgemma-26b_v0/config.json results/trec_2021_medgemma-26b_v0/
gunzip -c benchmarks/trec_2021_medgemma-26b_v0/predictions.jsonl.gz \
    > results/trec_2021_medgemma-26b_v0/predictions.jsonl

# re-score after changing trialgpt/scoring.py (no model calls)
python scripts/export_benchmark.py trec_2021_medgemma-26b_v0 --cohort trec_2021

# error breakdown
python scripts/error_breakdown.py trec_2021_medgemma-26b_v0 --cohort trec_2021
```

`predictions.jsonl.gz` holds every model answer: per criterion the reasoning,
evidence sentence ids and label, plus R and E. That is all the physics person needs
for v3 and all the med students need for the error review.

## Running the model on Modal

Two servers, both OpenAI-compatible, in the shared Modal workspace:

| File | Model | GPU |
|---|---|---|
| [modal_llamacpp.py](modal_llamacpp.py) | MedGemma 2 26B-A4B, 4-bit GGUF (`--model medgemma-26b`) | A10G 24 GB, up to 16 copies × 8 parallel |
| [modal_vllm.py](modal_vllm.py) | Qwen3.5-2B, or any full-precision model | L4 24 GB, 1 copy |

Setup, once per person:
1. `pip install -r requirements.txt`, then `modal setup` and pick the shared workspace.
2. Create `.env` (ignored by git) with `VLLM_API_KEY=...`. Ask Chris for the key
   privately: it is the same for everyone, and the servers reject requests without it.
3. `set -a; . ./.env; set +a` before running, so the harness sees the key.

```bash
python run_experiment.py --cohort trec_2021 --patients 20 --model medgemma-26b \
    --base-url https://piringhologram--trialgpt-llamacpp-serve.us-east.modal.run/v1 \
    --workers 128 --name trec_2021_medgemma-26b_<version>
```

- **Finish or resume the v0 run**: restore it as above, then run the same command
  without `--patients 20` and with `--name trec_2021_medgemma-26b_v0`. Only missing
  pairs are sent.
- **Only one person deploys** (`modal deploy ...`): a deploy replaces the server for
  everyone. Weights are cached in Modal volumes, so a new GPU loads them in 1–3 min.
- Servers shut down after 5 idle minutes and cost nothing while idle.
- Keep the Mac awake during a run (`caffeinate -i python run_experiment.py ...`):
  the harness runs locally and pauses when the laptop sleeps.

## Speed and cost (measured)

- One pair = 3 calls (inclusion, exclusion, aggregation), about 940 output tokens.
  Writing the answers is about two thirds of the time.
- 10 A10Gs (the workspace runs at most 10 at once): about 1.5 pairs/s.
- Dev set (4,341 pairs): about 50 min. Full TREC 2021 (15,437): about 3 h, about $35.
- Short reasons (labels + evidence ids, no free text) and dropping the aggregation
  call in favour of a learned score would make every run about 3–4× faster.

## Known problems

- **Long trials.** 310 TREC 2021 pairs have more than 40 criteria in one call
  (up to 94). The answer then overflows the 8,192 tokens per request and the pair
  fails. Fix: send long criteria lists in chunks of about 20.
- **16 parallel requests per GPU run out of memory** (17 GB model + KV cache). Keep 8.
- **Qwen3.5-2B loops** on about 1 in 5 pairs (repeats itself until the token cap).
  MedGemma does not. Not worth fixing: we use MedGemma.
- `models.toml`: `medgemma` = the small E4B in local Ollama, `medgemma-26b` = the
  26B on Modal. Different models: always say which one a number comes from.

## Next steps, by expected gain

1. **v3, learned score** on the saved answers: features R, E, counting score, number
   of "not included" / "excluded" / "not enough info". Train on some TREC 2021
   patients, test on others (split by patient). No GPU.
2. **Error review**: med students look at eligible trials with false penalties and
   excluded trials with no exclusion found, using `predictions.jsonl.gz`.
3. **Criteria categories** (demographics, main diagnosis, comorbidity, lifestyle,
   labs, medication, administrative) with a rule per category in the prompt:
   comorbidity not mentioned = absent; lab not mentioned = unclear; administrative =
   ignored. Age and sex checked in code (the note always starts with them).
4. **Chunk long criteria lists**, and short reasons to cut run time.

**Never run TREC 2022** until the final system is frozen (`--final-test`, once).
