# Handover: v0 baseline on Modal (12 Dec 2026)

What is done, how to use it without rerunning anything, and what to do next.

## Results

MedGemma 2 26B-A4B (4-bit), TrialGPT's prompts and scoring unchanged (= v0), on
TREC 2021. Saved in [benchmarks/trec_2021_medgemma-26b_v0/](benchmarks/trec_2021_medgemma-26b_v0/).

| TREC 2021 | NDCG@10 | P@10 (label 2) | P@10 (label 1 or 2) |
|---|---|---|---|
| Random order, all 75 patients (reference) | 0.441 | 0.292 | 0.584 |
| **v0, all 75 patients** | **0.790** | **0.724** | **0.835** |
| Random order, dev set (reference) | 0.450 | 0.318 | 0.585 |
| **v0, dev set (20 patients)** | **0.820** | **0.790** | **0.860** |

Full run: 15,437 pairs in 3 h 17 min on up to 10 A10Gs. 6 pairs failed (trials
too long for 8,192 tokens per request, see Known problems) and are ranked last.

- **Dev set** = `--patients 20` (seed 0): the same 20 patients every time. Use it to
  compare versions. One of its 4,341 pairs failed (a trial with 94 criteria) and is
  ranked last. The full run is the number for the slides.
- **Random order already reaches 0.45**: about 60% of each TREC 2021 candidate list
  is relevant. Always show it next to our numbers.
- **Don't compare with GPT-4's 0.73 as if it were the same task.** The paper ranked
  500 retrieved trials per patient, not these lists. Same pipeline, harder task.

## Where v0 goes wrong

From `python scripts/error_breakdown.py trec_2021_medgemma-26b_v0 --cohort trec_2021`
(the 69 patients without a failed pair):

| Ranking by | NDCG@10 |
|---|---|
| total score (v0) | 0.793 |
| model's R/E scores only | 0.803 |
| counting score only | 0.727 |
| R (relevance) only | 0.767 |

1. **The score combination is too simple.** R separates relevant from irrelevant
   trials well (AUC 0.91), but E rates *irrelevant* trials as more eligible than
   *excluded* ones (AUC 0.31, upside down). Adding them 1:1 mixes two questions.
   → v3: learn the weights. Free: it re-scores the saved answers.
2. **False penalties on eligible trials.** 27% of eligible trials (label 2) get an
   inclusion criterion "not included" and 13% an exclusion "excluded". Each costs
   −1. → label rules from the med students, criteria categories.
3. **Missed exclusions.** Only 45% of excluded trials (label 1) get any exclusion
   marked "excluded". → better exclusion rules, or a second check on the top 10 (v4).
4. **"Not enough information" is noise.** 25–31% of inclusion criteria, equally for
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

- **Resume a run**: restore it as above, then run the same command with the same
  `--name`. Only missing or failed pairs are sent. (The v0 run is finished; its 6
  failed pairs need the chunking fix, so rerunning v0 as is won't help.)
- **Only one person deploys** (`modal deploy ...`): a deploy replaces the server for
  everyone. Weights are cached in Modal volumes, so a new GPU loads them in 1–3 min.
- Servers shut down after 5 idle minutes and cost nothing while idle.
- Keep the Mac awake during a run (`caffeinate -i python run_experiment.py ...`):
  the harness runs locally and pauses when the laptop sleeps.

## Reproducing everything from scratch

### Environment

```bash
uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m nltk.downloader punkt_tab
.venv/bin/python -m unittest discover tests
```

Versions used today: Python 3.12.15, openai 3.68.0, modal 1.7.0, vLLM 0.35.0
(pinned in `modal_vllm.py`), llama.cpp build b13209 (image
`ghcr.io/ggml-org/llama.cpp:server-cuda`, not pinned: it updates on every image
rebuild), MedGemma GGUF `unsloth/medgemma-2-26B-A4B-it-GGUF`, file
`UD-Q4_K_XL`, snapshot `355d36e8`.

### Modal, in a workspace that has never run this

```bash
modal setup
modal secret create trialgpt-vllm VLLM_API_KEY=$(openssl rand -hex 24)   # + HF_TOKEN=... for gated models
echo "VLLM_API_KEY=<the same key>" > .env
modal deploy modal_llamacpp.py   # prints the URL; first start downloads 17 GB (~5 min)
modal deploy modal_vllm.py       # only for Qwen or other full-precision models
```

In the shared workspace all of this exists already: only `modal setup` and `.env`.
Volumes (`trialgpt-gguf-cache`, `trialgpt-hf-cache`, `trialgpt-vllm-cache`) and the
secret belong to the workspace, so everyone in it shares the cached weights.

### Local model without Modal (slow: about 2 min per pair on an M1)

Install Ollama (ollama.com, or unpack `ollama-darwin.tgz` from its GitHub releases),
`ollama serve`, `ollama pull qwen3.5:2b`, then run without `--base-url`.

### Every run so far, in order

| Run | Command (after `set -a; . ./.env; set +a`) | Result |
|---|---|---|
| Qwen3.5-2B, local Ollama, smoke test | `run_experiment.py --cohort sigir --patients 2 --trials 3` | works; ~112 s per pair |
| Qwen3.5-2B, Modal vLLM, 1 L4 | `... --cohort sigir --patients 10 --trials 20 --model Qwen/Qwen3.5-2B --base-url <vllm url>/v1 --workers 32` | NDCG@10 0.468, **39/200 pairs failed** (loops) |
| MedGemma 26B, 4 L4 | same subset, `--model medgemma-26b --base-url <llamacpp url>/v1 --workers 32` | NDCG@10 0.557, 0 failed, ~3 s/pair |
| **MedGemma 26B, 10 A10G (v0 baseline)** | `caffeinate -i python run_experiment.py --cohort trec_2021 --model medgemma-26b --base-url <llamacpp url>/v1 --workers 128 --name trec_2021_medgemma-26b_v0` | see top of this file |

The SIGIR subset runs (10 patients × 20 trials) only compare models: subset scores
are not comparable with full runs. They ran before the prompts moved to
`prompts/trialgpt.toml` and are not saved in `benchmarks/`.

### After a run

```bash
python scripts/export_benchmark.py <run name> --cohort trec_2021    # into benchmarks/
python scripts/error_breakdown.py <run name> --cohort trec_2021
python compare_runs.py <baseline run> <new run>                    # needs both in results/
```

Commit `benchmarks/<run>/` for runs the team should keep; `results/` stays local.

## Speed and cost (measured)

- One pair = 3 calls (inclusion, exclusion, aggregation), about 940 output tokens.
  Writing the answers is about two thirds of the time.
- 10 A10Gs (the workspace runs at most 10 at once): about 1.5 pairs/s.
- Dev set (4,341 pairs): about 50 min. Full TREC 2021 (15,437): about 3 h, about $35.
- Short reasons (labels + evidence ids, no free text) and dropping the aggregation
  call in favour of a learned score would make every run about 3–4× faster.

## Known problems

- **Long trials.** 310 TREC 2021 pairs have more than 40 criteria in one call
  (up to 94). In v0, 6 of them failed: the prompt plus answer overflowed the 8,192
  tokens per request. Fix: send long criteria lists in chunks of about 20.
- **A closed laptop lid stops the run.** On 12 Dec the run paused twice (15:45 and
  16:26) because the MacBook went to sleep with the lid closed on battery; with no
  requests coming in, Modal shut the GPUs down after 5 idle minutes. `caffeinate -i`
  does not prevent lid-close sleep. Keep the lid open and the laptop plugged in.
  The run continues by itself after waking; nothing is lost.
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
