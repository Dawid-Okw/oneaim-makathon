# Results: filter, second check and LoRA (13 Dec 2026)

All numbers: TREC 2021, all 75 patients, MedGemma 2 26B-A4B. Criteria are always checked with the 4-bit model on a 24 GB GPU. TREC 2022 was not used.

| Approach | NDCG@10 | Change vs best 75 (standard error) | P@10 (label 2) | Folder |
|---|---:|---:|---:|---|
| v0 baseline, all trials | 0.790 | -0.041 (0.014) | 0.724 | `benchmarks/trec_2021_medgemma-26b_v0` |
| Best 75 of the filter, fixed formula | 0.831 | | 0.748 | `trec_2021_medgemma-26b_top75` |
| + slipped answers fixed (`--chunk 10`) | 0.832 | +0.002 (0.003) | 0.751 | `top75_chunk10` |
| + learned score weights | 0.839 | +0.008 (0.004) | 0.757 | `trec_2021_medgemma-26b_lora_v1` |
| + second check of the top 20 | 0.849 | +0.019 (0.008) | 0.767 | `trec_2021_medgemma-26b_top75_recheck20` |
| **+ LoRA score, 4-bit, 24 GB GPU** | **0.869** | +0.038 (0.011) | 0.787 | `trec_2021_medgemma-26b_lora_v1_4bit` |
| **+ LoRA score, 16-bit** | **0.878** | +0.048 (0.011) | 0.796 | `trec_2021_medgemma-26b_lora_v1` |

Start with `summary.md` in the two LoRA folders. `trec_2021_medgemma-26b_top25` and `_top50` are a first test on only 10 patients: don't compare them with the table.

## Good to know

- **The filter and the LoRA are already combined.** The LoRA was trained and tested only on each patient's best 75 trials.
- **There are five LoRAs.** Each was trained on 60 patients and scored the other 15, so every score above comes from a LoRA that never saw that patient. For TREC 2021, always use the LoRA of the patient's own fold (`fold` in `pairs.json`).
- **Excluded trials (label 1) are the main remaining error.** With the 16-bit LoRA they still take 102 of the 750 top-10 places, as many as without it.
- **The filter's rules and the cutoff were chosen on these patients**, so expect a little less on new ones.
- **`top75_chunk10` reuses 3,798 answers** from the best 75 run and has new ones only for the 1,827 trials with long lists.
- `prompts/info_rules.toml` and `prompts/lists.toml` are prepared but not evaluated.

## The default filter: embeddings instead of words

Everything in the table at the top used the word filter (`--filter words`). The default is now the embedding filter. It picks 1,575 of the 5,625 trials differently (28%) and keeps 2,245 eligible trials instead of 2,192.

| TREC 2021 | Words | Embeddings | Change (standard error) |
|---|---:|---:|---:|
| NDCG@10, fixed formula | 0.831 | 0.845 | +0.014 (0.009) |
| NDCG@10, LoRA 4-bit | 0.869 | 0.868 | -0.001 (0.007) |
| P@10 (label 2), LoRA 4-bit | 0.787 | 0.797 | +0.011 |

**With the LoRA, the two filters are equally good.** We chose embeddings because they also match synonyms and other wordings, not because of a better score. The new trials were scored with the existing LoRAs, which were trained on the trials of the word filter (`modal_lora_filter.py`, folder `trec_2021_medgemma-26b_lora_v1_4bit_embeddings`). The 16-bit LoRA was not run on them. This version was picked after trying many on these same patients.

`scripts/estimate_filter.py` predicted these results without a GPU (+0.006 for the 4-bit LoRA).

## Patient profiles

`profiles_medgemma-26b.json` has the profile of every SIGIR and TREC 2021 patient (133), made by `modal_profiles.py`: sample data for the UI. The format of `profile` is described in the main README; the note itself is in `dataset/<cohort>/queries.jsonl`.

Known problems: `basis` can be `stated` although the condition was only concluded, for example vitamin D deficiency from "Vit D: 14ng/ml", and a symptom the note denies can slip through. So the doctor should approve every entry, not only those with `needs_review`.

## Put the baseline back into results/

`compare_runs.py` needs the v0 run in `results/`. From the repository root:

```bash
mkdir -p results/trec_2021_medgemma-26b_v0
cp benchmarks/trec_2021_medgemma-26b_v0/{config,rankings}.json results/trec_2021_medgemma-26b_v0/
gunzip -c benchmarks/trec_2021_medgemma-26b_v0/predictions.jsonl.gz > results/trec_2021_medgemma-26b_v0/predictions.jsonl
```

## LoRA weights

The five LoRAs are in `trec_2021_medgemma-26b_lora_v1/fold0_adapter` to `fold4_adapter`, 74 MB each. They are derived from MedGemma, so using or sharing them is subject to the Health AI Developer Foundations Terms of Use: see `LICENSE` and `NOTICE` in that folder.

To check the files, run `sha256sum fold*_adapter/*.safetensors` in the folder:

```
c2fb8c9b58b33023ea46de7f274080ccb99e3465dd19856d2520bc1b83d72302  fold0_adapter/adapter_model.safetensors
2bd935010b2cb8893ab0e7ac19e8aebdde11d3a491ec4f8101b70e21c3fc43a9  fold1_adapter/adapter_model.safetensors
0bf2d1d2f470c36c30d7d44dec827e58cb315ac87be6ff434fca1cf73e5133b8  fold2_adapter/adapter_model.safetensors
f742255a04281eb2a8dad398b6018966373cf68b2f1031f56d9dfad9141a26a8  fold3_adapter/adapter_model.safetensors
1d5e1fbbe1482d946469b1b119a027ff79ffc879cbb6b95ce470e729df547f7e  fold4_adapter/adapter_model.safetensors
```

`modal_lora.py` and `modal_lora_4bit.py` use David's Modal workspace. To run them in another one, change `WORKSPACE` in `modal_lora.py`.
