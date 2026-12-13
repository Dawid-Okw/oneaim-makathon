---
base_model: google/medgemma-2-26B-A4B-it
library_name: peft
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
tags:
- lora
---

# LoRA for patient-to-trial matching, fold 2 of 0 to 4

**Modified from MedGemma** (`google/medgemma-2-26B-A4B-it`). Use is subject to the Health AI Developer Foundations Terms of Use, including the use restrictions in Section 3.2: see `LICENSE` and `NOTICE` in the folder above.

- **Task:** reads a patient note, a trial and MedGemma's answers for every criterion, and answers with one digit: 0 = irrelevant, 1 = excluded, 2 = eligible. The exact prompt is `prompts/lora_score.toml`.
- **Training:** TREC 2021, the 60 patients outside fold 2, best 75 trials of the filter for each. Rank 16, one epoch, with `modal_lora.py`.
- **Evaluation:** only use it on TREC 2021 patients of fold 2. It was trained on all the others. Results are in `results/README.md`.
- **Limits:** research prototype. Not tested on real patients and not for clinical use.
