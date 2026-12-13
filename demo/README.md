# Demo: from doctor's note to ranked trials

```bash
uv pip install --python .venv/bin/python streamlit streamlit-webrtc soundfile torch transformers
uv pip install --python .venv/bin/python mlx-whisper   # Mac only, for the dictation
.venv/bin/python demo/embed_trials.py                  # once: vectors for the embedding filter
set -a && . ./.env && set +a      # BASE_URL and VLLM_API_KEY of the model server
cd demo && ../.venv/bin/streamlit run app.py
```

On Windows, run the same commands in Git Bash with `.venv/Scripts/` instead of `.venv/bin/`. The first page load takes about a minute, and the first request after a break waits until the model server has started.

The model server, with the LoRAs (`modal_llamacpp.py`):

```bash
WITH_LORA=1 COPIES=4 modal deploy modal_llamacpp.py
```

Open http://localhost:8501 in Chrome or Safari (VS Code's browser has no microphone).

1. **Note:** type it, pick one of 5 example patients (TREC 2021, never TREC 2022), or dictate it. Dictation is transcribed live with Whisper (MLX), on the Mac itself; the model (1.6 GB) is downloaded on first use.
2. **Read note:** Dawid's patient profile (`trialgpt/patient_profile.py`, two calls). The verification view shows the note with the quoted evidence next to an edit form; hover a field to see its passages. Edits go to the trial filter through `filter_input()`.
3. **Confirm and search:** the setup of the final test run, over all 26,628 trials of the three cohorts. The embedding filter picks the best 75, the model checks their inclusion and exclusion criteria, and the LoRA ranks them (JSON answer with the value first, `trialgpt/lora_score.py`). The top 10 show the LoRA's explanation, each criterion with the reasoning and the evidence, and for example patients the ground truth.

**Live** calls the model server (`BASE_URL`, default the A10 llama.cpp app on Modal). **Replay** plays a saved live run from `replays/` in 30 seconds, without a server: the backup for the stage. A live run of an example patient saves its replay. `python demo/record.py trec-202137` records one without the browser.

Known limits:
- **Which LoRA:** the final one was trained on all TREC 2021 patients. So the example patients, which are shown with their ground truth, are ranked by the fold LoRA that never saw them. Every other note uses the final one. Without LoRAs on the server, ranking uses TrialGPT's R/E call.
- Without `prefilter/cache/demo_short.npz` or torch, the demo uses the word filter. The line above the results names the filter.
- The whole-database search is not evaluated like the predefined lists: some of its top 75 are trials without a label for that patient. Do not quote 0.868 (TREC 2021) or 0.820 (TREC 2022) for it.
- After a `git pull` that changes `trialgpt/`, restart Streamlit: it only reloads files in `demo/`.
