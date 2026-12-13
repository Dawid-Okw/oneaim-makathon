# Demo: from doctor's note to ranked trials

```bash
uv pip install --python .venv/bin/python streamlit streamlit-webrtc mlx-whisper soundfile
set -a && . ./.env && set +a      # VLLM_API_KEY for the model server
cd demo && ../.venv/bin/streamlit run app.py
```

Open http://localhost:8501 in Chrome or Safari (VS Code's browser has no microphone).

1. **Note:** type it, pick one of 5 example patients (TREC 2021, never TREC 2022), or dictate it. Dictation is transcribed live with Whisper (MLX), on the Mac itself; the model (1.6 GB) is downloaded on first use.
2. **Read note:** Dawid's patient profile (`trialgpt/patient_profile.py`, two calls). The verification view shows the note with the quoted evidence next to an edit form; hover a field to see its passages. Edits go to the trial filter through `filter_input()`.
3. **Confirm and search:** the word filter over all 26,628 trials of the three cohorts, then the detailed check (inclusion and exclusion calls) of the best 75, ranked. The top 10 show each criterion with the reasoning and the evidence, and for example patients the ground truth.

**Live** calls the model server (`BASE_URL`, default the A10 llama.cpp app on Modal). **Replay** plays a saved live run from `replays/` in 30 seconds, without a server: the backup for the stage. A live run of an example patient saves its replay.

Known limits:
- Ranking uses TrialGPT's R/E call until the server has the LoRA adapters (`adapter.gguf`); the code for the LoRA score is there (`pipeline.py`, `Model.lora_score`) but untested.
- The demo uses the word filter, not the embedding filter (that needs vectors for all trials and a live encoder). Both score the same with the LoRA on TREC 2021.
- The whole-database search is not evaluated like the predefined lists: about a third of its top 75 are trials without a label for that patient. Do not quote 0.869 for it.
- After a `git pull` that changes `trialgpt/`, restart Streamlit: it only reloads files in `demo/`.
