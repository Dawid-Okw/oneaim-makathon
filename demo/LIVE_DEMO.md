# Live demo: commands

Run everything in Git Bash (Windows) or a terminal (Mac), from the repo folder. On a Mac, replace `.venv/Scripts/` with `.venv/bin/`. How the demo works: [README.md](README.md).

## Once per computer

First set up the repo as in the [main README](../README.md) (virtual environment and `requirements.txt`). Then:

1. Put `BASE_URL` and `VLLM_API_KEY` of the model server into `.env`. Ask Dawid for the values; never commit them.
2. Install the packages and compute the vectors for the embedding filter (this can take a while without a GPU):

```bash
.venv/Scripts/python -m pip install streamlit streamlit-webrtc soundfile torch transformers
.venv/Scripts/python demo/embed_trials.py
```

For dictation, which only works on a Mac, also install `mlx-whisper`.

## 10 minutes before the demo

**1. Load the keys** (again in every new terminal):

```bash
set -a && . ./.env && set +a
```

**2. Wake the model server.** It shuts down after 5 minutes without requests. Wait until this prints `ready`:

```bash
until curl -sfL -o /dev/null -H "Authorization: Bearer $VLLM_API_KEY" "$BASE_URL/models"; do echo "loading..."; sleep 5; done; echo ready
```

**3. Check the LoRAs.** This must list `fold0_adapter` to `fold4_adapter` and `final_adapter`:

```bash
curl -sL -H "Authorization: Bearer $VLLM_API_KEY" "${BASE_URL%/v1}/lora-adapters" | grep -oE '[a-z0-9]+_adapter'
```

**4. Start the app:**

```bash
(cd demo && ../.venv/Scripts/streamlit run app.py --server.headless true --server.address localhost)
```

**5. Open http://localhost:8501** in Chrome or Safari. The first load takes about a minute.

**6. Run one live search**, so that all server copies are awake. Keep the app open until the demo.

Stop the app with `Ctrl+C`. The server shuts down by itself.

## On stage

| Mode | Time | Needs |
|---|---|---|
| **Live** | about 2.5 to 3.5 min for 75 trials | internet and the model server |
| **Replay** | 30 s | nothing: the backup if the internet or the server fails |

1. Pick an example patient, or write your own note.
2. Choose **Live** or **Replay**.
3. Click **Read note** and check the profile.
4. Confirm it to start the search.

Replays exist for `trec-202137`, `trec-202145` and `trec-202159`. To go faster live, lower **Trials to check**: 15 trials took 75 s.

## If something goes wrong

| Problem | Solution |
|---|---|
| The server doesn't answer, or a search is stuck | Switch to **Replay**, then look at the log: `modal app logs trialgpt-llamacpp` |
| The server stays on `loading...` for several minutes | Other Modal jobs may be using all GPUs: check with `modal container list` |
| The LoRA list is empty | Deploy the server again (below) |
| The line above the results says "word filter" | Run `demo/embed_trials.py`, then restart the app |
| Port 8501 is in use | Add `--server.port 8502` to the start command |
| The app still runs old code after a `git pull` | Restart it |

The `modal` commands only work with access to the Modal workspace of the server.

**Deploy the model server again** (only after a change to `modal_llamacpp.py`, or if the LoRAs are missing):

```bash
PYTHONUTF8=1 WITH_LORA=1 COPIES=4 .venv/Scripts/modal deploy modal_llamacpp.py
```

**Record the replays of the other two example patients** (needs the server, 2 to 4 minutes each):

```bash
.venv/Scripts/python demo/record.py trec-20212 trec-202117
```
