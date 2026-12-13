#!/usr/bin/env python3
"""Can the LoRA model explain its score, in JSON, without ranking worse?

    python modal_lora_explain.py start --test   # a few pairs of one fold
    python modal_lora_explain.py start          # everything; the laptop can be turned off
    python modal_lora_explain.py status
    python modal_lora_explain.py fetch

4-bit model and adapters as in modal_lora_4bit.py. Ranking, on all pairs:
  value_first        {"value": "2", "explanation": "..."}, scored at the value
  explanation_first  {"explanation": "...", "value": "2"}, scored at the value
Explanations, on each patient's top 10 of the LoRA ranking:
  json               the explanation that follows the value in value_first
  followup_on/off    digit as before, then "explain", with the adapter on or off
"""

import json
import sys
import time
from pathlib import Path

import modal

import modal_lora_4bit as base
from modal_lora import MODEL, RUN as LORA_RUN, WORKSPACE, build_prompts, save_json, volume

APP = "trialgpt-lora-explain"
PARALLEL, CONTEXT, FOLDS = base.PARALLEL, base.CONTEXT, base.FOLDS
MAX_TOKENS = 350

OLD_SYSTEM, OLD_USER = "Answer with a single digit: 0, 1 or 2.", "Answer (0, 1 or 2):"
ABOUT = (
    '"explanation" is 2 to 4 sentences for a doctor: the main reasons for this value, naming the criteria '
    'that decided it and the facts in the patient note behind them.'
)
VALUE_FIRST = 'Answer with a JSON object: {"value": "0, 1 or 2", "explanation": "text"}. ' + ABOUT
EXPLANATION_FIRST = 'Answer with a JSON object: {"explanation": "text", "value": "0, 1 or 2"}. ' + ABOUT
FOLLOWUP = 'Explain this answer with a JSON object: {"explanation": "text"}. ' + ABOUT

image = base.server_image.add_local_python_source("modal_lora_4bit")
app = modal.App(APP, volumes={"/data": volume}, image=image)


def folder(test: bool) -> Path:
    path = Path("/data/runs") / (LORA_RUN + "_explain" + ("_test" if test else ""))
    path.mkdir(parents=True, exist_ok=True)
    return path


def log(test: bool, name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (folder(test) / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    volume.commit()


@app.function(gpu=base.GPU, memory=16 * 1024, timeout=5 * 60 * 60, retries=1)
def run_fold(fold: int, test: bool) -> None:
    sys.path.insert(0, "/repo")
    import math
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from trialgpt.ranker import Dataset, expected_label

    import numpy as np

    name, out = f"fold{fold}", folder(test)
    volume.reload()
    d = Dataset()
    prompts = build_prompts(d)
    rows = [i for i, x in enumerate(d.pairs) if x["fold"] == fold]
    key = lambda i: (d.pairs[i]["patient_id"], d.pairs[i]["trial_id"])
    saved = json.loads((Path("/data/runs") / (LORA_RUN + "_4bit") / f"{name}_lora.json").read_text(encoding="utf-8"))
    digit_p = {(r["patient_id"], r["trial_id"]): r["p"] for r in saved}

    by_patient = {}
    for i in rows:
        by_patient.setdefault(d.pairs[i]["patient_id"], []).append(i)
    top10 = []
    for ids in by_patient.values():
        s = expected_label(np.array([digit_p[key(i)] for i in ids]))
        top10 += [ids[j] for j in np.argsort(-s, kind="stable")[:10]]
    if test:
        rows, top10 = rows[::94][:12], top10[::19][:8]

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    digits = [tokenizer.encode(c, add_special_tokens=False)[0] for c in "012"]

    def tokens(messages, start=""):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text + start, add_special_tokens=False).input_ids

    def messages(i, instruction=None):
        system, user = prompts[i]
        if instruction:
            assert system.count(OLD_SYSTEM) == 1 and user.endswith(OLD_USER)
            system = system.replace(OLD_SYSTEM, instruction)
            user = user[: -len(OLD_USER)] + "JSON output:"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    server = subprocess.Popen(
        [
            "/app/llama-server", "-m", hf_hub_download(base.GGUF_REPO, base.GGUF_FILE),
            "--lora", f"/data/runs/{LORA_RUN}/{name}_adapter/adapter.gguf",
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL), "--ctx-size", str(PARALLEL * CONTEXT),
        ],
        stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT,
    )
    client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=900)
    for _ in range(600):
        if server.poll() is not None:
            raise RuntimeError("llama-server stopped:\n" + Path("/tmp/server.log").read_text()[-3000:])
        try:
            if client.get("/health").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(2)
    else:
        raise RuntimeError("llama-server did not start")
    log(test, name, f"server ready, {len(rows)} pairs, {len(top10)} for explanations")

    def post(prompt, scale, **options):
        r = client.post("/completion", json={"prompt": prompt, "temperature": 0, "lora": [{"id": 0, "scale": scale}], **options})
        r.raise_for_status()
        answer = r.json()
        if answer.get("truncated"):
            raise RuntimeError("prompt was cut off")
        return answer

    def value(prompt):
        answer = post(prompt, 1.0, n_predict=1, n_probs=100)
        found = {t["id"]: t["logprob"] for t in answer["completion_probabilities"][0]["top_logprobs"]}
        lowest = min(found.values())
        z = [found.get(t, lowest) for t in digits]
        p = [math.exp(v - max(z)) for v in z]
        return [v / sum(p) for v in p], sum(math.exp(found[t]) for t in digits if t in found)

    def write(prompt, scale):
        """The text of one JSON string that has already been opened."""
        answer = post(prompt, scale, n_predict=MAX_TOKENS, stop=['",', '"}', '"\n'])
        text = answer["content"]
        return text.strip(), answer.get("stop_type") == "word" or answer.get("stopping_word", "") != "", answer["tokens_predicted"]

    def value_first(i):
        p, on = value(tokens(messages(i, VALUE_FIRST), '{"value": "'))
        return {"p": p, "on_digits": on}

    def explanation_first(i):
        start = '{"explanation": "'
        m = messages(i, EXPLANATION_FIRST)
        text, closed, n = write(tokens(m, start), 1.0)
        p, on = value(tokens(m, start + text + '", "value": "'))
        return {"p": p, "on_digits": on, "explanation": text, "closed": closed, "tokens": n}

    def explanations(kind):
        def ask(i):
            if kind == "json":
                digit = str(int(np.argmax(value_first_p[key(i)])))
                text, closed, n = write(tokens(messages(i, VALUE_FIRST), '{"value": "' + digit + '", "explanation": "'), 1.0)
            else:
                digit = str(int(np.argmax(digit_p[key(i)])))
                m = messages(i) + [{"role": "assistant", "content": digit}, {"role": "user", "content": FOLLOWUP}]
                text, closed, n = write(tokens(m, '{"explanation": "'), 1.0 if kind == "followup_on" else 0.0)
            return {"value": digit, "label": int(d.pairs[i]["label"]), "explanation": text, "closed": closed, "tokens": n}
        return ask

    def run(kind, ask, ids):
        path = out / f"{name}_{kind}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        t = time.time()
        with ThreadPoolExecutor(PARALLEL) as pool:
            answers = [{"patient_id": key(i)[0], "trial_id": key(i)[1], **a} for i, a in zip(ids, pool.map(ask, ids))]
        save_json(path, answers)
        mean = lambda f: f"{sum(a[f] for a in answers) / len(answers):.3g}" if f in answers[0] else "-"
        log(test, name, f"{kind}: {len(ids)} pairs, {(time.time() - t) / len(ids):.2f} s each, on 0/1/2 {mean('on_digits')}, tokens {mean('tokens')}, finished {mean('closed')}")
        return answers

    if test:
        rows = list(dict.fromkeys(rows + top10))
    value_first_p = {(a["patient_id"], a["trial_id"]): a["p"] for a in run("value_first", value_first, rows)}
    for kind in ("json", "followup_on", "followup_off"):
        run(kind, explanations(kind), top10)
    run("explanation_first", explanation_first, rows)
    server.terminate()
    log(test, name, "finished")


@app.function(cpu=2, timeout=12 * 60 * 60)
def orchestrate(test: bool) -> None:
    folds = [0] if test else list(range(FOLDS))
    failed = 0
    for k, r in zip(folds, run_fold.map(folds, kwargs={"test": test}, return_exceptions=True)):
        if isinstance(r, BaseException):
            failed += 1
            log(test, "main", f"fold {k} failed: {type(r).__name__}: {str(r)[-1500:]}")
    log(test, "main", "STOPPED: run start again to continue" if failed else "ALL DONE")


def main():
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--test", action="store_true", help="a few pairs of one fold")
    args = ap.parse_args()
    run = LORA_RUN + "_explain" + ("_test" if args.test else "")
    cli, env = [sys.executable, "-m", "modal"], os.environ | {"PYTHONUTF8": "1"}
    if args.command == "start":
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn(args.test)
        print(f"\nStarted in workspace {WORKSPACE}. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif args.command == "status":
        for path in sorted(e.path for e in volume.listdir(f"runs/{run}") if e.path.endswith(".log")):
            print("\n".join(b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()[-6:]))
    else:
        subprocess.run([*cli, "volume", "get", "--force", "trialgpt-lora", f"runs/{run}", str(ROOT / "results")], env=env, check=True)


ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    main()
