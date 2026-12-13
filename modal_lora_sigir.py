#!/usr/bin/env python3
"""Scores SIGIR with the LoRAs trained on TREC 2021: does the LoRA work on new data?

    python modal_lora_sigir.py start --test   # 12 pairs
    python modal_lora_sigir.py start          # everything; the laptop can be turned off
    python modal_lora_sigir.py status
    python modal_lora_sigir.py fetch          # download and evaluate

Inference only, nothing is trained. 4-bit model on a 24 GB GPU, with the JSON format that
ranked best in modal_lora_explain.py: {"value": "2", "explanation": "..."}. No LoRA has
seen a SIGIR patient, so all five score every pair and their chances are averaged (fixed
before any result was seen). Explanations are written for each patient's 10 best trials,
for the averaged value.

Needs results/sigir_medgemma-26b_v0/ (the criterion answers). No label is uploaded.
"""

import io
import json
import sys
import time
from pathlib import Path

import modal

import modal_lora_4bit as base
import modal_lora_explain as explain
from modal_lora import MODEL, RUN as LORA_RUN, WORKSPACE, build_prompts, save_json, volume

APP = "trialgpt-lora-sigir"
ANSWERS = "sigir_medgemma-26b_v0"
RUN = "sigir_medgemma-26b_lora_v1"
FOLDS, PARALLEL, CONTEXT = base.FOLDS, base.PARALLEL, base.CONTEXT
ROOT = Path(__file__).resolve().parent

image = base.server_image.add_local_python_source("modal_lora_4bit", "modal_lora_explain")
app = modal.App(APP, volumes={"/data": volume}, image=image)


def run_name(test: bool) -> str:
    return RUN + ("_test" if test else "")


def log(test: bool, name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (Path("/data/runs") / run_name(test) / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    volume.commit()


def top10(rows: list) -> list:
    """Each patient's 10 best rows by the chance of label 1 plus twice that of label 2."""
    by_patient = {}
    for r in rows:
        by_patient.setdefault(r["patient_id"], []).append(r)
    return [r for rs in by_patient.values() for r in sorted(rs, key=lambda r: -(r["p"][1] + 2 * r["p"][2]))[:10]]


@app.function(gpu=base.GPU, memory=16 * 1024, timeout=2 * 60 * 60, retries=1, scaledown_window=2)
def run(fold: int, kind: str, test: bool) -> None:
    """kind "value": the chances of 0, 1 and 2 for every pair. kind "explanation": the text
    that follows the averaged value, for the top 10."""
    import math
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    volume.reload()
    out = Path("/data/runs") / run_name(test)
    path = out / (f"fold{fold}_value.json" if kind == "value" else "explanations.json")
    if path.exists():
        return
    prompts = {(x["patient_id"], x["trial_id"]): x for x in json.loads((out / "prompts.json").read_text(encoding="utf-8"))}
    rows = list(prompts.values()) if kind == "value" else top10(json.loads((out / "average.json").read_text(encoding="utf-8")))

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    digits = [tokenizer.encode(c, add_special_tokens=False)[0] for c in "012"]

    def tokens(row, start):
        x = prompts[row["patient_id"], row["trial_id"]]
        messages = [{"role": "system", "content": x["system"]}, {"role": "user", "content": x["user"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer(text + start, add_special_tokens=False).input_ids

    server = subprocess.Popen(
        [
            "/app/llama-server", "-m", hf_hub_download(base.GGUF_REPO, base.GGUF_FILE),
            "--lora", f"/data/runs/{LORA_RUN}/fold{fold}_adapter/adapter.gguf",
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
    name = f"fold{fold}"
    log(test, name, f"{kind}: server ready, {len(rows)} pairs")

    def post(prompt, **options):
        r = client.post("/completion", json={"prompt": prompt, "temperature": 0, "lora": [{"id": 0, "scale": 1.0}], **options})
        r.raise_for_status()
        answer = r.json()
        if answer.get("truncated"):
            raise RuntimeError("prompt was cut off")
        return answer

    def value(row):
        answer = post(tokens(row, '{"value": "'), n_predict=1, n_probs=100)
        found = {t["id"]: t["logprob"] for t in answer["completion_probabilities"][0]["top_logprobs"]}
        lowest = min(found.values())
        z = [found.get(t, lowest) for t in digits]
        p = [math.exp(v - max(z)) for v in z]
        return {"p": [v / sum(p) for v in p], "on_digits": sum(math.exp(found[t]) for t in digits if t in found)}

    def text(row):
        digit = str(max(range(3), key=lambda k: row["p"][k]))
        answer = post(tokens(row, '{"value": "' + digit + '", "explanation": "'), n_predict=explain.MAX_TOKENS, stop=['",', '"}', '"\n'])
        return {"value": digit, "explanation": answer["content"].strip(), "closed": answer.get("stop_type") == "word"}

    t, done, ask = time.time(), [], value if kind == "value" else text
    with ThreadPoolExecutor(PARALLEL) as pool:
        for row, answer in zip(rows, pool.map(ask, rows)):
            done.append({"patient_id": row["patient_id"], "trial_id": row["trial_id"], **answer})
            if len(done) % 500 == 0:
                log(test, name, f"{kind}: {len(done)} of {len(rows)} pairs, {(time.time() - t) / len(done):.2f} s each")
    save_json(path, done)
    log(test, name, f"{kind}: FINISHED {len(done)} pairs, {(time.time() - t) / len(done):.2f} s each")
    server.terminate()


@app.function(cpu=1, timeout=5 * 60 * 60)
def orchestrate(test: bool) -> None:
    folds, failed = list(range(FOLDS)), 0
    for k, r in zip(folds, run.map(folds, kwargs={"kind": "value", "test": test}, return_exceptions=True)):
        if isinstance(r, BaseException):
            failed += 1
            log(test, "main", f"fold {k} failed: {type(r).__name__}: {str(r)[-1000:]}")
    if failed:
        log(test, "main", "STOPPED: run start again to continue")
        return
    volume.reload()
    out = Path("/data/runs") / run_name(test)
    files = [json.loads((out / f"fold{k}_value.json").read_text(encoding="utf-8")) for k in folds]
    average = []
    for same in zip(*files):
        assert len({(r["patient_id"], r["trial_id"]) for r in same}) == 1
        average.append({"patient_id": same[0]["patient_id"], "trial_id": same[0]["trial_id"], "p": [sum(r["p"][j] for r in same) / len(same) for j in range(3)]})
    save_json(out / "average.json", average)
    volume.commit()
    run.remote(0, "explanation", test)
    log(test, "main", "ALL DONE")


def prompts(test: bool) -> list:
    """The finished messages, so that nothing else of SIGIR has to be uploaded."""
    from types import SimpleNamespace

    from run_experiment import load_predictions
    from trialgpt.data import load_cohort

    patients = load_cohort("sigir")
    answers = load_predictions(ROOT / "results" / ANSWERS / "predictions.jsonl")
    pairs = [{"patient_id": p["patient_id"], "trial_id": t["NCTID"]} for p in patients for t in p["trials"]]
    missing = [x for x in pairs if (x["patient_id"], x["trial_id"]) not in answers]
    if missing:
        sys.exit(f"{len(missing)} pairs have no criterion answers in results/{ANSWERS}")
    out = []
    for x, (system, user) in zip(pairs, build_prompts(SimpleNamespace(patients=patients, pairs=pairs, answers=answers))):
        assert system.count(explain.OLD_SYSTEM) == 1 and user.endswith(explain.OLD_USER)
        out.append(x | {
            "system": system.replace(explain.OLD_SYSTEM, explain.VALUE_FIRST),
            "user": user[: -len(explain.OLD_USER)] + "JSON output:",
        })
    return out[::262][:12] if test else out


def evaluate(folder: Path) -> None:
    import math

    import numpy as np

    from run_experiment import load_predictions
    from trialgpt.data import load_cohort, load_labels
    from trialgpt.evaluation import evaluate_patient, mean_metrics
    from trialgpt.scoring import trial_score

    labels = load_labels("sigir")
    trials = {p["patient_id"]: [t["NCTID"] for t in p["trials"]] for p in load_cohort("sigir")}
    read = lambda file: {(r["patient_id"], r["trial_id"]): r["p"][1] + 2 * r["p"][2] for r in json.loads((folder / file).read_text(encoding="utf-8"))}
    answers = load_predictions(ROOT / "results" / ANSWERS / "predictions.jsonl")
    scores = {"MedGemma, fixed formula": {k: trial_score(a) for k, a in answers.items()}, "LoRA, average of five": read("average.json")}
    scores |= {f"LoRA {k} alone": read(f"fold{k}_value.json") for k in range(FOLDS)}
    per, rankings = {}, {}
    for name, s in scores.items():
        rankings[name] = {p: sorted(ids, key=lambda t: -s[p, t]) for p, ids in trials.items()}
        per[name] = {p: evaluate_patient(r, labels[p]) for p, r in rankings[name].items()}
    first = per["MedGemma, fixed formula"]
    lines = ["| SIGIR, 58 patients | NDCG@10 | vs fixed formula (SE) | better / worse | P@10 (label 2) | P@10 (1 or 2) |", "|---|---:|---:|---:|---:|---:|"]
    for name, rows in per.items():
        m = mean_metrics(list(rows.values()))
        x = np.array([rows[p]["NDCG@10"] - first[p]["NDCG@10"] for p in rows])
        gain = "–" if rows is first else f"{x.mean():+.3f} ({x.std(ddof=1) / math.sqrt(len(x)):.3f})"
        lines.append(f"| {name} | {m['NDCG@10']:.3f} | {gain} | {(x > 1e-9).sum()} / {(x < -1e-9).sum()} | {m['P@10 (label 2)']:.3f} | {m['P@10 (label 1 or 2)']:.3f} |")
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "rankings.json").write_text(json.dumps(rankings["LoRA, average of five"], indent=1), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    print("\n".join(lines))


def main():
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--test", action="store_true", help="12 pairs")
    args = ap.parse_args()
    name = run_name(args.test)
    cli, env = [sys.executable, "-m", "modal"], os.environ | {"PYTHONUTF8": "1"}
    if args.command == "start":
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(json.dumps(prompts(args.test), ensure_ascii=False).encode()), f"runs/{name}/prompts.json")
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn(args.test)
        print(f"\nStarted in workspace {WORKSPACE}. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif args.command == "status":
        for path in sorted(e.path for e in volume.listdir(f"runs/{name}") if e.path.endswith(".log")):
            print("\n".join(b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()[-2:]))
    else:
        subprocess.run([*cli, "volume", "get", "--force", "trialgpt-lora", f"runs/{name}", str(ROOT / "results")], env=env, check=True)
        folder = ROOT / "results" / name
        if not args.test:
            evaluate(folder)


if __name__ == "__main__":
    main()
