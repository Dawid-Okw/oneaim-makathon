#!/usr/bin/env python3
"""Scores the trials that only `--filter embeddings` picks with the existing LoRAs, and
compares the two filters.

    python modal_lora_filter.py run        # about 15 min; keep the computer on
    python modal_lora_filter.py evaluate   # only compare the saved scores again

Inference only, nothing is trained. The setup is the one of modal_lora_4bit.py: the 4-bit
model on a 24 GB GPU, the same prompt, and for each patient the LoRA that never saw them.
50 pairs with a known score are scored again, to check that old and new scores agree.
No label is uploaded.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import modal

import modal_lora_4bit as base
from modal_lora import MODEL, RUN as LORA_RUN, build_prompts, volume

RUN = LORA_RUN + "_4bit_embeddings"
ROOT = Path(__file__).resolve().parent
KNOWN_PER_FOLD = 10

app = modal.App("trialgpt-lora-filter", volumes={"/data": volume}, image=base.server_image.add_local_python_source("modal_lora_4bit"))


@app.function(gpu=base.GPU, memory=16 * 1024, timeout=60 * 60, retries=1, scaledown_window=2)
def score(fold: int, rows: list) -> list:
    """The same calls as score_fold() in modal_lora_4bit.py, with the adapter switched on."""
    import math
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    digits = [tokenizer.encode(c, add_special_tokens=False)[0] for c in "012"]
    server = subprocess.Popen(
        [
            "/app/llama-server", "-m", hf_hub_download(base.GGUF_REPO, base.GGUF_FILE),
            "--lora", f"/data/runs/{LORA_RUN}/fold{fold}_adapter/adapter.gguf",
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(base.PARALLEL), "--ctx-size", str(base.PARALLEL * base.CONTEXT),
        ],
        stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT,
    )
    client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=600)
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
    print(f"fold {fold}: server ready, {len(rows)} pairs", flush=True)

    def ask(row):
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        r = client.post("/completion", json={
            "prompt": tokenizer(text, add_special_tokens=False).input_ids,
            "n_predict": 1, "n_probs": 100, "temperature": 0, "lora": [{"id": 0, "scale": 1.0}],
        })
        r.raise_for_status()
        answer = r.json()
        if answer.get("truncated"):
            raise RuntimeError("prompt was cut off")
        found = {t["id"]: t["logprob"] for t in answer["completion_probabilities"][0]["top_logprobs"]}
        lowest = min(found.values())
        z = [max(found.get(t, lowest), -1e3) for t in digits]
        p = [math.exp(v - max(z)) for v in z]
        return {
            "patient_id": row["patient_id"], "trial_id": row["trial_id"], "p": [v / sum(p) for v in p],
            "on_digits": sum(math.exp(found[t]) for t in digits if t in found),
        }

    started = time.time()
    with ThreadPoolExecutor(base.PARALLEL) as pool:
        out = list(pool.map(ask, rows))
    print(f"fold {fold}: finished, {(time.time() - started) / len(rows):.2f} s each", flush=True)
    server.terminate()
    return out


def load():
    """The cohort, and the order of both filters."""
    from trialgpt.prefilter import EmbeddingPrefilter
    from trialgpt.ranker import CONDITIONS, Dataset

    d = Dataset()
    vectors = EmbeddingPrefilter.load_vectors(ROOT / "prefilter" / "cache" / "trec_2021_short.npz")
    sorter = EmbeddingPrefilter(d.patients, vectors)
    conditions = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    return d, {p["patient_id"]: [t["NCTID"] for t in sorter.order(p, conditions[p["patient_id"]])] for p in d.patients}


def old_rows() -> dict:
    folder = ROOT / "results" / (LORA_RUN + "_4bit")
    return {(r["patient_id"], r["trial_id"]): r for k in range(base.FOLDS) for r in json.loads((folder / f"fold{k}_lora.json").read_text(encoding="utf-8"))}


def run() -> None:
    import random
    from types import SimpleNamespace

    from trialgpt.ranker import TOP

    out = ROOT / "results" / RUN
    out.mkdir(parents=True, exist_ok=True)
    d, order = load()
    old = old_rows()
    jobs = []
    for fold in range(base.FOLDS):
        if (out / f"fold{fold}_lora.json").exists():
            continue
        pids = [p for p in order if d.folds[p] == fold]
        new = [(p, t) for p in pids for t in order[p][:TOP] if (p, t) not in old and (p, t) in d.answers]
        known = random.Random(fold).sample(sorted(k for k in old if d.folds[k[0]] == fold), KNOWN_PER_FOLD)
        pairs = [{"patient_id": p, "trial_id": t} for p, t in new + known]
        prompts = build_prompts(SimpleNamespace(patients=d.patients, pairs=pairs, answers=d.answers))
        jobs.append((fold, [x | {"system": s, "user": u} for x, (s, u) in zip(pairs, prompts)]))
    print("pairs per fold:", {fold: len(rows) for fold, rows in jobs}, flush=True)
    if not jobs:
        return
    with modal.enable_output(), app.run():
        for (fold, _), rows in zip(jobs, score.starmap(jobs, return_exceptions=True)):
            if isinstance(rows, BaseException):
                print(f"fold {fold} failed, run again to repeat it: {type(rows).__name__}: {str(rows)[-1500:]}")
                continue
            (out / f"fold{fold}_lora.json").write_text(json.dumps(rows), encoding="utf-8")


def evaluate() -> None:
    import math

    import numpy as np

    from trialgpt.evaluation import evaluate_patient
    from trialgpt.ranker import TOP

    out = ROOT / "results" / RUN
    files = sorted(out.glob("fold*_lora.json"))
    if len(files) < base.FOLDS:
        sys.exit(f"Only {len(files)} of {base.FOLDS} folds are scored. Use run again.")
    d, order = load()
    value = lambda r: r["p"][1] + 2 * r["p"][2]
    old = {k: value(r) for k, r in old_rows().items()}
    scored = {(r["patient_id"], r["trial_id"]): r for f in files for r in json.loads(f.read_text(encoding="utf-8"))}
    known = sorted(scored.keys() & old.keys())
    a, b = np.array([value(scored[k]) for k in known]), np.array([old[k] for k in known])
    print(f"{len(known)} known pairs scored again: largest difference {abs(a - b).max():.4f}, correlation {np.corrcoef(a, b)[0, 1]:.4f}")
    print(f"{len(scored) - len(known)} new pairs, {np.mean([r['on_digits'] for r in scored.values()]):.1%} of the probability on 0/1/2")
    scores = {k: value(r) for k, r in scored.items()} | old

    per, labels, rankings = {}, {}, {}
    for name, ids in (("words", d.order), ("embeddings", order)):
        ranked = {p: sorted(x[:TOP], key=lambda t: -scores.get((p, t), -1)) + x[TOP:] for p, x in ids.items()}
        rankings[name] = ranked
        per[name] = {p: evaluate_patient(r, d.labels[p]) for p, r in ranked.items()}
        labels[name] = [sum(d.labels[p][t] == c for p, r in ranked.items() for t in r[:10]) for c in (2, 1, 0)]
    lines = [
        "| Filter, then LoRA (4-bit) | NDCG@10 | P@10 (label 2) | P@10 (1 or 2) | Top-10 places: eligible / excluded / irrelevant |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rows in per.items():
        m = np.array([list(x.values()) for x in rows.values()]).mean(0)
        lines.append(f"| {name} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {' / '.join(map(str, labels[name]))} |")
    x = np.array([per["embeddings"][p]["NDCG@10"] - per["words"][p]["NDCG@10"] for p in order])
    lines += ["", f"Change in NDCG@10: {x.mean():+.4f} (standard error {x.std(ddof=1) / math.sqrt(len(x)):.4f}). "
              f"Better for {(x > 1e-9).sum()} patients, worse for {(x < -1e-9).sum()}, the same for {(abs(x) <= 1e-9).sum()}."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    (out / "rankings.json").write_text(json.dumps(rankings["embeddings"], indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "evaluate"])
    if ap.parse_args().command == "run":
        run()
    evaluate()
