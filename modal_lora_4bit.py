#!/usr/bin/env python3
"""Tests the LoRA adapters of modal_lora.py on the 4-bit model, on a 24 GB GPU.

    python modal_lora_4bit.py start --test   # one fold, 40 pairs
    python modal_lora_4bit.py start          # everything; the laptop can be turned off
    python modal_lora_4bit.py status
    python modal_lora_4bit.py fetch          # into results/<run>/

This is the setup of the final system: llama.cpp with the same 4-bit file as the v0
baseline, and the adapter on top. Each patient is scored by the adapter that never saw
them, on the same pairs, and with the same tokens as in training. The adapter switched
off gives the untrained score.
"""

import json
import sys
import time
from pathlib import Path

import modal

from modal_lora import MODEL, RUN as LORA_RUN, WORKSPACE, build_prompts, save_json, volume

GGUF_REPO, GGUF_FILE = "unsloth/medgemma-2-26B-A4B-it-GGUF", "medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf"
APP = "trialgpt-lora-4bit"
GPU = "A10G"  # 24 GB, the challenge's memory budget
PARALLEL, CONTEXT = 4, 12288  # requests at the same time, tokens for each
FOLDS = 5

ROOT = Path(__file__).resolve().parent


def with_repo(image):
    image = image.run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab").env({"HF_HOME": "/data/hf"})
    if modal.is_local():
        image = image.add_local_dir(ROOT / "trialgpt", "/repo/trialgpt", ignore=["**/__pycache__/**"])
        image = image.add_local_dir(ROOT / "prompts", "/repo/prompts")
        image = image.add_local_dir(ROOT / "dataset" / "trec_2021", "/repo/dataset/trec_2021")
        for file in ("benchmarks/trec_2021_medgemma-26b_v0/predictions.jsonl.gz", "results/trec_2021_medgemma-26b_conditions.json"):
            image = image.add_local_file(ROOT / file, f"/repo/{file}")
    return image.add_local_python_source("modal_lora")


PACKAGES = ["numpy", "scikit-learn==1.10.0", "nltk", "transformers==5.27.1", "huggingface_hub", "jinja2"]
convert_image = with_repo(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands("git clone --depth 1 --branch b13209 https://github.com/ggml-org/llama.cpp /llama.cpp")
    .uv_pip_install("torch==2.14.1", "safetensors", "sentencepiece", "protobuf", "/llama.cpp/gguf-py", *PACKAGES)
)
server_image = with_repo(
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda-b13209", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("httpx", *PACKAGES)
)
app = modal.App(APP, volumes={"/data": volume})


def folder(test: bool) -> Path:
    path = Path("/data/runs") / (LORA_RUN + "_4bit" + ("_test" if test else ""))
    path.mkdir(parents=True, exist_ok=True)
    return path


def log(test: bool, name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (folder(test) / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    volume.commit()


@app.function(image=convert_image, cpu=4, memory=16 * 1024, timeout=60 * 60)
def prepare(test: bool) -> None:
    """Downloads the 4-bit model and rewrites the adapters in llama.cpp's format."""
    import os
    import subprocess

    from huggingface_hub import hf_hub_download, snapshot_download

    hf_hub_download(GGUF_REPO, GGUF_FILE)
    base = snapshot_download(MODEL, local_files_only=True)
    for fold in range(FOLDS):
        source = Path("/data/runs") / LORA_RUN / f"fold{fold}_adapter"
        target = source / "adapter.gguf"
        if target.exists():
            continue
        r = subprocess.run(
            [sys.executable, "/llama.cpp/convert_lora_to_gguf.py", "--base", base, "--outtype", "f16", "--outfile", "/tmp/adapter.gguf", str(source)],
            capture_output=True, text=True, env=os.environ | {"HF_HUB_OFFLINE": "1"},
        )
        if r.returncode:
            raise RuntimeError(f"converting fold {fold} failed:\n{(r.stdout + r.stderr)[-3000:]}")
        import shutil

        shutil.copy("/tmp/adapter.gguf", target)
        from gguf import GGUFReader

        n = len(GGUFReader(target).tensors)
        log(test, "main", f"adapter {fold}: {n} tensors, {target.stat().st_size / 1e6:.0f} MB")
    volume.commit()


@app.function(image=server_image, gpu=GPU, memory=16 * 1024, timeout=5 * 60 * 60, retries=1)
def score_fold(fold: int, test: bool) -> None:
    sys.path.insert(0, "/repo")
    import math
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    from trialgpt.ranker import Dataset

    name, out = f"fold{fold}", folder(test)
    volume.reload()
    d = Dataset()
    prompts = build_prompts(d)
    rows = [i for i, x in enumerate(d.pairs) if x["fold"] == fold]
    if test:
        rows = sorted(rows, key=lambda i: -len(prompts[i][1]))[:4] + rows[::31][:36]

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    digits = [tokenizer.encode(c, add_special_tokens=False)[0] for c in "012"]

    def tokens(i):
        system, user = prompts[i]
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return tokenizer(text, add_special_tokens=False).input_ids

    server_log = open("/tmp/server.log", "w")
    server = subprocess.Popen(
        [
            "/app/llama-server", "-m", hf_hub_download(GGUF_REPO, GGUF_FILE),
            "--lora", f"/data/runs/{LORA_RUN}/{name}_adapter/adapter.gguf",
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL), "--ctx-size", str(PARALLEL * CONTEXT),
        ],
        stdout=server_log, stderr=subprocess.STDOUT,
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
    log(test, name, f"server ready, {len(rows)} pairs, adapters: {client.get('/lora-adapters').json()}")

    def ask(i, scale):
        r = client.post("/completion", json={
            "prompt": tokens(i), "n_predict": 1, "n_probs": 100, "temperature": 0,
            "lora": [{"id": 0, "scale": scale}],
        })
        r.raise_for_status()
        answer = r.json()
        if answer.get("truncated"):
            raise RuntimeError("prompt was cut off")
        found = {t["id"]: t["logprob"] for t in answer["completion_probabilities"][0]["top_logprobs"]}
        lowest = min(found.values())
        z = [max(found.get(t, lowest), -1e3) for t in digits]  # not listed: at most as likely as the last one
        top = max(z)
        p = [math.exp(v - top) for v in z]
        x = d.pairs[i]
        return {
            "patient_id": x["patient_id"], "trial_id": x["trial_id"], "p": [v / sum(p) for v in p],
            "on_digits": sum(math.exp(found[t]) for t in digits if t in found),
        }

    for kind, scale in (("lora", 1.0), ("untrained", 0.0)):
        path = out / f"{name}_{kind}.json"
        if path.exists():
            continue
        t = time.time()
        with ThreadPoolExecutor(PARALLEL) as pool:
            answers = list(pool.map(lambda i: ask(i, scale), rows))
        save_json(path, answers)
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        log(test, name, f"{kind}: {len(rows)} pairs, {(time.time() - t) / len(rows):.2f} s each, {sum(a['on_digits'] for a in answers) / len(rows):.1%} on 0/1/2, GPU memory {used}")
    server.terminate()


@app.function(image=server_image, cpu=2, timeout=12 * 60 * 60)
def orchestrate(test: bool) -> None:
    sys.path.insert(0, "/repo")
    import numpy as np

    from trialgpt.ranker import Dataset, expected_label, report, table

    out = folder(test)
    prepare.remote(test)
    folds = [0] if test else list(range(FOLDS))
    for k, r in zip(folds, score_fold.map(folds, kwargs={"test": test}, return_exceptions=True)):
        if isinstance(r, BaseException):
            log(test, "main", f"fold {k} failed: {type(r).__name__}: {str(r)[-1500:]}")
    volume.reload()
    d = Dataset()

    def collect(path, kind):
        files = sorted(path.glob(f"fold*_{kind}.json"))
        return {(r["patient_id"], r["trial_id"]): r["p"] for f in files for r in json.loads(f.read_text(encoding="utf-8"))}

    arrays = {}
    for kind in ("untrained", "lora"):
        small, full = collect(out, kind), collect(out.parent / LORA_RUN, kind)
        common = sorted(small.keys() & full.keys())
        if common:
            a, b = (np.array([p[k] for k in common]) for p in (small, full))
            log(test, "main", f"{kind}, 4-bit vs 16-bit on {len(common)} pairs: same top label {np.mean(a.argmax(1) == b.argmax(1)):.1%}, correlation of the scores {np.corrcoef(expected_label(a), expected_label(b))[0, 1]:.3f}")
        if len(small) == len(d.pairs):
            arrays[kind] = np.array([small[x["patient_id"], x["trial_id"]] for x in d.pairs])
    if len(arrays) == 2:
        result = report(d, arrays["lora"], arrays["untrained"])
        for part in ("variants", "weights", "rankings"):
            save_json(out / f"{part}.json", result[part])
        save_json(out / "pairs.json", [x | {"scores": {n: s[i] for n, s in result["scores"].items()}} for i, x in enumerate(d.pairs)])
        (out / "summary.md").write_text(table(result) + "\n", encoding="utf-8")
    log(test, "main", "ALL DONE" if len(arrays) == 2 or test else "STOPPED: not all folds are there. Run start again.")


def main():
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--test", action="store_true", help="one fold, 40 pairs")
    args = ap.parse_args()
    run = LORA_RUN + "_4bit" + ("_test" if args.test else "")
    cli, env = [sys.executable, "-m", "modal"], os.environ | {"PYTHONUTF8": "1"}
    if args.command == "start":
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn(args.test)
        print(f"\nStarted in workspace {WORKSPACE}. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif args.command == "status":
        for path in sorted(e.path for e in volume.listdir(f"runs/{run}") if e.path.endswith(".log")):
            print("\n".join(b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()[-4:]))
    else:
        subprocess.run([*cli, "volume", "get", "--force", "trialgpt-lora", f"runs/{run}", str(ROOT / "results")], env=env, check=True)
        summary = ROOT / "results" / run / "summary.md"
        print(summary.read_text(encoding="utf-8") if summary.exists() else "No summary yet.")


if __name__ == "__main__":
    main()
