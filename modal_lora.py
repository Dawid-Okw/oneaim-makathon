#!/usr/bin/env python3
"""Trains and tests a LoRA on MedGemma's final score, overnight on Modal.

    python modal_lora.py start     # deploy and start; the laptop can be turned off then
    python modal_lora.py status    # how far is it?
    python modal_lora.py fetch     # download everything into results/<run>/

It reuses MedGemma's saved answers for TREC 2021 (benchmarks/), so no criteria are
checked again. For each of 5 folds, one GPU
  1. scores the 15 test patients with the untrained model,
  2. trains a LoRA on the other 60 patients,
  3. scores the same 15 test patients with it.
The scores are then combined with the learned weights in trialgpt/ranker.py.

Every step is saved in the Modal volume "trialgpt-lora". Running start again continues
a stopped run: finished folds are skipped, and training goes on from the last checkpoint.

--final trains the one LoRA of the final system instead: on all 75 patients, with the same
settings, and on the 75 trials per patient that the embedding filter picks. It has no test
patients left, so its quality is the one measured with the 5 folds.

--smoke tests all of this for little money: one fold, about 400 pairs, and Gemma 4 26B, the
openly licensed model with the same architecture.

Development only: the final system must run without cloud services.
"""

import json
import os
import sys
import time
from pathlib import Path

WORKSPACE = "david-okwieka"
if "MODAL_TASK_ID" not in os.environ:  # on this computer, not inside Modal
    os.environ["MODAL_PROFILE"] = WORKSPACE

import modal

SMOKE = os.environ.get("LORA_SMOKE") == "1" or "--smoke" in sys.argv
FINAL = os.environ.get("LORA_FINAL") == "1" or "--final" in sys.argv
MODEL = "google/gemma-4-26B-A4B-it" if SMOKE else "google/medgemma-2-26B-A4B-it"
APP = "trialgpt-lora-smoke" if SMOKE else "trialgpt-lora"
RUN = "smoke2" if SMOKE else "trec_2021_medgemma-26b_lora_v1"
if FINAL:
    APP, RUN = APP + "-final", "smoke_final" if SMOKE else "trec_2021_medgemma-26b_lora_final"
FILTER = "embeddings" if FINAL else "words"
VOLUME = "trialgpt-lora"

GPU = "A100-80GB"  # the weights take 52 GB in 16-bit
# Fixed before any result was seen, and never tuned on the test patients.
RANK, LEARNING_RATE, BATCH = 16, 1e-4, 8
CHECKPOINT_EVERY = 50  # batches

ROOT = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.14.1", "transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0",
        "numpy", "scikit-learn==1.10.0", "nltk", "pillow", "torchvision",
    )
    .run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab")
    .env({"HF_HOME": "/data/hf", "LORA_SMOKE": "1" if SMOKE else "0", "LORA_FINAL": "1" if FINAL else "0", "USE_HUB_KERNELS": "NO", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_ALLOC_CONF": "expandable_segments:True"})
)
if modal.is_local():
    image = image.add_local_dir(ROOT / "trialgpt", "/repo/trialgpt", ignore=["**/__pycache__/**"])
    image = image.add_local_dir(ROOT / "prompts", "/repo/prompts")
    # Only the development cohort is uploaded, never the final test.
    image = image.add_local_dir(ROOT / "dataset" / "trec_2021", "/repo/dataset/trec_2021")
    for file in ("benchmarks/trec_2021_medgemma-26b_v0/predictions.jsonl.gz", "results/trec_2021_medgemma-26b_conditions.json"):
        image = image.add_local_file(ROOT / file, f"/repo/{file}")
    if FINAL:
        file = "prefilter/cache/trec_2021_short.npz"
        image = image.add_local_file(ROOT / file, f"/repo/{file}")

volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
# HF_TOKEN of an account that accepted the terms of the MedGemma weights.
secrets = [] if SMOKE else [modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])]
app = modal.App(APP, image=image, volumes={"/data": volume})


def out_folder() -> Path:
    folder = Path("/data/runs") / RUN
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_json(path: Path, data) -> None:
    """Never leaves a half-written file behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def log(name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (out_folder() / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    volume.commit()


@app.function(secrets=secrets, timeout=2 * 60 * 60, cpu=4, retries=2)
def download() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, ignore_patterns=["*.gguf", "original/*"])
    volume.commit()


def build_prompts(d) -> list:
    """One (system, user) per pair of d.pairs."""
    import tomllib

    from trialgpt.aggregation import matching_to_text
    from trialgpt.matching import number_sentences
    from trialgpt.prompts import PLACEHOLDER, PROMPTS

    text = tomllib.loads((PROMPTS / "lora_score.toml").read_text(encoding="utf-8"))
    notes = {p["patient_id"]: number_sentences(p["patient"]) for p in d.patients}
    trials = {t["NCTID"]: t for p in d.patients for t in p["trials"]}
    out = []
    for x in d.pairs:
        key, t = (x["patient_id"], x["trial_id"]), trials[x["trial_id"]]
        values = {
            "patient": notes[x["patient_id"]],
            "title": t["brief_title"],
            "diseases": ", ".join(t["diseases_list"]),
            "interventions": ", ".join(t["drugs_list"]),
            "summary": t["brief_summary"],
            "predictions": matching_to_text(d.answers[key]["matching"], t),
        }
        out.append((text["system"].strip(), PLACEHOLDER.sub(lambda m: values[m[1]], text["user"]).strip()))
    return out


@app.function(gpu=GPU, timeout=6 * 60 * 60, memory=32 * 1024, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_fold(fold: int) -> dict:
    """With --final, fold is FOLDS: no patient is in it, so all of them are for training."""
    sys.path.insert(0, "/repo")
    os.environ["HF_HUB_OFFLINE"] = "1"  # the weights are in the volume; needs no token
    import math
    import random

    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from trialgpt.ranker import Dataset

    name, folder = "final" if FINAL else f"fold{fold}", out_folder()
    volume.reload()
    if (folder / (f"{name}_losses.json" if FINAL else f"{name}_lora.json")).exists():
        log(name, "already finished")
        return {"fold": fold}

    started = time.time()
    d = Dataset(FILTER)
    prompts = build_prompts(d)
    train = [i for i, x in enumerate(d.pairs) if x["fold"] != fold]
    test = [i for i, x in enumerate(d.pairs) if x["fold"] == fold]
    assert not {d.pairs[i]["patient_id"] for i in train} & {d.pairs[i]["patient_id"] for i in test}
    random.Random(fold).shuffle(train)
    if SMOKE:  # the longest prompts too: they decide whether the memory is enough
        size = lambda i: -len(prompts[i][1])
        train = sorted(train, key=size)[: BATCH] + train[: 50 * BATCH]
        test = random.Random(0).sample(test, min(200, len(test)))

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    digits = [tokenizer.encode(c, add_special_tokens=False) for c in "012"]
    assert all(len(x) == 1 for x in digits), digits
    digits = torch.tensor([x[0] for x in digits], device="cuda")

    def encode(i):
        system, user = prompts[i]
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()

    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    log(name, f"model loaded after {time.time() - started:.0f} s; {len(train)} training and {len(test)} test pairs")

    def logits(i):
        ids = encode(i)
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1, use_cache=False).logits[0, -1].float()

    def score(kind):
        path = folder / f"{name}_{kind}.json"
        if path.exists() or not test:
            return
        t, rows, on_digits = time.time(), [], 0.0
        model.eval()
        with torch.inference_mode():
            for i in test:
                z = logits(i)
                on_digits += z.softmax(-1)[digits].sum().item()
                x = d.pairs[i]
                rows.append({"patient_id": x["patient_id"], "trial_id": x["trial_id"], "p": z[digits].softmax(-1).tolist()})
        save_json(path, rows)
        log(name, f"{kind}: {len(rows)} pairs, {(time.time() - t) / len(rows):.2f} s each, {on_digits / len(rows):.1%} of the probability on 0/1/2")

    score("untrained")

    # The language model's attention and dense layers; the experts stay as they are.
    # These layers exist one to one in llama.cpp, so the adapter can be used locally.
    model = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05,
        target_modules=r".*language_model.*\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    ))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    weights = [p for p in model.parameters() if p.requires_grad]
    log(name, f"{sum(p.numel() for p in weights) / 1e6:.1f} M trainable weights")

    optimizer = torch.optim.AdamW(weights, lr=LEARNING_RATE, weight_decay=0.01)
    batches = [train[i : i + BATCH] for i in range(0, len(train), BATCH)]
    warmup = max(1, len(batches) // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1, s / len(batches))))
    ))
    torch.manual_seed(fold)
    checkpoint, done, losses = folder / f"{name}.ckpt", 0, []
    if checkpoint.exists():
        c = torch.load(checkpoint, map_location="cuda")
        set_peft_model_state_dict(model, c["lora"])
        optimizer.load_state_dict(c["optimizer"])
        schedule.load_state_dict(c["schedule"])
        done, losses = c["done"], c["losses"]
        log(name, f"continuing from batch {done}")

    def save_checkpoint(done):
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({"lora": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "done": done, "losses": losses}, tmp)
        tmp.replace(checkpoint)
        volume.commit()

    t, first = time.time(), done
    model.train()
    for step in range(done, len(batches)):
        total = 0.0
        for i in batches[step]:
            # Against the whole vocabulary, so that the model keeps answering with a digit.
            target = digits[d.pairs[i]["label"]][None]
            loss = torch.nn.functional.cross_entropy(logits(i)[None], target) / len(batches[step])
            loss.backward()
            total += loss.item()
        if not math.isfinite(total):
            raise RuntimeError(f"loss is {total} at batch {step}")
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(total)
        if (step + 1) % (10 if SMOKE else 25) == 0:
            each = (time.time() - t) / (step + 1 - first)
            log(name, f"batch {step + 1}/{len(batches)}, loss {sum(losses[-25:]) / len(losses[-25:]):.3f}, {each / BATCH:.2f} s per pair, {each * (len(batches) - step - 1) / 60:.0f} min left")
        if (step + 1) % (20 if SMOKE else CHECKPOINT_EVERY) == 0:
            save_checkpoint(step + 1)

    model.save_pretrained(folder / f"{name}_adapter")
    save_json(folder / f"{name}_losses.json", losses)
    model.gradient_checkpointing_disable()
    score("lora")
    checkpoint.unlink(missing_ok=True)
    minutes = (time.time() - started) / 60
    log(name, f"finished in {minutes:.0f} min, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.0f} GB")
    return {"fold": fold, "minutes": minutes}


@app.function(timeout=24 * 60 * 60, cpu=2)
def orchestrate() -> str:
    """Runs everything. Lives on Modal, so no laptop has to stay on."""
    sys.path.insert(0, "/repo")
    from trialgpt.ranker import FOLDS, Dataset, report, table

    folder = out_folder()
    save_json(folder / "config.json", {
        "model": MODEL, "rank": RANK, "learning_rate": LEARNING_RATE, "batch": BATCH, "epochs": 1,
        "prompt": Path("/repo/prompts/lora_score.toml").read_text(encoding="utf-8"),
        "filter": FILTER, "trained_on": "all patients" if FINAL else "4 of 5 folds",
    })
    if FINAL:
        log("main", "downloading the model")
        download.remote()
        log("main", "model downloaded, training on all patients")
        run_fold.remote(FOLDS)
        log("main", "ALL DONE")
        return "final adapter saved"
    d = Dataset(FILTER)

    def write_report(lora=None, untrained=None):
        result = report(d, lora, untrained)
        for part in ("variants", "weights", "rankings"):
            save_json(folder / f"{part}.json", result[part])
        rows = [x | {"scores": {n: s[i] for n, s in result["scores"].items()}} for i, x in enumerate(d.pairs)]
        save_json(folder / "pairs.json", rows)
        (folder / "summary.md").write_text(table(result) + "\n", encoding="utf-8")
        volume.commit()
        return table(result)

    write_report()  # step 5 alone is safe, whatever happens below
    log("main", "step 5 done, downloading the model")
    download.remote()
    log("main", "model downloaded, starting the folds")
    folds = [0] if SMOKE else range(FOLDS)
    for k, r in zip(folds, run_fold.map(folds, return_exceptions=True)):
        if isinstance(r, BaseException):
            log("main", f"fold {k} failed: {type(r).__name__}: {str(r)[:500]}")
    volume.reload()

    def collect(kind):
        rows = [r for f in sorted(folder.glob(f"fold*_{kind}.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
        p = {(r["patient_id"], r["trial_id"]): r["p"] for r in rows}
        log("main", f"{kind}: {len(p)} of {len(d.pairs)} pairs scored")
        complete = all((x["patient_id"], x["trial_id"]) in p for x in d.pairs)
        import numpy as np
        return np.array([p[x["patient_id"], x["trial_id"]] for x in d.pairs]) if complete else None

    lora, untrained = collect("lora"), collect("untrained")
    text = write_report(lora, untrained)
    log("main", "ALL DONE" if lora is not None else "STOPPED: not all folds are there. Run start again to continue.")
    print(text)
    return text


def main():
    import argparse
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--smoke", action="store_true", help="short, cheap test with Gemma 4 26B")
    ap.add_argument("--final", action="store_true", help="one LoRA on all patients, for the final system")
    command = ap.parse_args().command
    env = os.environ | {"LORA_SMOKE": "1" if SMOKE else "0", "LORA_FINAL": "1" if FINAL else "0", "PYTHONUTF8": "1"}
    cli = [sys.executable, "-m", "modal"]
    job = ROOT / "results" / f"{RUN}_job.json"

    if command == "start":
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn()
        job.parent.mkdir(exist_ok=True)
        job.write_text(json.dumps({"call_id": call.object_id, "url": call.get_dashboard_url()}), encoding="utf-8")
        print(f"\nStarted in workspace {WORKSPACE}. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif command == "status":
        files = [e.path for e in volume.listdir(f"runs/{RUN}") if e.path.endswith(".log")]
        for path in sorted(files):
            lines = b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()
            print("\n".join(lines[-3:]))
    else:
        target = ROOT / "results"
        subprocess.run([*cli, "volume", "get", "--force", VOLUME, f"runs/{RUN}", str(target)], env=env, check=True)
        print(f"Saved in {target / RUN}" if FINAL else (target / RUN / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
