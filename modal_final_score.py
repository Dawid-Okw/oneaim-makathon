#!/usr/bin/env python3
"""The last step of the final system: the LoRA score, the ranking and the explanations.

    python modal_final_score.py start --test        # 24 pairs with a known score, about 5 min
    python modal_final_score.py start --dev         # the final setup on TREC 2021, see below
    python modal_final_score.py start --final-test  # TREC 2022, once
    python modal_final_score.py status --final-test
    python modal_final_score.py fetch --final-test  # download, rank and evaluate

--final-test needs the finished runs of "modal_lora.py --final" (the LoRA trained on all of
TREC 2021) and modal_final_test.py (the criterion answers). start checks that both are done.

--dev measures the same setup on TREC 2021: embedding filter, and the JSON prompt with the
value first. Each patient is scored by the fold LoRA that never saw them. Only the trials
without a saved score are run, plus about 10 known ones per fold as a check.

The setup is the one of modal_lora_explain.py ("value_first"): 4-bit model on a 24 GB GPU,
{"value": "2", "explanation": "..."}. A trial's score is the chance of 1 plus twice that of
2. Explanations are written for each patient's 10 best trials. No label is uploaded. The
computer can be turned off after starting, and starting again continues a stopped run.
Development only: the final system must run without cloud services.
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

APP = "trialgpt-final-score"
FINAL_LORA = "trec_2021_medgemma-26b_lora_final"
ANSWERS = "trec_2022_medgemma-26b_final"  # of modal_final_test.py, in the volume "trialgpt-runs"
RUNS = {"test": "final_score_dry_run", "dev": "trec_2021_medgemma-26b_final_setup", "final-test": "trec_2022_medgemma-26b_final_scores"}
FINAL_GPUS = 2
ROOT = Path(__file__).resolve().parent

extra = ("modal_lora_4bit", "modal_lora_explain")
server_image = base.server_image.add_local_python_source(*extra)
convert_image = base.convert_image.add_local_python_source(*extra)
app = modal.App(APP, volumes={"/data": volume})


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(run: str, name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (Path("/data/runs") / run / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    volume.commit()


def expected(row: dict) -> float:
    return row["p"][1] + 2 * row["p"][2]


def top10(rows: list) -> list:
    by_patient = {}
    for r in rows:
        by_patient.setdefault(r["patient_id"], []).append(r)
    return [r for rs in by_patient.values() for r in sorted(rs, key=lambda r: -expected(r))[:10]]


@app.function(image=convert_image, cpu=4, memory=16 * 1024, timeout=60 * 60, retries=1)
def convert(run: str, adapter: str, again: bool) -> None:
    """Rewrites an adapter in llama.cpp's format. again: only tests the conversion."""
    import os
    import shutil
    import subprocess

    from gguf import GGUFReader
    from huggingface_hub import hf_hub_download, snapshot_download

    volume.reload()
    source = Path("/data/runs") / adapter
    target = source / "adapter.gguf"
    if target.exists() and not again:
        return
    hf_hub_download(base.GGUF_REPO, base.GGUF_FILE)
    r = subprocess.run(
        [sys.executable, "/llama.cpp/convert_lora_to_gguf.py", "--base", snapshot_download(MODEL, local_files_only=True), "--outtype", "f16", "--outfile", "/tmp/adapter.gguf", str(source)],
        capture_output=True, text=True, env=os.environ | {"HF_HUB_OFFLINE": "1"},
    )
    if r.returncode:
        raise RuntimeError(f"converting {adapter} failed:\n{(r.stdout + r.stderr)[-3000:]}")
    if again:
        same = Path("/tmp/adapter.gguf").read_bytes() == target.read_bytes()
        log(run, "convert", f"{adapter}: converted again, {'identical to' if same else 'DIFFERENT from'} the saved one")
    else:
        shutil.copy("/tmp/adapter.gguf", target)
        log(run, "convert", f"{adapter}: {len(GGUFReader(target).tensors)} tensors, {target.stat().st_size / 1e6:.0f} MB")


@app.function(image=server_image, gpu=base.GPU, memory=16 * 1024, timeout=3 * 60 * 60, retries=1, scaledown_window=2)
def work(part: int, run: str, kind: str) -> None:
    """kind "value": the chances of 0, 1 and 2 for the pairs of this part.
    kind "explanation": the text that follows the value, for the top 10 of these pairs."""
    import math
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    volume.reload()
    out, name = Path("/data/runs") / run, f"part{part}"
    path = out / f"{name}_{kind}.json"
    if path.exists():
        return
    job = read_json(out / "job.json")
    adapter = job["adapters"][part]
    prompts = {(x["patient_id"], x["trial_id"]): x for x in job["pairs"]}
    if kind == "value":
        rows = [x for x in job["pairs"] if x["part"] == part]
    else:  # a patient's pairs can be spread over several parts, the top 10 needs all of them
        scored = [r for k in range(len(job["adapters"])) for r in read_json(out / f"part{k}_value.json")]
        rows = [r for r in top10(scored) if prompts[r["patient_id"], r["trial_id"]]["part"] == part]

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
            "--lora", f"/data/runs/{adapter}/adapter.gguf",
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(base.PARALLEL), "--ctx-size", str(base.PARALLEL * base.CONTEXT),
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
    log(run, name, f"{kind}: server ready, {len(rows)} pairs, LoRA {adapter}")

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
        z = [max(found.get(t, lowest), -1e3) for t in digits]  # not listed: at most as likely as the last one
        p = [math.exp(v - max(z)) for v in z]
        return {"p": [v / sum(p) for v in p], "on_digits": sum(math.exp(found[t]) for t in digits if t in found)}

    def text(row):
        digit = str(max(range(3), key=lambda k: row["p"][k]))
        answer = post(tokens(row, '{"value": "' + digit + '", "explanation": "'), n_predict=explain.MAX_TOKENS, stop=['",', '"}', '"\n'])
        return {"value": digit, "explanation": answer["content"].strip(), "closed": answer.get("stop_type") == "word"}

    def ask(row):
        try:
            return (value if kind == "value" else text)(row)
        except Exception as e:  # one bad pair must not stop the run
            if server.poll() is not None:
                raise
            print(f"{row['patient_id']} {row['trial_id']} failed: {type(e).__name__}: {e}", flush=True)
            return None

    t, done, failed = time.time(), [], 0
    with ThreadPoolExecutor(base.PARALLEL) as pool:
        for i, (row, answer) in enumerate(zip(rows, pool.map(ask, rows)), 1):
            if answer:
                done.append({"patient_id": row["patient_id"], "trial_id": row["trial_id"], **answer})
            failed += answer is None
            if i % 250 == 0:
                each = (time.time() - t) / i
                log(run, name, f"{kind}: {i} of {len(rows)} pairs, {failed} failed, {each:.2f} s each, {each * (len(rows) - i) / 60:.0f} min left")
    server.terminate()
    if failed > max(1, len(rows) // 50):
        raise RuntimeError(f"{failed} of {len(rows)} pairs failed")
    save_json(path, done)
    log(run, name, f"{kind}: FINISHED {len(done)} pairs, {failed} failed, {(time.time() - t) / max(1, len(rows)):.2f} s each")


@app.function(image=server_image, cpu=1, timeout=6 * 60 * 60)
def orchestrate(run: str, explanations: bool, test: bool) -> None:
    """Runs all steps. Lives on Modal, so no computer has to stay on."""
    volume.reload()
    job = read_json(Path("/data/runs") / run / "job.json")
    parts = list(range(len(job["adapters"])))
    log(run, "main", f"started, {len(job['pairs'])} pairs")
    try:
        for adapter in sorted(set(job["adapters"])):
            convert.remote(run, adapter, test and adapter == job["adapters"][0])
        for kind in ["value"] + ["explanation"] * explanations:
            for r in work.map(parts, kwargs={"run": run, "kind": kind}, return_exceptions=True):
                if isinstance(r, BaseException):
                    raise r
            volume.reload()
        log(run, "main", "ALL DONE")
    except Exception as e:
        log(run, "main", f"STOPPED, start again to continue: {type(e).__name__}: {str(e)[-1000:]}")
        raise


# --- On this computer ------------------------------------------------------------


def value_first(patients: list, pairs: list, answers: dict) -> list:
    """The finished messages of every pair, so that nothing else has to be uploaded."""
    from types import SimpleNamespace

    out = []
    for x, (system, user) in zip(pairs, build_prompts(SimpleNamespace(patients=patients, pairs=pairs, answers=answers))):
        assert system.count(explain.OLD_SYSTEM) == 1 and user.endswith(explain.OLD_USER)
        out.append({
            "patient_id": x["patient_id"], "trial_id": x["trial_id"], "part": x["part"],
            "system": system.replace(explain.OLD_SYSTEM, explain.VALUE_FIRST),
            "user": user[: -len(explain.OLD_USER)] + "JSON output:",
        })
    return out


def saved_scores() -> dict:
    """The value-first scores of modal_lora_explain.py (the word filter's 75 trials)."""
    files = sorted((ROOT / "results" / f"{LORA_RUN}_explain").glob("fold*_value_first.json"))
    return {(r["patient_id"], r["trial_id"]): r for f in files for r in read_json(f)}


def dev_job(test: bool) -> dict:
    from trialgpt.ranker import FOLDS, Dataset

    d, known = Dataset("embeddings"), saved_scores()
    key = lambda x: (x["patient_id"], x["trial_id"])
    folds, pairs = 2 if test else FOLDS, []
    for fold in range(folds):
        mine = [x | {"part": fold} for x in d.pairs if x["fold"] == fold]
        old = [x for x in mine if key(x) in known]
        if test:
            pairs += old[:: len(old) // 12][:12]
        else:
            pairs += [x for x in mine if key(x) not in known] + old[:: len(old) // 10][:10]
    return {"adapters": [f"{LORA_RUN}/fold{k}_adapter" for k in range(folds)], "pairs": value_first(d.patients, pairs, d.answers)}


def final_job() -> dict:
    runs = modal.Volume.from_name("trialgpt-runs")
    read = lambda v, path: b"".join(v.read_file(path)).decode("utf-8")
    for v, folder, command in ((volume, f"runs/{FINAL_LORA}", "modal_lora.py status --final"), (runs, ANSWERS, "modal_final_test.py status")):
        try:
            last = read(v, f"{folder}/main.log").strip().splitlines()[-1]
        except (modal.exception.NotFoundError, FileNotFoundError):
            last = "not started"
        if "ALL DONE" not in last:
            sys.exit(f"Not finished yet: {last}\nSee: python {command}")
    patients = json.loads(read(runs, f"{ANSWERS}/patients.json"))
    missing = json.loads(read(runs, f"{ANSWERS}/missing.json"))
    if len(missing) > 40:  # about 1%
        sys.exit(f"{len(missing)} pairs have no criterion answers. Run first: python modal_final_test.py start --final-test")
    answers = {(a["patient_id"], a["trial_id"]): a for a in map(json.loads, read(runs, f"{ANSWERS}/predictions.jsonl").splitlines())}
    print(f"{len(answers)} pairs with criterion answers, {len(missing)} without (they are ranked after the others)")
    pairs = [{"patient_id": p, "trial_id": t, "part": i % FINAL_GPUS} for i, (p, t) in enumerate(answers)]
    return {"adapters": [f"{FINAL_LORA}/final_adapter"] * FINAL_GPUS, "pairs": value_first(patients, pairs, answers)}


def rank(order: dict, scores: dict, top: int) -> dict:
    """The same rule as Dataset.rank(): scored trials first (ties: filter order), then
    those without a score, then the trials the filter left out."""
    return {
        pid: sorted(ids[:top], key=lambda t: -scores.get((pid, t), float("-inf"))) + ids[top:]
        for pid, ids in order.items()
    }


def evaluate(mode: str, folder: Path) -> None:
    import numpy as np

    from trialgpt.evaluation import evaluate_patient, mean_metrics

    rows = {(r["patient_id"], r["trial_id"]): r for f in sorted(folder.glob("part*_value.json")) for r in read_json(f)}
    print(f"{len(rows)} pairs scored, {np.mean([r['on_digits'] for r in rows.values()]):.1%} of the probability on 0/1/2")
    if mode != "final-test":
        known = saved_scores()
        both = [k for k in rows if k in known]
        a, b = (np.array([s[k]["p"] for k in both]) for s in (rows, known))
        print(f"{len(both)} pairs with a known score: same label {np.mean(a.argmax(1) == b.argmax(1)):.1%}, largest difference in a chance {np.abs(a - b).max():.3f}")
    if mode == "test":
        for r in [r for f in sorted(folder.glob("part*_explanation.json")) for r in read_json(f)][:2]:
            print(f"\n{r['patient_id']} {r['trial_id']}, value {r['value']}: {r['explanation']}")
        return
    if mode == "dev":
        from trialgpt.ranker import TOP, Dataset

        d = Dataset("embeddings")
        rows = known | rows
        absent = [x for x in d.pairs if (x["patient_id"], x["trial_id"]) not in rows]
        print(f"{len(absent)} pairs without a score")
        order, labels, top, title = d.order, d.labels, TOP, "TREC 2021, 5-fold"
    else:
        from trialgpt.data import TEST_COHORT, load_labels

        source = ROOT / "results" / ANSWERS
        order, top = read_json(source / "order.json"), read_json(source / "config.json")["top"]
        labels, title = load_labels(TEST_COHORT), "TREC 2022, final test"
    ranking = rank(order, {k: expected(r) for k, r in rows.items()}, top)
    per = {pid: evaluate_patient(r, labels[pid]) for pid, r in ranking.items()}
    m, x = mean_metrics(list(per.values())), np.array([r["NDCG@10"] for r in per.values()])
    table = (
        "| Final system | patients | NDCG@10 | standard error | P@10 (label 2) | P@10 (1 or 2) |\n|---|---:|---:|---:|---:|---:|\n"
        f"| {title} | {len(x)} | {m['NDCG@10']:.3f} | {x.std(ddof=1) / len(x) ** 0.5:.3f} | {m['P@10 (label 2)']:.3f} | {m['P@10 (label 1 or 2)']:.3f} |"
    )
    (folder / "summary.md").write_text(table + "\n", encoding="utf-8")
    (folder / "rankings.json").write_text(json.dumps(ranking, indent=1), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    print(table)


def main():
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--test", dest="mode", action="store_const", const="test", help="24 pairs with a known score")
    which.add_argument("--dev", dest="mode", action="store_const", const="dev", help="the final setup on TREC 2021")
    which.add_argument("--final-test", dest="mode", action="store_const", const="final-test", help="TREC 2022, once")
    args = ap.parse_args()
    run = RUNS[args.mode]
    cli, env = [sys.executable, "-m", "modal"], os.environ | {"PYTHONUTF8": "1"}
    get = lambda name, path: subprocess.run([*cli, "volume", "get", "--force", name, path, str(ROOT / "results")], env=env, check=True)

    if args.command == "start":
        job = final_job() if args.mode == "final-test" else dev_job(args.mode == "test")
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(json.dumps(job, ensure_ascii=False).encode()), f"runs/{run}/job.json")
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn(run, args.mode != "dev", args.mode == "test")
        print(f"\nStarted {run} in workspace {WORKSPACE}: {len(job['pairs'])} pairs. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif args.command == "status":
        for path in sorted(e.path for e in volume.listdir(f"runs/{run}") if e.path.endswith(".log")):
            print("\n".join(b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()[-2:]))
    else:
        last = b"".join(volume.read_file(f"runs/{run}/main.log")).decode("utf-8").strip().splitlines()[-1]
        if "ALL DONE" not in last:
            sys.exit(f"Not finished yet: {last}")
        get("trialgpt-lora", f"runs/{run}")
        if args.mode == "final-test":
            get("trialgpt-runs", ANSWERS)
        evaluate(args.mode, ROOT / "results" / run)


if __name__ == "__main__":
    main()
