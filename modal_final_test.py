#!/usr/bin/env python3
"""The final test (TREC 2022) on Modal: everything before the LoRA score.

    python modal_final_test.py start --test        # dry run: 3 patients of TREC 2021, 6 trials each
    python modal_final_test.py start --final-test  # once, with the finished system
    python modal_final_test.py status [--test]
    python modal_final_test.py fetch [--test]      # into results/<run>/

The computer can be turned off after starting. The steps:
  1. MedGemma lists each patient's conditions (one call, trialgpt/prefilter.py).
  2. The embedding filter orders the trials and picks the best 75 per patient.
  3. MedGemma checks every criterion of those trials (two calls, prompts/trialgpt.toml).
TrialGPT's third call (the scores R and E) is left out: the LoRA does not read it.
The LoRA (modal_lora.py --final) needs the answers of step 3, so it runs afterwards.

Uploaded are the notes and the trials in shuffled order, never the labels. Everything is
saved in the Modal volume "trialgpt-runs", and starting again continues a stopped run.

What it can cost: at most 4 GPUs at about $1.10 per hour, each for at most 5 hours.
Development only: the final system must run without cloud services.
"""

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

if "MODAL_TASK_ID" not in os.environ:  # on this computer, not inside Modal
    os.environ["MODAL_PROFILE"] = "david-okwieka"

import modal

HF_MODEL = "unsloth/medgemma-2-26B-A4B-it-GGUF:UD-Q4_K_XL"
MODEL = "medgemma-2-26b-a4b-q4"
GPU = "A10G"  # 24 GB, the limit of the challenge
PARALLEL, CTX_PER_REQUEST = 8, 8192  # as in all runs so far
GPUS = 4
MAX_HOURS = 5
TOP = 75
APP = "trialgpt-final-test"
RUN = "trec_2022_medgemma-26b_final"
TEST_RUN = "final_test_dry_run"
URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent


def with_repo(image):
    image = image.run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab")
    image = image.env({"LLAMA_CACHE": "/cache", "HF_HOME": "/cache/hf", "PYTHONPATH": "/repo"})
    if modal.is_local():
        image = image.add_local_dir(ROOT / "trialgpt", "/repo/trialgpt", ignore=["**/__pycache__/**"])
        image = image.add_local_dir(ROOT / "prompts", "/repo/prompts")
        image = image.add_local_file(ROOT / "prefilter" / "embed.py", "/repo/prefilter/embed.py")
    return image


server_image = with_repo(
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda-b13209", add_python="3.12")
    .entrypoint([])
    .pip_install("openai>=1.50", "ollama>=0.4", "nltk>=3.9")
)
filter_image = with_repo(
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.27.1", "numpy", "tqdm", "nltk>=3.9")
)
weights = modal.Volume.from_name("trialgpt-gguf-cache", create_if_missing=True)
runs = modal.Volume.from_name("trialgpt-runs", create_if_missing=True)
app = modal.App(APP, volumes={"/cache": weights, "/runs": runs})


def save_json(path: Path, data) -> None:
    """Never leaves a half-written file behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(run: str, name: str, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {name}: {text}"
    print(line, flush=True)
    with (Path("/runs") / run / f"{name}.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    runs.commit()


def load_answers(folder: Path) -> dict:
    answers = {}
    for path in sorted(folder.glob("answers_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                a = json.loads(line)
            except json.JSONDecodeError:  # half-written line of a stopped run
                continue
            answers[a["patient_id"], a["trial_id"]] = a
    return answers


def start_server():
    import subprocess
    import urllib.request

    server = subprocess.Popen(
        [
            "/app/llama-server", "-hf", HF_MODEL, "--no-mmproj", "--alias", MODEL,
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL), "--ctx-size", str(PARALLEL * CTX_PER_REQUEST), "--jinja",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 30 * 60
    while True:  # until the weights are loaded
        if server.poll() is not None:
            raise RuntimeError(f"the model server stopped with code {server.returncode}")
        if time.time() > deadline:
            server.kill()
            raise RuntimeError("the model server did not start")
        try:
            if urllib.request.urlopen(f"{URL}/health", timeout=5).status == 200:
                return server
        except OSError:
            pass
        time.sleep(3)


@app.function(image=server_image, gpu=GPU, timeout=60 * 60, retries=1, scaledown_window=2)
def conditions(run: str) -> None:
    """Step 1."""
    from concurrent.futures import ThreadPoolExecutor

    from trialgpt.llm import LLM
    from trialgpt.prefilter import list_conditions

    runs.reload()
    folder = Path("/runs") / run
    if (folder / "conditions.json").exists():
        return
    patients = read_json(folder / "patients.json")
    server = start_server()
    try:
        weights.commit()
        log(run, "conditions", f"model loaded, {len(patients)} patients")
        llm = LLM(MODEL, f"{URL}/v1")

        def one(p):
            try:
                return list_conditions(llm, p["patient"])
            except Exception as e:  # the note's own words still give an order
                print(f"{p['patient_id']}: {type(e).__name__}: {e}", flush=True)
                return None

        with ThreadPoolExecutor(PARALLEL) as pool:
            found = dict(zip([p["patient_id"] for p in patients], pool.map(one, patients)))
        if server.poll() is not None:
            raise RuntimeError("the model server stopped")
        missing = [pid for pid, c in found.items() if c is None]
        save_json(folder / "conditions.json", {pid: c or [] for pid, c in found.items()})
        log(run, "conditions", f"FINISHED, {len(missing)} patients without conditions {missing or ''}")
    finally:
        server.kill()


@app.function(image=filter_image, cpu=8, memory=8 * 1024, timeout=60 * 60, retries=1)
def choose(run: str) -> None:
    """Step 2. The same vectors as prefilter/embed_short.py."""
    import numpy as np

    from prefilter.embed import encode
    from trialgpt.prefilter import EmbeddingPrefilter

    runs.reload()
    folder = Path("/runs") / run
    if (folder / "order.json").exists():
        return
    patients, listed = read_json(folder / "patients.json"), read_json(folder / "conditions.json")
    texts = {c for cs in listed.values() for c in cs}
    for p in patients:
        for t in p["trials"]:
            texts |= {t["brief_title"], *t["diseases_list"]}
    texts = sorted(texts)
    vectors = encode("ncbi/MedCPT-Query-Encoder", texts, 64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors.astype(np.float16).astype(np.float32)
    sorter = EmbeddingPrefilter(patients, dict(zip(texts, vectors)))
    order = {p["patient_id"]: [t["NCTID"] for t in sorter.order(p, listed[p["patient_id"]])] for p in patients}
    save_json(folder / "order.json", order)
    log(run, "filter", f"FINISHED, {len(texts)} texts, {sum(map(len, order.values()))} trials of {len(order)} patients in order")


@app.function(image=server_image, gpu=GPU, max_containers=GPUS, timeout=(MAX_HOURS + 1) * 60 * 60, retries=2, scaledown_window=2)
def check(share: int, run: str, pairs: list) -> None:
    """Step 3 for one GPU's share of the pairs."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from trialgpt.llm import LLM
    from trialgpt.matching import match, number_sentences
    from trialgpt.prompts import Prompts

    runs.reload()
    folder, name = Path("/runs") / run, f"gpu{share + 1}"
    out, done = folder / f"answers_{share}.jsonl", load_answers(folder)
    todo = [tuple(p) for p in pairs if tuple(p) not in done]
    if not todo:
        return
    clock = folder / f"began_{share}.txt"  # a restarted GPU keeps its first start time
    if not clock.exists():
        clock.write_text(str(time.time()))
        runs.commit()
    deadline = float(clock.read_text()) + MAX_HOURS * 3600
    patients = {p["patient_id"]: p for p in read_json(folder / "patients.json")}
    trials = {(pid, t["NCTID"]): t for pid, p in patients.items() for t in p["trials"]}
    notes = {pid: number_sentences(p["patient"]) for pid, p in patients.items()}
    prompts = Prompts()
    server = start_server()
    try:
        log(run, name, f"model loaded, {len(todo)} pairs")
        llm = LLM(MODEL, f"{URL}/v1")

        def one(pair):
            if time.time() > deadline:
                return None
            started = time.time()
            matching = match(llm, prompts, notes[pair[0]], trials[pair])
            return {"patient_id": pair[0], "trial_id": pair[1], "matching": matching, "seconds": round(time.time() - started, 1)}

        began = saved = time.time()
        finished = failed = 0
        with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
            if out.stat().st_size:
                f.write("\n")  # a stopped run can leave a half-written last line
            jobs = {pool.submit(one, pair): pair for pair in todo}
            for future in as_completed(jobs):
                try:
                    answer = future.result()
                    if answer:
                        f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                        finished += 1
                except Exception as e:  # one bad answer must not stop the run
                    if server.poll() is not None:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise RuntimeError("the model server stopped") from e
                    failed += 1
                    print(f"{' '.join(jobs[future])} failed: {type(e).__name__}: {e}", flush=True)
                if time.time() - saved > 120:
                    f.flush()
                    each = (time.time() - began) / max(1, finished)
                    log(run, name, f"{finished} of {len(todo)} pairs, {failed} failed, {each:.1f} s each, {each * (len(todo) - finished - failed) / 60:.0f} min left")
                    saved = time.time()
        late = " (stopped by the time limit)" if time.time() > deadline else ""
        log(run, name, f"FINISHED{late}: {finished} of {len(todo)} pairs, {failed} failed, {(time.time() - began) / max(1, finished):.1f} s each")
    finally:
        server.kill()
        runs.commit()


@app.function(image=server_image, cpu=1, timeout=12 * 60 * 60)
def orchestrate(run: str, top: int) -> None:
    """Runs all steps. Lives on Modal, so no computer has to stay on."""
    runs.reload()
    folder = Path("/runs") / run
    log(run, "main", "started")
    try:
        conditions.remote(run)
        choose.remote(run)
        runs.reload()
        order = read_json(folder / "order.json")
        trials = {t["NCTID"]: t for p in read_json(folder / "patients.json") for t in p["trials"]}
        size = lambda pair: -len(trials[pair[1]]["inclusion_criteria"] + trials[pair[1]]["exclusion_criteria"])
        # Long trials first and spread out, so that all GPUs end at about the same time.
        pairs = sorted(((pid, t) for pid, ids in order.items() for t in ids[:top]), key=size)
        log(run, "main", f"{len(pairs)} pairs to check")
        shares = min(GPUS, len(pairs))
        for k, r in enumerate(check.map(range(shares), [run] * shares, [pairs[i::shares] for i in range(shares)], return_exceptions=True)):
            if isinstance(r, BaseException):
                log(run, "main", f"GPU {k + 1} crashed: {type(r).__name__}: {str(r)[:500]}")
        runs.reload()
        answers = load_answers(folder)
        missing = [pair for pair in pairs if pair not in answers]
        tmp = folder / "predictions.tmp"
        tmp.write_text("".join(json.dumps(answers[pair], ensure_ascii=False) + "\n" for pair in pairs if pair in answers), encoding="utf-8")
        tmp.replace(folder / "predictions.jsonl")
        save_json(folder / "missing.json", missing)
        log(run, "main", f"ALL DONE, ready for the LoRA: {len(pairs) - len(missing)} of {len(pairs)} pairs checked")
    except Exception as e:
        log(run, "main", f"STOPPED, start again to continue: {type(e).__name__}: {str(e)[:500]}")
        raise


def settings(cohort: str, top: int) -> dict:
    """What the run depends on, saved next to the answers."""
    from trialgpt import matching, prefilter
    from trialgpt.prompts import Prompts

    code = lambda m: hashlib.sha256(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    return {
        "cohort": cohort, "model": HF_MODEL, "top": top, "filter": "embeddings",
        "conditions_prompt": prefilter.SYSTEM, "max_conditions": prefilter.MAX_CONDITIONS,
        "filter_code": code(prefilter), "prompt": "trialgpt", "prompt_text": Prompts().fingerprint(), "matching_code": code(matching),
    }


def main():
    import argparse
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--test", action="store_true", help="dry run on 3 patients of TREC 2021")
    ap.add_argument("--final-test", action="store_true", help="required to start the final test")
    args = ap.parse_args()
    run = TEST_RUN if args.test else RUN
    cli, env = [sys.executable, "-m", "modal"], os.environ | {"PYTHONUTF8": "1"}

    if args.command == "start":
        from trialgpt.data import TEST_COHORT, load_cohort

        if args.test == args.final_test:
            ap.error(f"choose --test, or --final-test to run {TEST_COHORT} once, with the finished system")
        cohort, top = ("trec_2021", 6) if args.test else (TEST_COHORT, TOP)
        patients = load_cohort(cohort, 3 if args.test else None)
        config = settings(cohort, top)
        try:
            saved = json.loads(b"".join(runs.read_file(f"{run}/config.json")))
        except (modal.exception.NotFoundError, FileNotFoundError):
            saved = None
        if saved and saved != config:
            sys.exit(f"{run} was started with a different {' and '.join(k for k in config if saved.get(k) != config[k])}.")
        if not saved:
            with runs.batch_upload() as batch:
                batch.put_file(io.BytesIO(json.dumps(patients, ensure_ascii=False).encode()), f"{run}/patients.json")
                batch.put_file(io.BytesIO(json.dumps(config, indent=1).encode()), f"{run}/config.json")
        subprocess.run([*cli, "deploy", str(Path(__file__).resolve())], env=env, check=True)
        call = modal.Function.from_name(APP, "orchestrate").spawn(run, top)
        print(f"\nStarted {run}: {len(patients)} patients, {sum(min(top, len(p['trials'])) for p in patients)} pairs. You can turn this computer off.\n{call.get_dashboard_url()}")
    elif args.command == "status":
        for path in sorted(e.path for e in runs.listdir(run) if e.path.endswith(".log")):
            print("\n".join(b"".join(runs.read_file(path)).decode("utf-8").strip().splitlines()[-2:]))
    else:
        subprocess.run([*cli, "volume", "get", "--force", "trialgpt-runs", run, str(ROOT / "results")], env=env, check=True)
        print(f"Saved in {ROOT / 'results' / run}")


if __name__ == "__main__":
    main()
