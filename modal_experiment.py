#!/usr/bin/env python3
"""Runs an experiment completely on Modal: the computer can be closed after starting it.

    python modal_experiment.py start --name <run> --prefilter 75 --chunk 10
    python modal_experiment.py status --name <run>
    python modal_experiment.py fetch --name <run>     # download the answers and score them
    python modal_experiment.py stop --name <run>

Each GPU runs the model and works through its own share of the patient-trial pairs.
Answers are saved in the Modal volume "trialgpt-runs" about once a minute. Running the
same start command again continues a stopped run, with only the missing pairs.

What it can cost: a GPU shuts down as soon as its share is done, nothing is kept waiting,
and --max-hours after it began every GPU stops by itself, finished or not. At most 4 GPUs
(GPUS below) run at the same time, at about $1.10 per GPU and hour. Runs started while
they are busy wait in a queue, which costs nothing.

--reuse <run> copies the answers of a finished run, except for the trials the experiment
can change: --only long-lists (for --chunk) or --only list-intros (for a prompt about lists).

Development only: the final system must run without cloud services.
"""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

HF_MODEL = "unsloth/medgemma-2-26B-A4B-it-GGUF:UD-Q4_K_XL"
MODEL = "medgemma-2-26b-a4b-q4"
GPU = "A10G"  # 24 GB, the limit of the challenge
PARALLEL = 8  # pairs one GPU works on at the same time
CTX_PER_REQUEST = 8192
GPUS = 4  # at most, for all runs together
MAX_HOURS = 8  # upper limit for --max-hours
APP = "trialgpt-experiment"
URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda-b13209", add_python="3.12")
    .entrypoint([])
    .pip_install("openai>=1.50", "ollama>=0.4", "nltk>=3.9", "tqdm>=4.66")
    .run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab")
    .env({"LLAMA_CACHE": "/cache", "PYTHONPATH": "/repo"})
)
if modal.is_local():
    image = image.add_local_dir(ROOT / "trialgpt", "/repo/trialgpt", ignore=["**/__pycache__/**"])
    image = image.add_local_dir(ROOT / "prompts", "/repo/prompts")
    image = image.add_local_file(ROOT / "models.toml", "/repo/models.toml")
    image = image.add_local_file(ROOT / "run_experiment.py", "/repo/run_experiment.py")
    for cohort in ("sigir", "trec_2021"):  # never the final test
        image = image.add_local_dir(ROOT / "dataset" / cohort, f"/repo/dataset/{cohort}")

weights = modal.Volume.from_name("trialgpt-gguf-cache", create_if_missing=True)
runs = modal.Volume.from_name("trialgpt-runs", create_if_missing=True)
app = modal.App(APP)


@app.function(
    image=image,
    gpu=GPU,
    max_containers=GPUS,
    volumes={"/cache": weights, "/runs": runs},
    timeout=(MAX_HOURS + 1) * 60 * 60,
    scaledown_window=2,  # do not wait for more work
    retries=modal.Retries(max_retries=2, initial_delay=10.0),  # continues where it stopped
)
def work(name: str, job_id: str, share: int) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from run_experiment import load_predictions, predict
    from trialgpt.data import load_cohort
    from trialgpt.llm import LLM
    from trialgpt.prompts import Prompts

    runs.reload()  # a container that did another run before does not see newer files yet
    folder = Path("/runs") / name
    job = json.loads((folder / f"job_{job_id}.json").read_text(encoding="utf-8"))
    out = folder / f"answers_{job_id}_{share}.jsonl"
    log_file = folder / f"log_{job_id}_{share}.txt"
    done = load_predictions(out)
    todo = [tuple(p) for p in job["shares"][share] if tuple(p) not in done]
    clock = folder / f"began_{job_id}_{share}.txt"  # a restarted GPU keeps its first start time
    if not clock.exists():
        clock.write_text(str(time.time()))
        runs.commit()
    deadline = float(clock.read_text()) + job["max_hours"] * 3600

    def log(text):
        line = f"{time.strftime('%H:%M:%S')} GPU {share + 1}: {text}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        runs.commit()

    if not todo or time.time() > deadline:
        log(f"nothing to do, {len(todo)} pairs left")
        return {"done": len(done), "failed": 0}

    patients = {p["patient_id"]: p for p in load_cohort(job["cohort"])}
    trials = {(i, t["NCTID"]): t for i, p in patients.items() for t in p["trials"]}
    prompts = Prompts(job["prompt"])
    server = subprocess.Popen(
        [
            "/app/llama-server", "-hf", HF_MODEL, "--no-mmproj", "--alias", MODEL,
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL), "--ctx-size", str(PARALLEL * CTX_PER_REQUEST), "--jinja",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    failed = []
    try:
        import urllib.request

        while True:  # until the weights are loaded
            if server.poll() is not None:
                raise RuntimeError(f"the model server stopped with code {server.returncode}")
            if time.time() > deadline:
                log("stopped by --max-hours while loading the model")
                return {"done": len(done), "failed": 0}
            try:
                if urllib.request.urlopen(f"{URL}/health", timeout=5).status == 200:
                    break
            except OSError:
                pass
            time.sleep(3)
        weights.commit()
        log(f"model loaded, {len(todo)} pairs to do")

        llm = LLM(MODEL, f"{URL}/v1")

        def one(pair):
            if time.time() > deadline:
                return None
            return predict(llm, prompts, patients[pair[0]], trials[pair], job["chunk"])

        saved = time.time()
        with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(PARALLEL) as pool:
            jobs = {pool.submit(one, pair): pair for pair in todo}
            for i, future in enumerate(as_completed(jobs), 1):
                try:
                    answer = future.result()
                    if answer:
                        f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                        done[jobs[future]] = answer
                except Exception as e:  # one bad answer must not stop the run
                    if server.poll() is not None:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise RuntimeError("the model server stopped") from e
                    failed.append(jobs[future])
                    print(f"{' '.join(jobs[future])} failed: {type(e).__name__}: {e}", flush=True)
                if time.time() - saved > 60:
                    f.flush()
                    log(f"{i} of {len(todo)} pairs, {len(failed)} failed")
                    saved = time.time()
        late = " (stopped by --max-hours)" if time.time() > deadline else ""
        log(f"FINISHED{late}: {len(done)} of {len(job['shares'][share])} pairs, {len(failed)} failed")
    finally:
        server.kill()
        runs.commit()
    return {"done": len(done), "failed": len(failed)}


def volume_files(name: str) -> list:
    try:
        return sorted(e.path for e in runs.listdir(name))
    except (modal.exception.NotFoundError, FileNotFoundError):
        return []


def read(path: str) -> str:
    return b"".join(runs.read_file(path)).decode("utf-8")


def saved_answers(name: str) -> dict:
    answers = {}
    for path in volume_files(name):
        if Path(path).name.startswith("answers_"):
            for line in read(path).splitlines():
                try:
                    a = json.loads(line)
                except json.JSONDecodeError:  # half-written line of a stopped run
                    continue
                answers[a["patient_id"], a["trial_id"]] = a
    return answers


def running(name: str, errors=None) -> list:
    """The GPU shares that have not ended yet, as (share, call). Adds crashes to errors."""
    out = []
    for path in volume_files(name):
        if Path(path).name.startswith("calls_"):
            for share, call_id in enumerate(json.loads(read(path))):
                call = modal.FunctionCall.from_id(call_id)
                try:
                    call.get(timeout=0)
                except (modal.exception.TimeoutError, TimeoutError):
                    out.append((share, call))
                except modal.exception.InputCancellation:  # stop
                    pass
                except Exception as e:
                    if errors is not None:
                        errors.append(f"GPU {share + 1} CRASHED: {type(e).__name__}: {e}")
    return out


def reuse(args, patients: list, folder: Path) -> dict:
    """The answers of a finished run for all trials this experiment cannot change."""
    from run_experiment import load_predictions
    from trialgpt.chunked import has_long_list
    from trialgpt.matching import split_criteria

    def changes(trial):
        if args.only == "long-lists":
            return has_long_list(trial, args.chunk)
        return any(c.endswith(":") for k in ("inclusion", "exclusion") for c in split_criteria(trial[f"{k}_criteria"]))

    source = ROOT / "results" / Path(args.reuse).name
    if not (source / "config.json").exists():
        sys.exit(f"No run in {source}")
    old, new = (json.loads((f / "config.json").read_text(encoding="utf-8")) for f in (source, folder))
    may_differ = {"prefilter", "filter"} | ({"chunk", "chunk_code"} if args.only == "long-lists" else {"prompt", "prompt_text"})
    differ = [k for k in old | new if old.get(k) != new.get(k) and k not in may_differ]
    if differ:
        sys.exit(f"Cannot reuse {args.reuse}: it has a different {' and '.join(differ)}.")
    answers = load_predictions(source / "predictions.jsonl")
    kept = {}
    for p in patients:
        for t in p["trials"]:
            pair = (p["patient_id"], t["NCTID"])
            if pair in answers and not changes(t):
                kept[pair] = answers[pair]
    path = folder / "predictions.jsonl"
    here = load_predictions(path)
    path.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in (kept | here).values()), encoding="utf-8")
    note = {"run": source.name, "only": args.only, "reused_pairs": len(kept)}
    (folder / "reused.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(f"{len(kept)} answers reused from {source.name}")
    return kept


def start(args):
    import random

    from run_experiment import check_config, ensure_nltk_data, load_predictions, prefilter
    from trialgpt.data import load_cohort
    from trialgpt.prompts import Prompts

    if running(args.name):
        sys.exit(f"{args.name} is still running. Use status or stop.")
    ensure_nltk_data()
    prompts = Prompts(args.prompt)
    folder = ROOT / "results" / args.name
    check_config(folder, args, prompts)
    patients = load_cohort(args.cohort, args.patients, None, 0)
    if args.prefilter:
        conditions = folder / "conditions.json"
        if not conditions.exists():
            shared = ROOT / "results" / f"{args.cohort}_medgemma-26b_conditions.json"
            if not shared.exists():
                sys.exit(f"The prefilter needs the patients' conditions first: {shared} is missing.")
            conditions.write_text(shared.read_text(encoding="utf-8"), encoding="utf-8")
        known = json.loads(conditions.read_text(encoding="utf-8"))
        missing = [p["patient_id"] for p in patients if p["patient_id"] not in known]
        if missing:
            sys.exit(f"{conditions} has no conditions for {', '.join(missing)}.")
        ordered = prefilter(args, patients, conditions)
        patients = [p | {"trials": ordered[p["patient_id"]][: args.prefilter]} for p in patients]
    done = saved_answers(args.name) | load_predictions(folder / "predictions.jsonl")
    if args.reuse:
        done = reuse(args, patients, folder) | done
    todo = [(p["patient_id"], t["NCTID"]) for p in patients for t in p["trials"]]
    todo = [pair for pair in todo if pair not in done]
    if args.limit:
        todo = random.Random(0).sample(todo, min(args.limit, len(todo)))
    if not todo:
        sys.exit("Nothing left to do. Use fetch to score the run.")
    if args.dry_run:
        sys.exit(f"{len(todo)} pairs would run.")
    random.Random(0).shuffle(todo)  # so that all shares take about the same time
    n = min(args.gpus, len(todo))
    job = {
        "cohort": args.cohort, "prompt": args.prompt, "chunk": args.chunk,
        "max_hours": args.max_hours,
        "shares": [todo[i::n] for i in range(n)],
    }
    if not args.no_deploy:
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True,
                       env=os.environ | {"PYTHONUTF8": "1"})
    job_id = uuid.uuid4().hex[:8]
    upload(f"{args.name}/job_{job_id}.json", job)
    function = modal.Function.from_name(APP, "work")
    calls = []
    try:
        for share in range(n):
            calls.append(function.spawn(args.name, job_id, share))
        upload(f"{args.name}/calls_{job_id}.json", [c.object_id for c in calls])
    except BaseException:  # never leave GPUs running that nobody knows about
        for call in calls:
            call.cancel(terminate_containers=True)
        raise
    print(f"\nStarted {len(todo)} pairs on {n} GPUs. You can close this computer now.")
    print(f"Every GPU stops by itself {args.max_hours:g} hours after it began, at the latest.")
    print(f"Progress: python modal_experiment.py status --name {args.name}")


def upload(path: str, data) -> None:
    import io

    with runs.batch_upload() as batch:
        batch.put_file(io.BytesIO(json.dumps(data).encode()), path)


def status(args):
    files = [p for p in volume_files(args.name) if Path(p).name.startswith("log_")]
    for path in files:
        print(read(path).strip().splitlines()[-1])
    errors = []
    left = running(args.name, errors)
    print("\n".join(errors + [""]) if errors else "", end="")
    print(f"{len(left)} GPU shares still running." if left else "Nothing is running: no more costs for this run.")


def stop(args):
    for _, call in running(args.name):
        call.cancel(terminate_containers=True)
    print("Stopped. The saved answers are kept: start continues, fetch downloads.")


def fetch(args):
    folder = ROOT / "results" / args.name
    if not (folder / "config.json").exists():
        sys.exit(f"No run in {folder}")
    if running(args.name):
        print("Still running: this is only what is finished so far.")
    from run_experiment import load_predictions

    path = folder / "predictions.jsonl"
    answers = load_predictions(path) | saved_answers(args.name)
    path.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers.values()), encoding="utf-8")
    print(f"{len(answers)} answers in {path}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    command = [sys.executable, str(ROOT / "run_experiment.py"), "--score-only", "--name", args.name,
               "--cohort", config["cohort"], "--model", config["model"], "--prompt", config["prompt"]]
    for option in ("prefilter", "chunk"):
        if config.get(option):
            command += [f"--{option}", str(config[option])]
    if config.get("prefilter"):
        command += ["--filter", config.get("filter", "words")]  # older runs have no such entry
    if args.patients:
        command += ["--patients", str(args.patients)]
    subprocess.run(command, check=True)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "stop", "fetch"])
    ap.add_argument("--name", required=True, help="folder name in results/")
    ap.add_argument("--cohort", choices=["sigir", "trec_2021"], default="trec_2021")
    ap.add_argument("--prompt", default="trialgpt", help="prompt version, a file in prompts/")
    ap.add_argument("--prefilter", type=int, metavar="N")
    ap.add_argument("--filter", choices=["embeddings", "words"], help="with --prefilter, see run_experiment.py (default: embeddings)")
    ap.add_argument("--chunk", type=int, metavar="N")
    ap.add_argument("--patients", type=int, help="random subset of patients (give it to fetch too)")
    ap.add_argument("--limit", type=int, help="only this many pairs, to try it out")
    ap.add_argument("--reuse", metavar="RUN", help="copy the answers this experiment cannot change from a finished run")
    ap.add_argument("--only", choices=["long-lists", "list-intros"], help="with --reuse: the trials to run")
    ap.add_argument("--dry-run", action="store_true", help="only show how many pairs would run")
    ap.add_argument("--no-deploy", action="store_true", help="use the code that is already on Modal")
    ap.add_argument("--gpus", type=int, default=GPUS)
    ap.add_argument("--max-hours", type=float, default=5)
    args = ap.parse_args()
    for option in ("prefilter", "chunk", "patients", "limit", "gpus"):
        if getattr(args, option) is not None and getattr(args, option) < 1:
            ap.error(f"--{option} must be at least 1")
    if not 0 < args.max_hours <= MAX_HOURS:
        ap.error(f"--max-hours must be at most {MAX_HOURS}")
    if args.filter and not args.prefilter:
        ap.error("--filter needs --prefilter")
    if args.prefilter:
        args.filter = args.filter or "embeddings"
    if bool(args.reuse) != bool(args.only):
        ap.error("--reuse and --only belong together")
    if args.only == "long-lists" and not args.chunk:
        ap.error("--only long-lists needs --chunk")
    if args.gpus > GPUS:
        ap.error(f"--gpus must be at most {GPUS}")
    if Path(args.name).name != args.name:
        ap.error("--name must be a plain folder name")
    args.model = MODEL
    {"start": start, "status": status, "stop": stop, "fetch": fetch}[args.command](args)


if __name__ == "__main__":
    main()
