#!/usr/bin/env python3
"""Two more runs of the finished system, completely on Modal.

    python modal_more_runs.py start --test   # a few pairs of both runs, about 15 min
    python modal_more_runs.py start          # both runs; the computer can be turned off
    python modal_more_runs.py status [--test]
    python modal_more_runs.py fetch          # download, rank and evaluate

sigir       The final system on SIGIR: conditions, embedding filter (best 75), criteria, LoRA.
trec_2022   The 8,932 trials the filter left out of the final test, so that the cutoff can be
            varied: best 75, 100, 125, 150 and all. The 3,750 finished pairs are reused.

Every step calls the code of modal_final_test.py and modal_final_score.py. Explanations are
not written. Both runs work at the same time, and starting again continues a stopped run.

The TREC 2022 cutoffs are an analysis after the final test. Don't choose the cutoff of the
system with them: the labels of the final test must not be used for that.

Uploaded are notes and trials in shuffled order, never the labels. At most 9 GPUs at about
$1.10 per hour. Development only: the final system must run without cloud services.
"""

import io
import json
import sys
from pathlib import Path

import modal_final_test as ft  # first: it chooses the Modal workspace
import modal

import modal_final_score as fs

APP = "trialgpt-more-runs"
ADAPTER = f"{fs.FINAL_LORA}/final_adapter"
RUNS = {"sigir": "sigir_medgemma-26b_final", "trec_2022": "trec_2022_medgemma-26b_final_all"}
CHECK_GPUS = {"sigir": 2, "trec_2022": 7}  # so that both take about 1.5 hours
LORA_GPUS = {"sigir": 1, "trec_2022": 4}
CUTOFFS = [75, 100, 125, 150, None]  # None: all trials
KNOWN = 40  # finished pairs that get a second LoRA score, as a check
ROOT = Path(__file__).resolve().parent

SOURCES = ("modal_final_test", "modal_final_score", "modal_lora", "modal_lora_4bit", "modal_lora_explain")
check_image = ft.server_image.add_local_python_source(*SOURCES)
filter_image = ft.filter_image.add_local_python_source(*SOURCES)
lora_image = fs.server_image.add_local_python_source("modal_final_test", "modal_final_score")
app = modal.App(APP)
ANSWER_VOLUMES = {"/cache": ft.weights, "/runs": ft.runs}


def names(cohort: str, test: bool) -> tuple:
    """(folder of the criterion answers, folder of the LoRA scores)"""
    run = RUNS[cohort] + ("_test" if test else "")
    return run, run + "_scores"


@app.function(image=check_image, gpu=ft.GPU, volumes=ANSWER_VOLUMES, timeout=60 * 60, retries=1, scaledown_window=2)
def conditions(run: str) -> None:
    ft.conditions.local(run)


@app.function(image=filter_image, cpu=8, memory=8 * 1024, volumes=ANSWER_VOLUMES, timeout=60 * 60, retries=1)
def choose(run: str) -> None:
    ft.choose.local(run)


@app.function(image=check_image, gpu=ft.GPU, max_containers=9, volumes=ANSWER_VOLUMES, timeout=(ft.MAX_HOURS + 1) * 60 * 60, retries=2, scaledown_window=2)
def check(share: int, run: str, pairs: list) -> None:
    ft.check.local(share, run, pairs)


@app.function(image=lora_image, gpu=ft.GPU, max_containers=5, memory=16 * 1024, volumes={"/data": fs.volume}, timeout=3 * 60 * 60, retries=1, scaledown_window=2)
def score(part: int, run: str) -> None:
    fs.work.local(part, run, "value")


@app.function(image=lora_image, cpu=2, memory=8 * 1024, volumes={"/data": fs.volume, "/runs": ft.runs}, timeout=60 * 60, retries=1)
def prepare(cohort: str, run: str, scores: str) -> int:
    """Writes the LoRA prompts of all answered pairs. Returns the number of GPUs to use."""
    sys.path.insert(0, "/repo")
    ft.runs.reload()
    fs.volume.reload()
    out = Path("/data/runs") / scores
    if (out / "job.json").exists():
        return len(ft.read_json(out / "job.json")["adapters"])
    if not (Path("/data/runs") / ADAPTER / "adapter.gguf").exists():
        raise RuntimeError("the final LoRA is missing")
    lines = lambda path: [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    rows = lines(Path("/runs") / run / "predictions.jsonl")
    if cohort == "trec_2022":
        old = lines(Path("/runs") / ft.RUN / "predictions.jsonl")
        rows += old[:: len(old) // KNOWN][:KNOWN]
    answers = {(a["patient_id"], a["trial_id"]): a for a in rows}
    gpus = min(LORA_GPUS[cohort], len(answers))
    pairs = [{"patient_id": p, "trial_id": t, "part": i % gpus} for i, (p, t) in enumerate(answers)]
    out.mkdir(parents=True, exist_ok=True)
    patients = ft.read_json(Path("/runs") / run / "patients.json")
    ft.save_json(out / "job.json", {"adapters": [ADAPTER] * gpus, "pairs": fs.value_first(patients, pairs, answers)})
    fs.volume.commit()
    return gpus


@app.function(image=check_image, cpu=1, volumes=ANSWER_VOLUMES, timeout=20 * 60 * 60)
def orchestrate(cohort: str, test: bool) -> None:
    """All steps of one run. Lives on Modal, so no computer has to stay on."""
    import shutil

    ft.runs.reload()
    run, scores = names(cohort, test)
    folder = Path("/runs") / run
    folder.mkdir(parents=True, exist_ok=True)
    ft.log(run, "main", "started")
    try:
        if cohort == "trec_2022":  # the same conditions and the same order as in the final test
            for file in ("patients.json", "conditions.json", "order.json"):
                if not (folder / file).exists():
                    shutil.copy(Path("/runs") / ft.RUN / file, folder / file)
            ft.runs.commit()
        else:
            conditions.remote(run)
            choose.remote(run)
            ft.runs.reload()
        order = ft.read_json(folder / "order.json")
        trials = {t["NCTID"]: t for p in ft.read_json(folder / "patients.json") for t in p["trials"]}
        size = lambda pair: -len(trials[pair[1]]["inclusion_criteria"] + trials[pair[1]]["exclusion_criteria"])
        chosen = (lambda ids: ids[ft.TOP :]) if cohort == "trec_2022" else (lambda ids: ids[: ft.TOP])
        pairs = [(pid, t) for pid, ids in order.items() for t in chosen(ids)]
        if test:
            pairs = pairs[:: max(1, len(pairs) // 14)][:14]
        pairs.sort(key=size)  # long trials first and spread out, so that all GPUs end together
        todo = pairs
        for attempt in (1, 2):
            shares = min(CHECK_GPUS[cohort] if not test else 1, len(todo))
            ft.log(run, "main", f"checking {len(todo)} pairs on {shares} GPUs")
            for k, r in enumerate(check.map(range(shares), [run] * shares, [todo[i::shares] for i in range(shares)], return_exceptions=True)):
                if isinstance(r, BaseException):
                    ft.log(run, "main", f"GPU {k + 1} crashed: {type(r).__name__}: {str(r)[:500]}")
            ft.runs.reload()
            answers = ft.load_answers(folder)
            todo = [pair for pair in pairs if pair not in answers]
            if len(todo) <= len(pairs) // 100:  # single failures are trials that are too long
                break
        if len(todo) > len(pairs) // 20:
            raise RuntimeError(f"{len(todo)} of {len(pairs)} pairs have no answer")
        tmp = folder / "predictions.tmp"
        tmp.write_text("".join(json.dumps(answers[pair], ensure_ascii=False) + "\n" for pair in pairs if pair in answers), encoding="utf-8")
        tmp.replace(folder / "predictions.jsonl")
        ft.save_json(folder / "missing.json", todo)
        ft.log(run, "main", f"{len(pairs) - len(todo)} of {len(pairs)} pairs checked, LoRA next")
        parts = prepare.remote(cohort, run, scores)
        for r in score.map(range(parts), [scores] * parts, return_exceptions=True):
            if isinstance(r, BaseException):
                raise r
        ft.log(run, "main", "ALL DONE")
    except Exception as e:
        ft.log(run, "main", f"STOPPED, start again to continue: {type(e).__name__}: {str(e)[:500]}")
        raise


# --- On this computer ------------------------------------------------------------


def read_lines(volume, path: str) -> list:
    try:
        return b"".join(volume.read_file(path)).decode("utf-8").strip().splitlines()
    except (modal.exception.NotFoundError, FileNotFoundError):
        return []


def metrics(ranking: dict, labels: dict) -> dict:
    from trialgpt.evaluation import evaluate_patient

    out = {}
    for pid, ids in ranking.items():
        gains = [labels[pid][t] for t in ids if t in labels[pid]][:10]
        out[pid] = evaluate_patient(ids, labels[pid]) | {"P@10 (paper)": sum(gains) / 20}
    return out


def table(rows: dict) -> str:
    """rows: {name: per-patient metrics}. Differences are against the first row."""
    import numpy as np

    first = next(iter(rows.values()))
    lines = ["| Run | NDCG@10 (SE) | Change (SE) | better / worse | P@10 (paper) | P@10 (label 2) | P@10 (1 or 2) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, per in rows.items():
        mean = lambda k: np.mean([m[k] for m in per.values()])
        x = np.array([m["NDCG@10"] for m in per.values()])
        d = np.array([per[p]["NDCG@10"] - first[p]["NDCG@10"] for p in per])
        se = lambda v: v.std(ddof=1) / len(v) ** 0.5
        change = "–" if per is first else f"{d.mean():+.3f} ({se(d):.3f})"
        lines.append(f"| {name} | {x.mean():.3f} ({se(x):.3f}) | {change} | {(d > 1e-9).sum()} / {(d < -1e-9).sum()} | {mean('P@10 (paper)'):.3f} | {mean('P@10 (label 2)'):.3f} | {mean('P@10 (label 1 or 2)'):.3f} |")
    return "\n".join(lines)


def load_scores(folder: Path) -> dict:
    return {(r["patient_id"], r["trial_id"]): r for f in sorted(folder.glob("part*_value.json")) for r in fs.read_json(f)}


def evaluate(cohort: str) -> None:
    import numpy as np

    from trialgpt.data import load_labels

    run, scores = (ROOT / "results" / n for n in names(cohort, False))
    labels, order, new = load_labels(cohort), fs.read_json(run / "order.json"), load_scores(scores)
    notes = [f"{len(fs.read_json(run / 'missing.json'))} pairs without criterion answers (ranked after the scored ones)"]
    if cohort == "sigir":
        rankings = {"LoRA v1, all trials (old)": fs.read_json(ROOT / "results/sigir_medgemma-26b_lora_v1/rankings.json")}
        fixed = fs.read_json(ROOT / "results/sigir_medgemma-26b_v0/rankings.json")
        rankings["Fixed formula, all trials (old)"] = {p: [t["trial_id"] for t in r] for p, r in fixed.items()}
        rankings["Final system, best 75"] = fs.rank(order, {k: fs.expected(r) for k, r in new.items()}, ft.TOP)
    else:
        old = load_scores(ROOT / "results" / fs.RUNS["final-test"])
        both = [k for k in new if k in old]
        a, b = (np.array([fs.expected(s[k]) for k in both]) for s in (new, old))
        notes.append(f"{len(both)} pairs scored again: largest difference in the score (0 to 2) {np.abs(a - b).max():.3f}")
        value = {k: fs.expected(r) for k, r in (new | old).items()}  # finished pairs keep their score
        rankings = {f"Best {n}" if n else "All trials": fs.rank(order, value, n or 10**9) for n in CUTOFFS}
    per = {name: metrics(r, labels) for name, r in rankings.items()}
    text = f"{cohort}, {len(order)} patients\n\n{table(per)}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (scores / "summary.md").write_text(text, encoding="utf-8")
    (scores / "rankings.json").write_text(json.dumps(rankings, indent=1), encoding="utf-8")
    (scores / "metrics.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    print(text)


def start(test: bool) -> None:
    import os
    import subprocess

    from trialgpt.data import load_cohort

    for cohort in RUNS:
        if ft.settings(cohort, ft.TOP) | {"cohort": "trec_2022"} != fs.read_json(ROOT / "results" / ft.RUN / "config.json"):
            sys.exit("The prompts or the code differ from those of the final test.")
        run = names(cohort, test)[0]
        if read_lines(ft.runs, f"{run}/config.json"):
            continue
        config = ft.settings(cohort, ft.TOP) | {"trials": "best 75" if cohort == "sigir" else "those after the best 75"}
        with ft.runs.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(json.dumps(config, indent=1).encode()), f"{run}/config.json")
            if cohort == "sigir":  # TREC 2022 is copied from the final test, on Modal
                patients = load_cohort(cohort, 3 if test else None)
                batch.put_file(io.BytesIO(json.dumps(patients, ensure_ascii=False).encode()), f"{run}/patients.json")
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], env=os.environ | {"PYTHONUTF8": "1"}, check=True)
    for cohort in RUNS:
        call = modal.Function.from_name(APP, "orchestrate").spawn(cohort, test)
        print(f"Started {names(cohort, test)[0]}: {call.object_id}")
    print("You can turn this computer off.")


def main():
    import argparse
    import os
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "fetch"])
    ap.add_argument("--test", action="store_true", help="14 pairs per run")
    args = ap.parse_args()
    if args.command == "start":
        return start(args.test)
    for cohort in RUNS:
        run, scores = names(cohort, args.test)
        last = (read_lines(ft.runs, f"{run}/main.log") or ["not started"])[-1]
        if args.command == "status":
            print(f"== {run}\n{last}")
            for volume, folder, prefix in ((ft.runs, run, "gpu"), (fs.volume, f"runs/{scores}", "part")):
                try:
                    files = sorted(e.path for e in volume.listdir(folder) if Path(e.path).name.startswith(prefix) and e.path.endswith(".log"))
                except (modal.exception.NotFoundError, FileNotFoundError):
                    continue
                for path in files:
                    print((read_lines(volume, path) or [""])[-1])
        elif "ALL DONE" not in last:
            print(f"{run} is not finished yet: {last}")
        else:
            for name, path in (("trialgpt-runs", run), ("trialgpt-lora", f"runs/{scores}")):
                subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", name, path, str(ROOT / "results")], env=os.environ | {"PYTHONUTF8": "1"}, check=True)
            if not args.test:
                evaluate(cohort)


if __name__ == "__main__":
    main()
