#!/usr/bin/env python3
"""Makes the patient profiles (trialgpt/patient_profile.py) of both development cohorts
with MedGemma 2 26B-A4B on Modal, and saves them in results/profiles_medgemma-26b.json.

    modal run modal_profiles.py              # 3 GPUs
    modal run modal_profiles.py --gpus 1
    modal run modal_profiles.py --name test  # save in results/test.json instead
    modal run modal_profiles.py --max-conditions 10  # at most 10 other conditions per patient
    modal run modal_profiles.py --explain-only   # keep the conditions, repeat the second call

Keep the computer on: the run ends with this command. Running it again only does the missing
patients. A GPU starts no new patient after 40 minutes and returns what it has, so a hanging
GPU cannot cost much and no answer is lost. Development only: the final system must run without cloud services.
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

HF_MODEL = "unsloth/medgemma-2-26B-A4B-it-GGUF:UD-Q4_K_XL"
MODEL = "medgemma-2-26b-a4b-q4"
PARALLEL = 8  # patients one GPU works on at the same time
CTX_PER_REQUEST = 8192
NO_NEW_PATIENTS_AFTER = 40 * 60  # seconds; a call takes at most 15 minutes (llm.py)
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

weights = modal.Volume.from_name("trialgpt-gguf-cache", create_if_missing=True)
app = modal.App("trialgpt-profiles")


@app.function(image=image, gpu="A10G", max_containers=4, volumes={"/cache": weights}, timeout=60 * 60, scaledown_window=2)
def work(patients: list, max_conditions: int) -> dict:
    """patients: [(cohort, patient_id, note, the saved answer of the first call or None)]"""
    from concurrent.futures import ThreadPoolExecutor

    from trialgpt.llm import LLM
    from trialgpt.patient_profile import explain
    from trialgpt.prefilter import extract_conditions

    began = time.time()
    server = subprocess.Popen(
        [
            "/app/llama-server", "-hf", HF_MODEL, "--no-mmproj", "--alias", MODEL,
            "--host", "127.0.0.1", "--port", "8000", "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL), "--ctx-size", str(PARALLEL * CTX_PER_REQUEST), "--jinja",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        while True:  # until the weights are loaded
            if server.poll() is not None:
                raise RuntimeError(f"the model server stopped with code {server.returncode}")
            try:
                if urllib.request.urlopen(f"{URL}/health", timeout=5).status == 200:
                    break
            except OSError:
                pass
            time.sleep(2)
        loaded = time.time()
        llm = LLM(MODEL, f"{URL}/v1")

        def one(patient):
            cohort, pid, note, extracted = patient
            out = {"cohort": cohort, "patient_id": pid}
            if time.time() - began > NO_NEW_PATIENTS_AFTER:
                return out | {"failed": "out of time"}
            try:
                t0 = time.time()
                out["extracted"] = extracted or extract_conditions(llm, note, max_conditions)
                t1 = time.time()
                out["profile"] = explain(llm, note, out["extracted"])
                out["seconds"] = [round(t1 - t0, 1), round(time.time() - t1, 1)]
            except Exception as e:  # one bad answer must not stop the run
                out["failed"] = f"{type(e).__name__}: {e}"
            return out

        with ThreadPoolExecutor(PARALLEL) as pool:
            results = list(pool.map(one, patients))
        return {"results": results, "load_seconds": loaded - began, "work_seconds": time.time() - loaded}
    finally:
        server.kill()


@app.local_entrypoint()
def main(gpus: int = 3, explain_only: bool = False, name: str = "profiles_medgemma-26b", max_conditions: int = 20):
    from trialgpt.data import DEV_COHORTS, load_cohort

    path = ROOT / "results" / f"{name}.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    results = {r["patient_id"]: r for r in saved if "failed" not in r}
    todo = []
    for c in DEV_COHORTS:
        for p in load_cohort(c):
            old = results.get(p["patient_id"])
            if explain_only or not old or old["profile"]["error"]:
                todo.append((c, p["patient_id"], p["patient"], old and old["extracted"]))
    todo.sort(key=lambda p: -len(p[2]))  # long notes first and spread out, so all GPUs end together
    if not todo:
        return print("Nothing left to do.")
    for part in work.map([todo[i::gpus] for i in range(min(gpus, len(todo)))], kwargs={"max_conditions": max_conditions}, order_outputs=False, return_exceptions=True):
        if isinstance(part, Exception):
            print(f"One GPU failed: {type(part).__name__}: {part}")
            continue
        for r in part["results"]:
            if "failed" in r:
                print(f"{r['patient_id']} failed: {r['failed']}")
            else:
                results[r["patient_id"]] = r
        print(f"{len(part['results'])} patients: model loaded in {part['load_seconds']:.0f} s, work {part['work_seconds']:.0f} s")
        path.write_text(json.dumps(list(results.values()), indent=1, ensure_ascii=False), encoding="utf-8")
    broken = sum(bool(r["profile"]["error"]) for r in results.values())
    print(f"{len(results)} patients saved, {broken} without explanations: {path}")
