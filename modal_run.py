"""Runs run_experiment.py on Modal (CPU only), so a long run does not depend on a
laptop staying awake and online. Answers are saved on the Modal volume
`trialgpt-results`, which stands in for the local results/ folder.

    # optional: continue a local run (upload what is done so far)
    modal volume put trialgpt-results results/<run> /<run>

    modal run --detach modal_run.py --args "--cohort trec_2021 --model medgemma-26b \
        --base-url https://<workspace>--trialgpt-llamacpp-serve.us-east.modal.run/v1 \
        --workers 128 --name <run>"

    modal app logs trialgpt-runner                    # progress
    modal volume get trialgpt-results <run> results/  # fetch the finished run

--detach keeps it running after your terminal closes. The repo is uploaded as it is
on your disk when you start the run.
"""

import shlex
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
results = modal.Volume.from_name("trialgpt-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .run_commands("python -m nltk.downloader punkt_tab")
    .add_local_dir(
        ROOT, "/repo",
        ignore=[".venv", ".git", "results", "benchmarks", "__pycache__", "**/__pycache__", ".env"],
    )
)

app = modal.App("trialgpt-runner")


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("trialgpt-vllm")],  # VLLM_API_KEY
    volumes={"/repo/results": results},
    timeout=24 * 60 * 60,
    cpu=2,
)
def run(args: str):
    stop = threading.Event()

    def save_every_minute():
        while not stop.wait(60):
            results.commit()

    threading.Thread(target=save_every_minute, daemon=True).start()
    try:
        subprocess.run(["python", "run_experiment.py", *shlex.split(args)], cwd="/repo", check=False)
    finally:
        stop.set()
        results.commit()


@app.local_entrypoint()
def main(args: str):
    run.remote(args)
