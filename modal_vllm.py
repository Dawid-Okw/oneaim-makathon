"""Serves a model with vLLM on a Modal GPU, behind an OpenAI-compatible API.

Development only: the final system must run without cloud services. The GPU is
an L4 (24 GB), so whatever runs here also fits the challenge's 24 GB budget.

    modal deploy modal_vllm.py                      # prints the URL
    MODEL=google/medgemma-... modal deploy modal_vllm.py

Then run the harness against it (the API key is in the Modal secret, see README):

    python run_experiment.py --cohort sigir --model Qwen/Qwen3.5-2B \
        --base-url https://<workspace>--trialgpt-vllm-serve.modal.run/v1 --workers 32

The server shuts down after SCALEDOWN idle seconds, so an idle server costs nothing.
"""

import os
import subprocess

import modal

MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-2B")
GPU = "L4"  # 24 GB: keep it at or below the challenge's memory budget
MAX_MODEL_LEN = 16384  # longest prompts (many criteria) stay well under this
SCALEDOWN = 5 * 60
PORT = 8000

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.35.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "MODEL": MODEL})
)

# Downloaded weights and compiled kernels survive between server starts.
hf_cache = modal.Volume.from_name("trialgpt-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("trialgpt-vllm-cache", create_if_missing=True)

app = modal.App("trialgpt-vllm")


@app.function(
    image=image,
    gpu=GPU,
    # VLLM_API_KEY (required) and HF_TOKEN (for gated models such as MedGemma).
    secrets=[modal.Secret.from_name("trialgpt-vllm")],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    scaledown_window=SCALEDOWN,
    timeout=24 * 60 * 60,
    max_containers=1,  # one GPU: the harness's --workers fill it with parallel requests
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve():
    # vLLM reads VLLM_API_KEY from the environment and rejects requests without it.
    subprocess.Popen(
        [
            "vllm", "serve", MODEL,
            "--served-model-name", MODEL,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "--max-model-len", str(MAX_MODEL_LEN),
            "--enable-prefix-caching",  # calls for one patient share the note
        ]
    )
