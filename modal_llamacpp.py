"""Serves a GGUF (quantized) model with llama.cpp on a Modal GPU, behind an
OpenAI-compatible API. For models that only fit 24 GB at 4-bit, such as
MedGemma 2 26B-A4B (17 GB at Q4). For full-precision models use modal_vllm.py.

Development only: the final system must run without cloud services. The GPU is
an A10G (24 GB), so whatever runs here also fits the challenge's 24 GB budget.

    modal deploy modal_llamacpp.py

    python run_experiment.py --cohort sigir --model medgemma-2-26b-a4b-q4 \
        --base-url https://<workspace>--trialgpt-llamacpp-serve.modal.run/v1 --workers 128

--workers should be COPIES * PARALLEL (128): fewer leaves GPUs idle, more just waits.
WITH_LORA=1 also loads the LoRAs the demo ranks with: the final one, trained on all of TREC
2021, and the five fold LoRAs for the example patients, which the final one has seen in
training. They come from the Modal volume "trialgpt-lora", after modal_final_score.py and
modal_lora_4bit.py have rewritten them for llama.cpp. They are off unless a request switches one on, so all other answers stay the same:

    WITH_LORA=1 COPIES=4 modal deploy modal_llamacpp.py

The model is used under Google's Health AI Developer Foundations terms.
"""

import os
import subprocess

import modal

HF_MODEL = os.environ.get("HF_MODEL", "unsloth/medgemma-2-26B-A4B-it-GGUF:UD-Q4_K_XL")
ALIAS = os.environ.get("ALIAS", "medgemma-2-26b-a4b-q4")
GPU = "A10G"  # 24 GB like the L4, but about twice its memory speed
PARALLEL = 8  # requests one server works on at the same time (16 runs out of memory)
COPIES = int(os.environ.get("COPIES", 16))  # servers at most, each on its own 24 GB GPU; they share the cached model
CTX_PER_REQUEST = 8192  # prompt + answer, per request
PORT = 8000
WITH_LORA = os.environ.get("WITH_LORA") == "1"
LORAS = [f"/lora/runs/trec_2021_medgemma-26b_lora_v1/fold{k}_adapter/adapter.gguf" for k in range(5)]
LORAS.append("/lora/runs/trec_2021_medgemma-26b_lora_final/final_adapter/adapter.gguf")

image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda-b13209", add_python="3.12")
    .entrypoint([])
    .env({"LLAMA_CACHE": "/cache", "HF_MODEL": HF_MODEL, "ALIAS": ALIAS, "WITH_LORA": "1" if WITH_LORA else "0"})
)

# The 17 GB download survives between server starts.
cache = modal.Volume.from_name("trialgpt-gguf-cache", create_if_missing=True)

volumes = {"/cache": cache}
if WITH_LORA:
    volumes["/lora"] = modal.Volume.from_name("trialgpt-lora").read_only()

app = modal.App("trialgpt-llamacpp")


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name("trialgpt-vllm")],  # VLLM_API_KEY
    volumes=volumes,
    scaledown_window=5 * 60,
    timeout=24 * 60 * 60,
    max_containers=COPIES,
)
# Modal starts another copy when each running one already has PARALLEL requests,
# so --workers COPIES*PARALLEL keeps all copies busy.
@modal.concurrent(max_inputs=2 * PARALLEL, target_inputs=PARALLEL)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve():
    subprocess.Popen(
        [
            "/app/llama-server",
            "-hf", HF_MODEL,
            "--no-mmproj",  # text only: skip the image encoder
            "--alias", ALIAS,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "--api-key", os.environ["VLLM_API_KEY"],
            "--n-gpu-layers", "999",
            "--parallel", str(PARALLEL),
            "--ctx-size", str(PARALLEL * CTX_PER_REQUEST),
            "--jinja",  # the model's own chat template
            # Scale 0 = off. --lora-init-without-apply is not enough: normal requests got all of them.
            *(["--lora-scaled", ",".join(f"{x}:0.0" for x in LORAS)] if WITH_LORA else []),
        ]
    )
