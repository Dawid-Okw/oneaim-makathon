#!/usr/bin/env python3
"""Step 1: turn patients and trials into vectors with MedCPT. Saved in prefilter/cache/.

    python prefilter/embed.py

Needs internet once, to download the two encoders (about 900 MB).
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from trialgpt.data import DEV_COHORTS, TEST_COHORT, load_cohort

CACHE = HERE / "cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def trial_text(t: dict) -> list:
    """[title, body]: the two-part input the article encoder was trained on."""
    return [
        t["brief_title"],
        f"{t['diseases']} {t['brief_summary']} Inclusion: {t['inclusion_criteria']}",
    ]


def sentences(note: str) -> list:
    return [s for s in re.split(r"(?<=[.?!])\s+", note.strip()) if len(s.split()) > 2] or [note]


def encode(name: str, texts: list, batch_size: int) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, use_safetensors=True).to(DEVICE).eval()
    # Similar lengths together: less padding, much faster.
    order = sorted(range(len(texts)), key=lambda i: len(" ".join(texts[i])) if isinstance(texts[i], list) else len(texts[i]))
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in tqdm(range(0, len(order), batch_size), desc=name.split("/")[-1]):
            ids = order[start : start + batch_size]
            enc = tokenizer(
                [texts[i] for i in ids],
                truncation=True, padding=True, max_length=512, return_tensors="pt",
            ).to(DEVICE)
            out[ids] = model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", nargs="+", choices=DEV_COHORTS + [TEST_COHORT], default=DEV_COHORTS)
    ap.add_argument("--final-test", action="store_true", help=f"required for {TEST_COHORT}")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    if TEST_COHORT in args.cohort and not args.final_test:
        ap.error(f"{TEST_COHORT} is the final test. Add --final-test, once, with the finished system.")

    CACHE.mkdir(exist_ok=True)
    print("Running on", DEVICE)
    for cohort in args.cohort:
        patients = load_cohort(cohort)
        trials = {t["NCTID"]: t for p in patients for t in p["trials"]}
        sents = [(i, s) for i, p in enumerate(patients) for s in sentences(p["patient"])]
        query = encode("ncbi/MedCPT-Query-Encoder", [p["patient"] for p in patients] + [s for _, s in sents], args.batch_size)
        np.savez(
            CACHE / f"{cohort}.npz",
            patient_ids=[p["patient_id"] for p in patients],
            patients=query[: len(patients)],
            sentences=query[len(patients) :],
            sentence_patient=[i for i, _ in sents],
            trial_ids=list(trials),
            trials=encode("ncbi/MedCPT-Article-Encoder", [trial_text(t) for t in trials.values()], args.batch_size),
        )
        print(f"{cohort}: {len(patients)} patients, {len(trials)} trials")


if __name__ == "__main__":
    main()
