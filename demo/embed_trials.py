#!/usr/bin/env python3
"""Vectors for the demo's embedding filter: every title and target disease of all trials.
Run once (a few minutes on a small GPU, longer on a CPU):

    python demo/embed_trials.py

Saves prefilter/cache/demo_short.npz (not in git). Needs torch and transformers. Without the
file, the demo falls back to the word filter and says so. Uses no labels."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prefilter.embed import encode
from trialgpt.data import DEV_COHORTS, TEST_COHORT, load_cohort

if __name__ == "__main__":
    texts = set()
    for cohort in [*DEV_COHORTS, TEST_COHORT]:
        for p in load_cohort(cohort):
            for t in p["trials"]:
                texts |= {t["brief_title"], *t["diseases_list"]}
    texts = sorted(texts)
    vectors = encode("ncbi/MedCPT-Query-Encoder", texts, 64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    path = ROOT / "prefilter" / "cache" / "demo_short.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez(path, texts=np.array(texts), vectors=vectors.astype(np.float16))
    print(f"{len(texts)} texts saved in {path}, {path.stat().st_size / 1e6:.0f} MB")
