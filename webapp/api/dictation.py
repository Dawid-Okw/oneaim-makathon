"""Dictation with demo/voice.py. Whisper runs on this Mac, no audio leaves it."""

import importlib.util
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from api import config  # noqa: F401  (makes demo/voice.py importable)

_open = {}
_worker = ThreadPoolExecutor(1)  # MLX wants all its work in one thread


def available() -> bool:
    return all(importlib.util.find_spec(m) for m in ("mlx_whisper", "soundfile"))


def start() -> str:
    import voice

    key = uuid.uuid4().hex[:12]
    _open.clear()  # one microphone, one recording
    _open[key] = voice.Live()
    return key


def add(key: str, audio: bytes) -> str:
    """audio: mono 16 kHz, 32-bit float, as the browser sends it. Returns the text so far."""
    live = _open[key]
    live.add(np.frombuffer(audio, dtype="<f4"))
    return _worker.submit(live.update).result()


def stop(key: str) -> str:
    return _worker.submit(_open.pop(key).final).result()
