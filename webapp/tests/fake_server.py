#!/usr/bin/env python3
"""The backend with a stand-in for the model, to work on the live mode without a GPU server.
Its answers mean nothing. Never use it for a demo.

    python webapp/tests/fake_server.py        # http://localhost:8601
"""

import itertools
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api import answers, main, runs

import uvicorn
from stand_in import StandIn


class Voice:
    """Says how much sound arrived, instead of what was said."""

    def __init__(self):
        self.samples = 0

    def add(self, audio):
        self.samples += len(audio)

    def update(self):
        return f"{self.samples / 16000:.1f} seconds heard"

    final = update


sys.modules["voice"] = types.SimpleNamespace(Live=Voice)
main.dictation.available = lambda: True
states = itertools.chain(["starting", "starting"], itertools.repeat("ready"))
StandIn.seconds = (0.3, 2.5)
answers.DISK = Path(tempfile.mkdtemp()) / "answers.sqlite"  # made-up answers must never reach the real store
main.Model = runs.Model = StandIn
main.server_state = runs.server_state = lambda: next(states)
uvicorn.run(main.app, port=8601, log_level="warning")
