"""Paths and settings. Importing this makes demo/pipeline.py available as `pipeline`."""

import os
import sys
from pathlib import Path

WEBAPP = Path(__file__).resolve().parent.parent
ROOT = WEBAPP.parent
DATA = WEBAPP / "data"
RUNS = WEBAPP / "runs"
DEMO_REPLAYS = ROOT / "demo" / "replays"  # read only
CACHE = ROOT / "prefilter" / "cache"
FRONTEND = WEBAPP / "frontend" / "dist"

for path in (ROOT, ROOT / "demo", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def load_env(path: Path = ROOT / ".env") -> None:
    """Reads .env without overwriting what is already set in the terminal."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, found, value = line.partition("=")
            if found and not name.lstrip().startswith("#"):
                os.environ.setdefault(name.strip().removeprefix("export "), value.strip().strip("'\""))


load_env()
# TRIALSCOUT_*: another model server than the one the experiments use.
BASE_URL = os.environ.get("TRIALSCOUT_BASE_URL") or os.environ.get("BASE_URL", "")
if os.environ.get("TRIALSCOUT_API_KEY"):  # trialgpt/llm.py reads the key from here
    os.environ["VLLM_API_KEY"] = os.environ["TRIALSCOUT_API_KEY"]
