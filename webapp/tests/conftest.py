import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import api.config  # noqa: E402, F401  (makes demo/, trialgpt/ and scripts/ importable)
