"""Reads the default model and the short model names from models.toml."""

import tomllib
from pathlib import Path

CONFIG = tomllib.loads(
    (Path(__file__).resolve().parent.parent / "models.toml").read_text(encoding="utf-8")
)
DEFAULT_MODEL = CONFIG["default"]


def resolve(model: str) -> str:
    """Turns a short name into its Ollama tag. Any other model name is kept as it is."""
    return CONFIG["models"].get(model, model)
