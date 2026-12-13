"""Loads a prompt version from prompts/<name>.toml and fills in its {{placeholders}}."""

import hashlib
import json
import re
import tomllib
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT = "trialgpt"

TRIAL = {"patient", "title", "diseases", "interventions", "summary"}
# For each model call: the placeholders it may use, and those it cannot do without.
ALLOWED = {
    "inclusion": TRIAL | {"criteria"},
    "exclusion": TRIAL | {"criteria"},
    "scores": TRIAL | {"predictions"},
}
REQUIRED = {
    "inclusion": {"patient", "criteria"},
    "exclusion": {"patient", "criteria"},
    "scores": {"patient", "predictions"},
}
PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}")


class PromptError(Exception):
    """The prompt file is missing or has a mistake in it."""


class Prompts:
    def __init__(self, name: str = DEFAULT_PROMPT):
        self.name = name
        path = PROMPTS / f"{name}.toml"
        if not path.exists():
            available = ", ".join(sorted(p.stem for p in PROMPTS.glob("*.toml")))
            raise PromptError(f"No prompt version '{name}'. Available: {available}")
        try:
            self.texts = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise PromptError(f"{path.name}: {e}") from e

        for call, allowed in ALLOWED.items():
            for part in ("system", "user"):
                if not isinstance(self.texts.get(call, {}).get(part), str):
                    raise PromptError(f"{path.name}: [{call}] needs a '{part}' text")
            used = set(PLACEHOLDER.findall(self.texts[call]["system"] + self.texts[call]["user"]))
            if used - allowed:
                raise PromptError(f"{path.name}: [{call}] has unknown placeholders {sorted(used - allowed)}")
            if REQUIRED[call] - used:
                raise PromptError(f"{path.name}: [{call}] is missing {sorted(REQUIRED[call] - used)}")

        # categories = true: every criterion is shown with its category (see
        # trialgpt/categories.py). run_experiment.py loads the tags into self.tags.
        self.categories = bool(self.texts.get("categories", False))
        self.tags = {}

    def fingerprint(self) -> str:
        """Changes when the wording changes."""
        texts = json.dumps(
            {c: self.texts[c] for c in ALLOWED} | {"categories": self.categories}, sort_keys=True
        )
        return hashlib.sha256(texts.encode()).hexdigest()[:12]

    def fill(self, call: str, trial: dict, **values) -> tuple:
        """The (system, user) messages of one call: "inclusion", "exclusion" or "scores"."""
        values |= {
            "title": trial["brief_title"],
            "diseases": ", ".join(trial["diseases_list"]),
            "interventions": ", ".join(trial["drugs_list"]),
            "summary": trial["brief_summary"],
        }
        return tuple(
            PLACEHOLDER.sub(lambda m: values[m[1]], self.texts[call][part])
            for part in ("system", "user")
        )
