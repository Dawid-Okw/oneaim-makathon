"""A stand-in for the model server, for the tests and fake_server.py. Its answers mean nothing.
It replaces only the calls to the server, so everything around them is the real code."""

import random

import pipeline as P
from api import matching


class StandIn(matching.Model):
    seconds = (0.0, 0.02)  # how long a call takes
    calls = 0  # since the last reset, over all models

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self._adapters = [{"id": i, "path": f"/lora/{n}_adapter/adapter.gguf"} for i, n in enumerate(("fold0", "fold1", "fold2", "fold3", "fold4", "final"))]
        self.llm.json = self.answer

    def work(self):
        StandIn.calls += 1
        if self.stopping.wait(random.uniform(*self.seconds)):
            raise matching.Stopped

    def answer(self, system, user, schema, temperature=0):
        self.work()
        out = {}
        for key, answer in schema["properties"].items():
            items = answer["prefixItems"]
            start = [items[0]["enum"][0]] if "enum" in items[0] else []
            out[key] = [*start, "STAND-IN ANSWER, not from a model.", [0], random.choice(items[-1]["enum"])]
        return out

    def complete(self, messages, start, adapter, **options):
        self.work()
        if "n_probs" in options:
            return {"completion_probabilities": [{"top_logprobs": [{"id": i, "logprob": -3 * random.random()} for i in range(3)]}]}
        return {"content": "STAND-IN EXPLANATION, not from a model."}

    def digits(self):
        return [0, 1, 2]

    def read(self, note):
        self.work()
        return P.from_old_read({"conditions": ["Multiple sclerosis", "facial weakness"], "age": 20.0, "sex": "F", "synonyms": ["MS"]})
