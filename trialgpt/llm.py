"""Calls a local model and returns parsed JSON."""

import json
import os
import time

import ollama
import openai


# Longest answer allowed, in tokens. A normal answer is about 100 tokens per
# criterion; small models sometimes repeat themselves until the context is full,
# and this stops such a call early instead of blocking a worker for minutes.
MAX_ANSWER_TOKENS = 6000

# Seconds one call may take on an OpenAI-compatible server before it fails.
REQUEST_TIMEOUT = 15 * 60


class ModelUnavailable(Exception):
    """The server or model cannot be reached, so there is no point in going on."""


class LLM:
    """Talks to Ollama, or to any OpenAI-compatible server if base_url is given
    (vLLM, llama.cpp, LM Studio, ...)."""

    def __init__(self, model: str, base_url=None, num_ctx: int = 8192):
        self.model = model
        self.base_url = base_url
        self.num_ctx = num_ctx
        if base_url:
            # Local servers ignore the key, but the client insists on one. A server
            # reachable over the internet (modal_vllm.py) checks VLLM_API_KEY.
            key = os.environ.get("VLLM_API_KEY", "local")
            # No automatic retries: the client would also restart a call that ran out
            # of time, again and again. _complete() retries only a loading server.
            self.client = openai.OpenAI(
                base_url=base_url, api_key=key, max_retries=0, timeout=REQUEST_TIMEOUT
            )
        else:
            self.client = ollama.Client()

    def check(self) -> None:
        """Fails early, with a useful message, if the model is not there."""
        try:
            if self.base_url:
                self._wait_for_server()
            else:
                self.client.show(self.model)
        except ollama.ResponseError as e:
            raise ModelUnavailable(f"{e}. Try: ollama pull {self.model}") from e
        except (ConnectionError, openai.APIConnectionError) as e:
            raise ModelUnavailable(
                f"No model server at {self.base_url or 'the Ollama address'}. Is it running?"
            ) from e

    def _wait_for_server(self, minutes: int = 20) -> None:
        """A cloud server (modal_vllm.py, modal_llamacpp.py) can take minutes to start:
        until the model is loaded it answers with an error or a non-JSON page."""
        deadline = time.time() + minutes * 60
        while True:
            try:
                self.client.models.list()
                return
            except openai.APIConnectionError:
                raise
            except Exception as e:  # 503 "Loading model", startup page, ...
                if time.time() > deadline:
                    raise ModelUnavailable(
                        f"Server at {self.base_url} not ready after {minutes} min: {e}"
                    ) from e
                print("Waiting for the model server to start...", flush=True)
                time.sleep(15)

    def _complete(self, **request):
        """A server copy that is still starting answers 503 or drops the connection:
        wait and try again, for up to 10 minutes. Any other error fails the call."""
        deadline = time.time() + 10 * 60
        while True:
            try:
                return self.client.chat.completions.create(**request)
            except (openai.InternalServerError, openai.APIConnectionError) as e:
                if isinstance(e, openai.APITimeoutError) or time.time() > deadline:
                    raise
                status = getattr(e, "status_code", None)
                if status not in (None, 502, 503, 504):
                    raise
                time.sleep(10)

    def json(self, system: str, user: str, schema: dict, temperature: float = 0) -> dict:
        """One call. The server forces the answer to fit the schema."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self.base_url:
            choice = self._complete(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=MAX_ANSWER_TOKENS,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": schema},
                },
                # Same as think=False below; templates without this option ignore it.
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            ).choices[0]
            text, stop = choice.message.content, choice.finish_reason
        else:
            # Ollama's own API, because its OpenAI-compatible one cannot set num_ctx
            # and silently cuts off prompts longer than the default context.
            r = self.client.chat(
                model=self.model,
                messages=messages,
                think=False,
                format=schema,
                options={
                    "temperature": temperature,
                    "num_ctx": self.num_ctx,
                    "num_predict": MAX_ANSWER_TOKENS,
                },
            )
            text, stop = r.message.content, r.done_reason
        if stop == "length":
            raise ValueError(
                "answer cut off: hit the answer length limit or the context is full "
                "(raise --num-ctx for Ollama)"
            )
        return json.loads(text)
