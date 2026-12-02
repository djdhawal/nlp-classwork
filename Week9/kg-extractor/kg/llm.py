"""A small wrapper around the Ollama chat API with JSON-schema output."""

from __future__ import annotations

import urllib.request

import ollama


def ollama_up(cfg: dict) -> bool:
    try:
        urllib.request.urlopen(cfg["llm"]["host"] + "/api/tags", timeout=3)
        return True
    except Exception:
        return False


class Chat:
    """chat(prompt, schema) -> reply text. Counts calls so the notebook can report the cost."""

    def __init__(self, cfg: dict):
        self.cfg = cfg["llm"]
        self.client = ollama.Client(host=self.cfg["host"])
        self.calls = 0

    def __call__(self, prompt: str, schema: dict | None = None, max_tokens: int | None = None) -> str:
        kwargs = {}
        if self.cfg.get("think") is not None:
            kwargs["think"] = self.cfg["think"]
        r = self.client.chat(
            model=self.cfg["model"],
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            keep_alive=self.cfg.get("keep_alive"),
            options={
                "temperature": self.cfg.get("temperature", 0.0),
                "num_ctx": self.cfg.get("num_ctx", 8192),
                "num_predict": max_tokens or self.cfg.get("max_tokens", 1200),
            },
            **kwargs,
        )
        self.calls += 1
        return r.message.content
