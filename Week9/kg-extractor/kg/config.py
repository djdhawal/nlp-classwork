"""Load config.yaml. Every setting lives in the config file."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"


def on_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def set_key(cfg: dict, dotted: str, value) -> None:
    node = cfg
    *parents, last = dotted.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value


def load_config(path: str | Path | None = None, **overrides) -> dict:
    """Read the YAML config. On Colab the `colab:` section is applied first.

    `overrides` are dotted keys, e.g. load_config(**{"llm.model": "qwen3:8b"}).
    The KG_LLM_MODEL environment variable also overrides the chat model.
    """
    path = Path(path or DEFAULT_CONFIG).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg["_dir"] = str(path.parent)
    cfg["_colab"] = on_colab()
    if cfg["_colab"]:
        for dotted, value in (cfg.get("colab") or {}).items():
            set_key(cfg, dotted, value)
    if os.getenv("KG_LLM_MODEL"):
        cfg["llm"]["model"] = os.environ["KG_LLM_MODEL"]
    for dotted, value in overrides.items():
        set_key(cfg, dotted, value)
    return cfg


def project_path(cfg: dict, relative: str) -> Path:
    """A path from the config, relative to the config file."""
    return Path(cfg["_dir"]) / relative


def load_eval_set(cfg: dict) -> list[dict]:
    """The evaluation paragraphs, each with `id`, `text` and `reference` (list of 3-tuples)."""
    data = yaml.safe_load(project_path(cfg, cfg["data"]["eval_set"]).read_text())
    for p in data["paragraphs"]:
        p["reference"] = [tuple(t) for t in p["reference"]]
    return data["paragraphs"]
