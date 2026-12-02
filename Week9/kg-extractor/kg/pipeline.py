"""The whole pipeline, shared by the notebook and the Streamlit app.

text -> paragraphs -> extract (spaCy and/or LLM) -> resolve references -> validate (+ repair for
the LLM) -> merge synonyms across paragraphs -> graph
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from kg import ontology
from kg.config import project_path
from kg.resolve import merge_entities, resolve_references


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


class Pipeline:
    def __init__(self, cfg: dict, use_spacy: bool = True, use_llm: bool = True):
        self.cfg = cfg
        self.spacy = self.chat = None
        if use_spacy:
            from kg.extract_spacy import SpacyExtractor

            self.spacy = SpacyExtractor(cfg["spacy"]["model"])
        if use_llm:
            from kg.llm import Chat

            self.chat = Chat(cfg)
        self.cache_path = project_path(cfg, cfg["data"]["cache"])
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}

    # ---- one paragraph ----------------------------------------------------------------------

    def spacy_paragraph(self, text: str, pid) -> dict:
        raw = self.spacy.extract(text, paragraph=pid)
        resolved, refs = resolve_references(raw, text)
        accepted, rejected = [], []
        for t in resolved:
            errs = ontology.validate(t)
            if errs:
                rejected.append({**t, "errors": [m for _, m in errs]})
            else:
                accepted.append(t)
        return {"all": resolved, "accepted": accepted, "rejected": rejected, "references": refs}

    def llm_paragraph(self, text: str, pid, with_free: bool = True) -> dict:
        """Cached per (model, retries, text), so re-running the notebook or the app is free."""
        from kg.extract_llm import extract_free, extract_guided

        key = hashlib.sha1(
            f"{self.cfg['llm']['model']}|{self.cfg['llm']['max_retries']}|{text}".encode()
        ).hexdigest()
        hit = self.cache.get(key, {})
        if "guided" not in hit:
            hit["guided"] = extract_guided(self.chat, text, self.cfg["llm"]["max_retries"])
        if with_free and "free" not in hit:
            hit["free"] = extract_free(self.chat, text)
        self.cache[key] = hit
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=1))
        tag = lambda ts: [{**t, "paragraph": pid} for t in ts]  # noqa: E731
        return {
            "accepted": tag(hit["guided"]["accepted"]),
            "rejected": tag(hit["guided"]["rejected"]),
            "log": hit["guided"]["log"],
            "free": tag(hit.get("free", [])),
            "references": hit["guided"].get("references", []),
        }

    # ---- many paragraphs --------------------------------------------------------------------

    def run(self, paragraphs: list[tuple], methods=("spacy", "llm"), with_free: bool = True,
            progress=None) -> dict:
        """paragraphs: [(id, text), ...]. Returns one result dict per method that is switched on.

        Each result has accepted / rejected triples, the merged `graph`, the `merges` made across
        paragraphs, and the `references` resolved inside paragraphs ("the model" -> "BERT").
        """
        out = {}
        for name, engine in (("spacy", self.spacy), ("llm", self.chat)):
            if engine is None or name not in methods:
                continue
            res = {"accepted": [], "rejected": [], "all": [], "free": [], "log": [],
                   "references": [], "by_paragraph": {}}
            for i, (pid, text) in enumerate(paragraphs):
                if progress:
                    progress(name, i, len(paragraphs))
                r = (self.spacy_paragraph(text, pid) if name == "spacy"
                     else self.llm_paragraph(text, pid, with_free))
                res["by_paragraph"][pid] = r
                for k in ("accepted", "rejected", "all", "free", "log"):
                    res[k] += r.get(k, [])
                res["references"] += [
                    {"alias": a, "canonical": b, "reason": f"reference in paragraph {pid}"}
                    for a, b in r.get("references", [])]
            res["graph"], res["merges"] = merge_entities(res["accepted"])
            out[name] = res
        return out
