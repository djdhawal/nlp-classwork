"""Stretch: facts with timestamps (as in notebook 9.7).

Each fact has valid_from / valid_to (when it was true) and recorded_at (when we learned it).
For a single-valued relation (a person works at one place at a time) a new value end-dates the
old fact instead of deleting it, so the history stays queryable.
"""

from __future__ import annotations

import json
from pathlib import Path

SINGLE_VALUED = {"works_at", "located_in", "part_of"}


class TemporalGraph:
    def __init__(self):
        self.facts: list[dict] = []

    def add(self, subj, rel, obj, valid_from, recorded_at=None, source=None) -> dict:
        recorded_at = recorded_at or valid_from
        for f in self.facts:  # the same fact again: keep one, add the source
            if f["valid_to"] is None and (f["subj"], f["rel"], f["obj"]) == (subj, rel, obj):
                if source and source not in f["sources"]:
                    f["sources"].append(source)
                return f
        if rel in SINGLE_VALUED:  # a new value replaces the old one: end-date it, keep it
            for f in self.facts:
                if f["valid_to"] is None and f["subj"] == subj and f["rel"] == rel:
                    f["valid_to"], f["closed_at"] = valid_from, recorded_at
        fact = {"subj": subj, "rel": rel, "obj": obj, "valid_from": valid_from, "valid_to": None,
                "recorded_at": recorded_at, "closed_at": None, "sources": [source] if source else []}
        self.facts.append(fact)
        return fact

    def facts_at(self, as_of: str | None = None, subj=None, rel=None) -> list[dict]:
        """Facts true at `as_of` (ISO date); None = the facts that are true now."""
        out = []
        for f in self.facts:
            if (subj and f["subj"] != subj) or (rel and f["rel"] != rel):
                continue
            if as_of is None:
                ok = f["valid_to"] is None
            else:
                ok = f["valid_from"] <= as_of and (f["valid_to"] is None or as_of < f["valid_to"])
            if ok:
                out.append(f)
        return out

    def history(self, subj, rel) -> list[dict]:
        return [f for f in self.facts if f["subj"] == subj and f["rel"] == rel]

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.facts, indent=1))

    @classmethod
    def load(cls, path) -> TemporalGraph:
        g = cls()
        g.facts = json.loads(Path(path).read_text())
        return g
