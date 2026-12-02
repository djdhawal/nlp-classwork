"""Scoring against the hand-written reference triples, as in notebook 9.2.

Relation labels differ between methods ("worked at", "works_at", "employed by"), so we only ask:
did the method connect the same two entities as the reference (in either direction)?
- recall = share of reference pairs that some extracted triple connects
- precision = share of extracted triples that connect a reference pair. The reference list is
  not complete, so a correct extra fact counts against precision: read it as a rough signal.
Scores are summed over paragraphs (each paragraph only against its own reference).
"""

from __future__ import annotations

import re

STOP_START = {"the", "a", "an"}


def norm_entity(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", name.lower().replace("-", " "))
    while words and words[0] in STOP_START:
        words = words[1:]
    return " ".join(words)


def same_entity(a: str, b: str) -> bool:
    a, b = norm_entity(a), norm_entity(b)
    return a == b or (len(a) > 3 and len(b) > 3 and (a in b or b in a))


def matches(t: dict, ref: tuple) -> bool:
    s, o = t["subject"], t["object"]
    rs, _, ro = ref
    return (same_entity(s, rs) and same_entity(o, ro)) or (same_entity(s, ro) and same_entity(o, rs))


def score(triples_by_paragraph: dict, eval_set: list[dict], relation_key: str = "relation") -> dict:
    """triples_by_paragraph: {paragraph id: [triple dicts]}."""
    found = n_ref = right = n_triples = 0
    missed, wrong, relations = [], [], set()
    for p in eval_set:
        triples = triples_by_paragraph.get(p["id"], [])
        unique = list({(t["subject"], t.get(relation_key), t["object"]): t for t in triples}.values())
        relations |= {t.get(relation_key) for t in unique}
        n_ref += len(p["reference"])
        n_triples += len(unique)
        for r in p["reference"]:
            if any(matches(t, r) for t in unique):
                found += 1
            else:
                missed.append((p["id"], r))
        for t in unique:
            if any(matches(t, r) for r in p["reference"]):
                right += 1
            else:
                wrong.append((p["id"], (t["subject"], t.get(relation_key), t["object"])))
    return {
        "triples": n_triples,
        "recall": found / n_ref if n_ref else 0.0,
        "precision": right / n_triples if n_triples else 0.0,
        "distinct relations": len(relations),
        "missed": missed,
        "not in reference": wrong,
    }
