"""Entity resolution: resolve references inside a paragraph, then merge synonyms across paragraphs.

Two steps:
1. `resolve_references`: "the model", "the company" -> the named entity of that class mentioned
   last before it in the paragraph (and not the other end of the same triple).
2. `merge_entities`: merge names that mean the same thing across sentences and paragraphs:
   same normalised key ("Transformers", "the Transformer architecture" -> "transformer"),
   acronyms ("CNNs" -> "convolutional neural networks"), and short person names
   ("Hinton" -> "Geoffrey Hinton"). Every merge is recorded with its reason.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from kg import ontology

TRAILING_GENERIC = {"architecture", "model", "dataset", "corpus", "algorithm", "framework"}
STOP = {"the", "a", "an", "of", "and", "for", "in", "on", "to"}


def norm_key(name: str, cls: str | None = None) -> str:
    """Normalised form used to decide whether two names are the same entity."""
    s = name.lower().replace("-", " ").replace("_", " ").replace("’", "'")
    s = re.sub(r"'s\b", "", s)
    words = re.findall(r"[a-z0-9]+", s)
    while words and words[0] in ontology.DETERMINERS:
        words = words[1:]
    while len(words) > 1 and words[-1] in TRAILING_GENERIC:
        words = words[:-1]
    if words and cls != "Person":  # plural -> singular, but never on people's names
        last = words[-1]
        if len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
            words[-1] = last[:-1]
    return " ".join(words)


def acronym(name: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in STOP]
    return "".join(w[0] for w in words).lower() if len(words) >= 2 else ""


def as_acronym(name: str) -> str:
    """'CNNs' -> 'cnn'; '' if the name does not look like an acronym."""
    s = name.strip()
    s = s[:-1] if s.endswith("s") and s[:-1].isupper() else s
    return s.lower() if s.isalpha() and s.isupper() and 2 <= len(s) <= 6 else ""


# ---- step 1: references inside one paragraph --------------------------------------------


def resolve_references(
    triples: list[dict], text: str, context: list[dict] | None = None
) -> tuple[list[dict], list[tuple[str, str]]]:
    """Replace generic references ("the model") by their antecedent in `text`.

    Candidates are the named entities in `context` (default: the triples themselves) of the
    reference's class. Returns (new triples, [(reference, antecedent), ...]).
    """
    pool = (context or []) + triples
    named = {}  # name -> class
    for t in pool:
        for side in ("subject", "object"):
            name, cls = t[side], t.get(f"{side}_type")
            if ontology.is_real_entity(name) and cls in ontology.CLASSES:
                named.setdefault(name, cls)
    low = text.lower()
    out, done = [], []
    for t in triples:
        t = dict(t)
        for side, other in (("subject", "object"), ("object", "subject")):
            ref_cls = ontology.generic_class(t[side])
            if ref_cls is None:
                continue
            cls = t.get(f"{side}_type") if t.get(f"{side}_type") in ontology.CLASSES else ref_cls
            at = low.find(t[side].lower())
            at = len(low) if at < 0 else at
            best, best_pos = None, -1
            for name, ncls in named.items():
                if ncls != cls or name.lower() == t[other].lower():
                    continue
                pos = low.rfind(name.lower(), 0, at)
                if pos > best_pos:
                    best, best_pos = name, pos
            if best:
                if (t[side], best) not in done:
                    done.append((t[side], best))
                t[side], t[f"{side}_type"] = best, cls
        out.append(t)
    return out, done


# ---- step 2: merge synonyms across paragraphs ---------------------------------------------


def _clean(name: str) -> bool:
    words = name.lower().split()
    return bool(words) and words[0] not in ontology.DETERMINERS and words[-1] not in TRAILING_GENERIC


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def merge_entities(triples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Merge synonymous nodes. Returns (merged and de-duplicated triples, merges).

    Each merge is {"alias", "canonical", "reason"}; len(merges) is the number of merged names.
    """
    count, classes = Counter(), defaultdict(Counter)
    for t in triples:
        for side in ("subject", "object"):
            count[t[side]] += 1
            if t.get(f"{side}_type") in ontology.CLASSES:
                classes[t[side]][t[f"{side}_type"]] += 1
    names = list(count)
    cls_of = {n: (classes[n].most_common(1)[0][0] if classes[n] else None) for n in names}

    uf, reason = _UnionFind(), {}
    by_key = defaultdict(list)
    for n in names:
        by_key[norm_key(n, cls_of[n])].append(n)
    for group in by_key.values():
        for n in group[1:]:
            uf.union(n, group[0])
            reason[n] = reason[group[0]] = "same normalised name"
    long_names = [n for n in names if acronym(n)]
    for n in names:
        a = as_acronym(n)
        hits = [m for m in long_names if a and acronym(m) == a and m != n]
        if hits:
            uf.union(n, hits[0])
            reason.setdefault(n, "acronym")
            reason.setdefault(hits[0], "acronym")
    people = [n for n in names if cls_of[n] == "Person" and len(n.split()) >= 2]
    for n in names:
        if len(n.split()) == 1 and cls_of[n] in ("Person", None):
            hits = [m for m in people if m.split()[-1].lower() == n.lower()]
            if len(hits) == 1:  # only when the short name is unambiguous
                uf.union(n, hits[0])
                reason.setdefault(n, "short person name")

    groups = defaultdict(list)
    for n in names:
        groups[uf.find(n)].append(n)
    canonical = {}
    for members in groups.values():
        votes = Counter(c for m in members for c in classes[m].elements())
        cls = votes.most_common(1)[0][0] if votes else None
        if cls == "Person":  # the full name: "Geoffrey Hinton", not "Hinton"
            best = max(members, key=lambda m: (len(m.split()), count[m]))
        else:  # a clean name ("ImageNet", not "the ImageNet dataset"), then the most used, then the
            best = max(members, key=lambda m: (_clean(m), count[m], len(m)))  # longest (no acronym)
        for m in members:
            canonical[m] = (best, cls)

    merges = [
        {"alias": n, "canonical": canonical[n][0], "reason": reason.get(n, "")}
        for n in names
        if canonical[n][0] != n
    ]
    merged, seen = [], {}
    for t in triples:
        s, s_cls = canonical[t["subject"]]
        o, o_cls = canonical[t["object"]]
        new = {**t, "subject": s, "object": o}
        if s_cls:
            new["subject_type"] = s_cls
        if o_cls:
            new["object_type"] = o_cls
        key = (s, t["relation"], o)
        if key in seen:  # same fact from another sentence or paragraph: keep one, note the source
            srcs = seen[key].setdefault("sources", [seen[key].get("paragraph")])
            if t.get("paragraph") not in srcs:
                srcs.append(t.get("paragraph"))
            continue
        seen[key] = new
        merged.append(new)
    return merged, merges
