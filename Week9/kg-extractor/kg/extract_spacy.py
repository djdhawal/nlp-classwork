"""Rule-based extraction with spaCy: named entities + dependency parse (as in notebook 9.2).

For each verb: take its subject and its objects (direct objects, objects of prepositions and the
passive agent "by X"), expand each to its noun phrase, and split "A, B and C" into three.
The raw label is the verb lemma plus preposition ("work at", "develop by").

To check the triples against the ontology, the raw label is mapped to an ontology relation with
a small lexicon (and flipped for passives: "X was developed by Y" -> Y developed X). Entity
classes come from spaCy's NER and a few keyword rules; when that gives nothing, the class is
inferred from the relation's domain or range (RDFS-style inference) if that allows one class.
spaCy has no coreference, so pronoun subjects stay as they are and the validator rejects them.
"""

from __future__ import annotations

import re
from collections import Counter

from kg import ontology

# raw label -> (ontology relation, flip subject and object?)
LEXICON = {
    "work at": ("works_at", False), "join": ("works_at", False), "be at": ("works_at", False),
    "found": ("founded", False), "found by": ("founded", True), "co-found": ("founded", False),
    "base in": ("located_in", False), "locate in": ("located_in", False),
    "headquarter in": ("located_in", False), "found in": ("located_in", False),
    "become part of": ("part_of", False), "acquire": ("part_of", True),
    "write": ("authored", False), "write by": ("authored", True),
    "author by": ("authored", True), "introduce in": ("introduced_in", False),
    "propose in": ("introduced_in", False),
    "develop": ("developed", False), "develop by": ("developed", True),
    "build": ("developed", False), "build by": ("developed", True),
    "create": ("developed", False), "create by": ("developed", True),
    "invent": ("developed", False), "invent by": ("developed", True),
    "base on": ("based_on", False), "build on": ("based_on", False), "be": ("based_on", False),
    "train on": ("trained_on", False),
    "receive": ("received", False), "win": ("received", False), "award": ("received", False),
}

NER_CLASS = {
    "PERSON": "Person", "ORG": "Organization", "GPE": "Place", "LOC": "Place", "FAC": "Place",
    "WORK_OF_ART": "Paper", "PRODUCT": "Model", "NORP": None,
}
KEYWORDS = [  # (pattern on the lower-case name, class); checked before NER
    (r"\b(award|prize)\b", "Award"),
    (r"\b(dataset|corpus|wikipedia|crawl|imagenet|wmt)\b|corpus$", "Dataset"),
    (r"\b(university|institute|lab|labs|brain)\b", "Organization"),
    (r"attention|learning|backpropagation|recurrence|neural networks?\b|encoder|decoder", "Method"),
    (r"\b(gpt|bert|transformer|alexnet|alpha\w+)\b|\w-\d", "Model"),
]
VALUE_TYPES = {"DATE", "TIME", "CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY"}
NOUN_DEPS = {"compound", "amod", "nummod", "flat", "nmod", "poss"}
SUBJ_DEPS = {"nsubj", "nsubjpass"}


def guess_class(name: str, ent_label: str | None) -> str | None:
    generic = ontology.generic_class(name)
    if generic:
        return generic
    low = name.lower()
    for pattern, cls in KEYWORDS:
        if re.search(pattern, low):
            return cls
    return NER_CLASS.get(ent_label) if ent_label else None


class SpacyExtractor:
    def __init__(self, model: str = "en_core_web_sm"):
        import spacy

        self.nlp = spacy.load(model)

    def _phrase(self, tok, doc):
        """The text and NER label of the noun phrase headed by `tok`."""
        if tok.ent_type_:
            ent = next(e for e in doc.ents if e.start <= tok.i < e.end)
            return ent.text, ent.label_
        left = [c for c in tok.lefts if c.dep_ in NOUN_DEPS or (c.dep_ == "det" and c.i == tok.i - 1)]
        start = min([tok.i] + [c.left_edge.i for c in left])
        right = tok.i
        # keep "of ..." attached: "the encoder of the Transformer" stays one phrase
        for c in tok.rights:
            if c.dep_ in ("compound", "flat", "nummod"):
                right = max(right, c.right_edge.i)
        return doc[start : right + 1].text, None

    def _with_conjuncts(self, tok):
        out, stack = [], [tok]
        while stack:
            t = stack.pop()
            out.append(t)
            stack += [c for c in t.children if c.dep_ == "conj"]
        return out

    def _subjects(self, verb):
        subs = [c for c in verb.children if c.dep_ in SUBJ_DEPS]
        if not subs and verb.dep_ == "conj":  # "X joined A and founded B": B shares X
            subs = [c for c in verb.head.children if c.dep_ in SUBJ_DEPS]
        if not subs and verb.dep_ in ("acl", "relcl"):  # "GPT-3, a model based on ..."
            head = verb.head
            while head.dep_ == "appos":
                head = head.head
            subs = [head]
        out = []
        for s in subs:
            if s.lower_ in ("which", "who", "that") and verb.dep_ == "relcl":
                s = verb.head  # "AlphaGo, which is based on ..." -> AlphaGo
            out += self._with_conjuncts(s)
        return out

    def _objects(self, verb):
        """(object token, raw label) pairs."""
        lemma = verb.lemma_.lower()
        out = []
        for c in verb.children:
            if c.dep_ in ("dobj", "obj", "attr", "oprd"):
                if c.lemma_ == "part":  # "became part of Google" -> (become part of, Google)
                    out += [(o, f"{lemma} part of") for p in c.children if p.dep_ == "prep"
                            for x in p.children if x.dep_ == "pobj" for o in self._with_conjuncts(x)]
                else:
                    out += [(o, lemma) for o in self._with_conjuncts(c)]
            elif c.dep_ in ("prep", "agent"):
                for p in (x for x in c.children if x.dep_ == "pobj"):
                    out += [(o, f"{lemma} {c.lower_}") for o in self._with_conjuncts(p)]
        return out

    def extract(self, text: str, paragraph=None) -> list[dict]:
        """All triples found, typed and mapped to the ontology where possible (not yet validated)."""
        doc = self.nlp(text)
        # NER can label the same name differently in two sentences: use the most common label
        votes = {}
        for e in doc.ents:
            votes.setdefault(e.text, Counter())[e.label_] += 1
        label_of = {name: c.most_common(1)[0][0] for name, c in votes.items()}  # tie: first seen
        triples = []
        for verb in (t for t in doc if t.pos_ in ("VERB", "AUX") and t.dep_ != "aux"):
            for s in self._subjects(verb):
                for o, raw in self._objects(verb):
                    if o.ent_type_ in VALUE_TYPES:  # "in 2018" is a date, not an entity
                        continue
                    subj, s_ent = self._phrase(s, doc)
                    obj, o_ent = self._phrase(o, doc)
                    s_ent, o_ent = label_of.get(subj, s_ent), label_of.get(obj, o_ent)
                    rel, flip = LEXICON.get(raw, (raw, False))
                    s_cls, o_cls = guess_class(subj, s_ent), guess_class(obj, o_ent)
                    if flip:
                        subj, obj, s_cls, o_cls = obj, subj, o_cls, s_cls
                    if rel in ontology.RELATIONS:  # fill a missing class from domain / range
                        dom, rng, _ = ontology.RELATIONS[rel]
                        if s_cls is None and len(dom) == 1:
                            s_cls = next(iter(dom))
                        if o_cls is None and len(rng) == 1:
                            o_cls = next(iter(rng))
                    triples.append({
                        "subject": subj, "subject_type": s_cls, "relation": rel,
                        "raw_relation": raw, "object": obj, "object_type": o_cls,
                        "paragraph": paragraph,
                    })
        unique = {(t["subject"], t["relation"], t["object"]): t for t in triples}
        return list(unique.values())
