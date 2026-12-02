"""The ontology (classes, relations with domain and range) and the validator.

Used three times, as in notebook 9.3: in the LLM prompt, as a validator in code, and in the
repair prompt that sends rejected triples back to the model with the reason.
"""

from __future__ import annotations

import re

# class: (description, colour in the graph)
CLASSES = {
    "Person": ("a researcher, engineer or founder", "#4E79A7"),
    "Organization": ("a company, lab, university or institute", "#F28E2B"),
    "Place": ("a city, region or country", "#59A14F"),
    "Model": ("a named AI model or architecture, e.g. BERT, GPT-3, AlexNet", "#E15759"),
    "Method": ("a technique or idea, e.g. self-attention, reinforcement learning", "#B07AA1"),
    "Dataset": ("a dataset or text corpus, e.g. ImageNet, Common Crawl", "#76B7B2"),
    "Paper": ("a research paper, by its title", "#EDC948"),
    "Award": ("a prize or award", "#FF9DA7"),
}
UNKNOWN_COLOUR = "#BAB0AC"

# relation: (allowed subject classes, allowed object classes, description)
RELATIONS = {
    "works_at": ({"Person"}, {"Organization"}, "person is or was employed at an organisation"),
    "founded": ({"Person"}, {"Organization"}, "person founded or co-founded an organisation"),
    "located_in": ({"Organization"}, {"Place"}, "organisation is based in a place"),
    "part_of": ({"Organization"}, {"Organization"}, "organisation belongs to another one"),
    "authored": ({"Person"}, {"Paper"}, "person wrote a paper"),
    "introduced_in": ({"Model", "Method"}, {"Paper"}, "model or method first appeared in a paper"),
    "developed": (
        {"Person", "Organization"},
        {"Model", "Method", "Dataset"},
        "person or organisation built a model, method or dataset",
    ),
    "based_on": ({"Model", "Method"}, {"Model", "Method"}, "model or method builds on another"),
    "trained_on": ({"Model"}, {"Dataset"}, "model was trained on a dataset"),
    "received": ({"Person"}, {"Award"}, "person received an award"),
}

PRONOUNS = {
    "he", "she", "it", "they", "him", "her", "them", "his", "its", "their", "this", "that",
    "these", "those", "who", "which", "whom", "we", "i", "you", "one", "others", "colleagues",
}
# "the model", "this company": a determiner plus a generic head noun is a reference, not a name
GENERIC_HEADS = {
    "model": "Model", "architecture": "Model", "network": "Model", "system": "Model",
    "company": "Organization", "lab": "Organization", "institute": "Organization",
    "organization": "Organization", "organisation": "Organization", "university": "Organization",
    "paper": "Paper", "dataset": "Dataset", "corpus": "Dataset", "award": "Award",
    "prize": "Award", "method": "Method", "technique": "Method", "city": "Place",
}
DETERMINERS = {
    "the", "this", "that", "these", "those", "its", "his", "her", "their", "a", "an", "another",
}


def generic_class(name: str) -> str | None:
    """'the model' -> 'Model'; 'BERT' -> None. Used to resolve references and to reject leftovers."""
    words = re.findall(r"[A-Za-z]+", name)
    if not 2 <= len(words) <= 3 or words[0].lower() not in DETERMINERS:
        return None
    if any(w[0].isupper() for w in words[1:]):  # "the Turing Award" is a name
        return None
    head = words[-1].lower()
    head = head[:-1] if head.endswith("s") and head[:-1] in GENERIC_HEADS else head
    return GENERIC_HEADS.get(head)  # "the model", "the research lab"


def is_real_entity(name: str) -> bool:
    """False for pronouns, generic references and plain descriptions ("his colleagues")."""
    n = name.strip().lower()
    if len(n) < 2 or n in PRONOUNS or generic_class(name) is not None:
        return False
    if n in {c.lower() for c in CLASSES}:  # a class name ("Place") is not an entity
        return False
    words = re.findall(r"[A-Za-z]+", name)
    if words and words[0].lower() in DETERMINERS and not any(w[0].isupper() for w in words[1:]):
        return False
    return True


def validate(t: dict) -> list[tuple[str, str]]:
    """Problems with one triple, each as (category, message). An empty list means valid.

    `t` has keys subject, subject_type, relation, object, object_type.
    """
    errs = []
    for side in ("subject", "object"):
        cls = t.get(f"{side}_type")
        if cls not in CLASSES:
            errs.append(("unknown class", f"{side}_type {cls!r} is not one of {sorted(CLASSES)}"))
    rel = t.get("relation")
    if rel not in RELATIONS:
        errs.append(("unknown relation", f"relation {rel!r} is not one of {sorted(RELATIONS)}"))
    else:
        dom, rng, _ = RELATIONS[rel]
        if t.get("subject_type") in CLASSES and t["subject_type"] not in dom:
            errs.append(
                ("domain", f"{rel} needs a subject of type {sorted(dom)}, got {t['subject_type']}")
            )
        if t.get("object_type") in CLASSES and t["object_type"] not in rng:
            errs.append(
                ("range", f"{rel} needs an object of type {sorted(rng)}, got {t['object_type']}")
            )
    for side in ("subject", "object"):
        if not is_real_entity(t.get(side, "")):
            errs.append(("not an entity", f"{side} {t.get(side)!r} is a pronoun or a reference"))
    if t.get("subject", "").strip().lower() == t.get("object", "").strip().lower():
        errs.append(("self loop", "subject and object are the same entity"))
    return errs


def ontology_text() -> str:
    """The ontology as plain text for a prompt."""
    classes = "\n".join(f"- {c}: {d}" for c, (d, _) in CLASSES.items())
    rels = "\n".join(
        f"- {r}: subject {'/'.join(sorted(d))} -> object {'/'.join(sorted(g))} ({desc})"
        for r, (d, g, desc) in RELATIONS.items()
    )
    return f"Classes:\n{classes}\n\nRelations (use ONLY these):\n{rels}"


def colour(cls: str | None) -> str:
    return CLASSES[cls][1] if cls in CLASSES else UNKNOWN_COLOUR
