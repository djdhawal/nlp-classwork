"""Fill the generated parts of REPORT.md (between <!-- tag --> and <!-- /tag --> markers)."""

from __future__ import annotations

import re
from pathlib import Path

SPACY_WHY = {
    "not an entity": "a pronoun or reference; spaCy has no coreference resolution",
    "unknown class": "NER gave no usable class for one side",
    "domain": "NER gave the wrong class (e.g. an organisation tagged as a person)",
    "range": "NER gave the wrong class for the object",
    "unknown relation": "the verb phrase is not in the relation lexicon",
    "self loop": "subject and object are the same",
}
LLM_WHY = {
    "not an entity": "the model kept a pronoun or a description instead of a name",
    "unknown class": "the model invented a class",
    "domain": "wrong class or wrong direction for the relation, still wrong after the repair",
    "range": "wrong class or wrong direction for the relation, still wrong after the repair",
    "unknown relation": "the model used a relation outside the ontology, even after the repair",
    "self loop": "subject and object are the same",
}


def replace_block(path: Path, tag: str, content: str) -> None:
    text = path.read_text()
    pattern = re.compile(rf"(<!-- {tag} -->\n).*?(\n<!-- /{tag} -->)", re.S)
    path.write_text(pattern.sub(lambda m: m.group(1) + content.strip() + m.group(2), text))


def table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines)


def _category(errors: list[str]) -> str:
    first = errors[0] if errors else ""
    if "pronoun" in first or "reference" in first:
        return "not an entity"
    if "is not one of" in first:
        return "unknown relation" if first.startswith("relation") else "unknown class"
    if "needs a subject" in first:
        return "domain"
    if "needs an object" in first:
        return "range"
    return "self loop"


def _extra_why(t: tuple, text: str) -> str:
    """A first guess at why an accepted triple is not in the reference."""
    low = text.lower()
    absent = [name for name in (t[0], t[2]) if name.lower() not in low]
    if absent:
        return f"{absent[0]!r} is not in the text: invented or renamed by the extractor"
    return ("both names are in the text but the reference does not link them: "
            "a wrong relation, or a true fact missing from the reference (check)")


def failure_examples(method: str, score: dict, rejected: list[dict],
                     texts: dict | None = None) -> list[dict]:
    """Three failures of different kinds: a rejected triple, a missed fact, an extra triple.

    `texts` maps paragraph id -> text, used to explain the extra triple.
    """
    why = SPACY_WHY if method == "spaCy" else LLM_WHY
    out = []
    if rejected:
        t = rejected[0]
        out.append({"kind": "rejected by the validator",
                    "example": f"({t['subject']}, {t['relation']}, {t['object']})",
                    "why": f"{'; '.join(t['errors'])} -> {why[_category(t['errors'])]}"})
    if score["missed"]:
        pid, r = score["missed"][0]
        out.append({"kind": "missed fact", "example": f"{pid}: ({r[0]}, {r[1]}, {r[2]})",
                    "why": ("no verb connects the two names (apposition, noun phrase or a "
                            "pronoun subject)" if method == "spaCy"
                            else "the model skipped it or named an entity differently")})
    if score["not in reference"]:
        pid, t = score["not in reference"][0]
        out.append({"kind": "triple not in the reference", "example": f"{pid}: {t}",
                    "why": _extra_why(t, (texts or {}).get(pid, ""))})
    return out
