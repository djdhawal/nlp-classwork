"""LLM extraction with a JSON schema: free (no ontology) and guided (ontology + repair loop).

Free extraction is the baseline for "distinct relation names without the ontology" (as in 9.3).
Guided extraction puts the ontology in the prompt, validates every triple in code, and sends the
rejected ones back to the model once with the error messages. What still fails is kept as a
flagged (rejected) triple, so the app can show it.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from kg import ontology
from kg.resolve import resolve_references


class Triple(BaseModel):
    subject: str
    relation: str
    object: str


class Triples(BaseModel):
    triples: list[Triple]


class TypedTriple(BaseModel):
    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str


class TypedTriples(BaseModel):
    triples: list[TypedTriple]


FIELDS = ("subject", "subject_type", "relation", "object", "object_type")


FREE_PROMPT = """Extract knowledge-graph triples from the text.
Rules:
- subject and object are entities named as in the text (people, organisations, places, models,
  methods, datasets, papers, awards).
- relation is a short lowercase verb phrase of 1 to 4 words, e.g. "co-founded", "trained on".
- replace pronouns (he, she, it) and references ("the model", "the company") with the full name
  of the entity they refer to.
- only facts stated in the text. At most 15 triples.

Text: {text}"""

GUIDED_PROMPT = """Extract facts from the text as typed knowledge-graph triples.

{ontology}

Rules:
- Use the full name of every entity as written in the text.
- Replace pronouns (he, she, it, they) and references ("the model", "the company", "the paper")
  with the full name of the entity they refer to. Never output a pronoun as an entity.
- Give each entity exactly one class from the list.
- Use only the relations above, in the direction shown (subject -> object).
- Skip facts that do not fit the ontology. Only facts stated in the text. At most 15 triples.

Text: {text}"""

REPAIR_PROMPT = """These triples, extracted from the text below, break the ontology.

{ontology}

Rejected triples and the problem with each:
{rejected}

Fix each triple so that it follows the ontology (correct class, a listed relation, the right
direction, full entity names instead of pronouns), or leave it out if the text does not support
a valid version. Return only the corrected triples.

Text: {text}"""


def extract_free(chat, text: str) -> list[dict]:
    raw = chat(FREE_PROMPT.format(text=text), schema=Triples.model_json_schema())
    return [t.model_dump() for t in Triples.model_validate_json(raw).triples]


def extract_guided(chat, text: str, max_retries: int = 1) -> dict:
    """Returns {"accepted": [...], "rejected": [...], "log": [...], "references": [...]}.

    Each rejected triple carries its `errors`. `log` has one row per rejection per attempt,
    so the first-pass rejection counts can be reported (as in 9.3).
    """
    schema = TypedTriples.model_json_schema()
    prompt = GUIDED_PROMPT.format(ontology=ontology.ontology_text(), text=text)
    pending = [t.model_dump() for t in TypedTriples.model_validate_json(chat(prompt, schema)).triples]
    accepted, log, bad, refs = [], [], [], []
    for attempt in range(max_retries + 1):
        # "the model" -> the entity it refers to, also using the triples accepted so far
        pending, found = resolve_references(pending, text, context=accepted)
        refs += found
        bad = []
        for t in pending:
            errs = ontology.validate(t)
            if errs:
                bad.append({**t, "errors": [m for _, m in errs], "attempt": attempt})
                log.append({"attempt": attempt, "category": errs[0][0]})
            else:
                accepted.append({**t, "attempt": attempt})
        if not bad or attempt == max_retries:
            break
        listed = "\n".join(
            f"- {json.dumps({k: t[k] for k in FIELDS})}  PROBLEM: {'; '.join(t['errors'])}"
            for t in bad
        )
        repair = REPAIR_PROMPT.format(ontology=ontology.ontology_text(), rejected=listed, text=text)
        pending = [t.model_dump() for t in TypedTriples.model_validate_json(chat(repair, schema)).triples]
    unique = {(t["subject"], t["relation"], t["object"]): t for t in reversed(accepted)}
    return {"accepted": list(reversed(unique.values())), "rejected": bad, "log": log,
            "references": refs}
