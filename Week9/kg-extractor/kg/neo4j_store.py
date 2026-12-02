"""Stretch: store the graph in Neo4j and answer questions with Text-to-Cypher (notebook 9.4).

LLM-written Cypher is untrusted input, so there are two guards: a regex that refuses anything
that looks like a write, and a READ_ACCESS session in which Neo4j itself refuses writes.
"""

from __future__ import annotations

import os
import re

from kg import ontology

WRITE_WORDS = re.compile(
    r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DROP|FOREACH|LOAD\s+CSV)\b|apoc\.|CALL\s*\{", re.I
)

CYPHER_PROMPT = """You write one read-only Cypher query for a Neo4j graph.

{schema}

Rules:
- Use ONLY the labels and relationship types listed above. Every node has a `name` property.
- Match names case-insensitively with toLower(), e.g. WHERE toLower(p.name) CONTAINS 'hinton'.
- Output only the query: no explanation, no markdown fences.
- Never write (no CREATE, MERGE, SET, DELETE).

Examples:
Question: Where does Geoffrey Hinton work?
Cypher: MATCH (p:Person)-[:WORKS_AT]->(o:Organization) WHERE toLower(p.name) CONTAINS 'hinton' RETURN o.name AS organisation
Question: Which models were trained on ImageNet?
Cypher: MATCH (m:Model)-[:TRAINED_ON]->(d:Dataset) WHERE toLower(d.name) CONTAINS 'imagenet' RETURN m.name AS model

Question: {question}
Cypher:"""


class GraphStore:
    def __init__(self, cfg: dict):
        from neo4j import GraphDatabase

        uri = os.getenv("NEO4J_URI", cfg["neo4j"]["uri"])
        auth = (os.getenv("NEO4J_USER", cfg["neo4j"]["user"]),
                os.getenv("NEO4J_PASSWORD", cfg["neo4j"]["password"]))
        self.driver = GraphDatabase.driver(uri, auth=auth)
        self.driver.verify_connectivity()  # raises if Neo4j is not reachable

    def read(self, cypher: str, **params) -> list[dict]:
        import neo4j

        with self.driver.session(default_access_mode=neo4j.READ_ACCESS) as session:
            return [dict(r) for r in session.run(cypher, **params)]

    def write(self, cypher: str, **params) -> None:
        with self.driver.session() as session:
            session.run(cypher, **params)

    def load(self, triples: list[dict]) -> dict:
        """Replace the graph with `triples`. Refuses if the database holds other labels."""
        ours = set(ontology.CLASSES) | {"Entity"}
        foreign = {r["label"] for r in self.read("CALL db.labels() YIELD label")} - ours
        if foreign:
            raise RuntimeError(f"Database also has labels {sorted(foreign)}; not clearing it.")
        self.write("MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) DETACH DELETE n",
                   labels=sorted(ours))
        for t in triples:  # labels and relationship types cannot be parameters
            s_lbl = t.get("subject_type") if t.get("subject_type") in ontology.CLASSES else "Entity"
            o_lbl = t.get("object_type") if t.get("object_type") in ontology.CLASSES else "Entity"
            rel = re.sub(r"\W", "_", t["relation"]).upper()
            self.write(f"MERGE (a:{s_lbl} {{name: $s}}) MERGE (b:{o_lbl} {{name: $o}}) "
                       f"MERGE (a)-[:{rel}]->(b)", s=t["subject"], o=t["object"])
        return self.read("MATCH (n) WITH count(n) AS nodes "
                         "OPTIONAL MATCH ()-[r]->() RETURN nodes, count(r) AS relationships")[0]

    def schema(self) -> str:
        rels = self.read("MATCH (a)-[r]->(b) RETURN DISTINCT labels(a)[0] AS src, type(r) AS rel, "
                         "labels(b)[0] AS dst ORDER BY src, rel")
        return "Relationships (source)-[:TYPE]->(target):\n" + "\n".join(
            f"  ({r['src']})-[:{r['rel']}]->({r['dst']})" for r in rels)

    def run_guarded(self, cypher: str) -> list[dict]:
        if WRITE_WORDS.search(cypher):
            raise ValueError("Refusing to run a query that may write: " + cypher[:80])
        return self.read(cypher)  # READ_ACCESS session: the second guard

    def ask(self, chat, question: str) -> dict:
        """question -> Cypher -> rows -> a short answer from the rows only."""
        cypher = chat(CYPHER_PROMPT.format(schema=self.schema(), question=question), max_tokens=200)
        cypher = "\n".join(line for line in cypher.splitlines()
                           if not line.strip().startswith("```")).strip()
        try:
            rows = self.run_guarded(cypher)
        except Exception as exc:
            return {"cypher": cypher, "rows": [], "answer": f"[query failed] {str(exc)[:200]}"}
        answer = chat(f"Answer the question using only these database rows. If the rows are empty, "
                      f"say you do not know.\n\nRows: {rows[:20]}\n\nQuestion: {question}\nAnswer:",
                      max_tokens=120).strip()
        return {"cypher": cypher, "rows": rows, "answer": answer}

    def close(self):
        self.driver.close()
