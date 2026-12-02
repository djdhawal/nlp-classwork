# Text to Knowledge Graph (Exercise 9)

Paste text, turn it into (subject, relation, object) triples, and explore the result as a graph.
Two extractors (spaCy rules and an LLM with a JSON schema) are checked against a small AI-research
ontology, rejected LLM triples get one repair round, and synonymous names are merged.

```
text -> paragraphs -> spaCy / LLM -> resolve "the model", "it" -> validate against the ontology
     -> (LLM: send rejects back once) -> merge synonyms across paragraphs -> graph (pyvis)
```

The notebook [`../Exercise-9-KG-Extractor.ipynb`](../Exercise-9-KG-Extractor.ipynb) builds this folder step
by step, runs the checks and the evaluation, and fills in [`REPORT.md`](REPORT.md).

## Setup (laptop)

```bash
ollama pull gemma4:e2b-mlx          # or any chat model; set llm.model in config.yaml
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

To try another model without editing the config: `KG_LLM_MODEL=llama3.2:3b streamlit run app.py`.

## Run

```bash
streamlit run app.py
```

1. Click **Load the sample text** (or paste your own; separate paragraphs with a blank line).
2. Pick the methods in the sidebar and click **Extract triples**.
3. Drag nodes, scroll to zoom, hover a node to see its facts, or pick it under **Inspect a node**.
   Nodes are coloured by ontology class. The tabs list the triples, the **rejected triples** with
   the reason, and the **merges**.

Without Ollama the app still runs with spaCy only.

## On Google Colab

Open the notebook on a GPU runtime and run it top to bottom. It detects Colab: the folder goes to
`MyDrive/ADS-NLP/Week9/kg-extractor`, Ollama is installed and `qwen3:8b` is pulled (the `colab:`
section of `config.yaml`), and the app opens in a new tab through Colab's port proxy.

## Files

| File | What it does |
|---|---|
| `config.yaml` | every setting (model, retries, paths, Neo4j) |
| `eval_set.yaml` | 6 paragraphs with hand-written reference triples |
| `kg/ontology.py` | 8 classes, 10 relations with domain and range, the validator |
| `kg/extract_spacy.py` | dependency-parse extractor, relation lexicon, entity typing |
| `kg/extract_llm.py` | free and ontology-guided LLM extraction, repair round |
| `kg/resolve.py` | reference resolution and synonym merging |
| `kg/pipeline.py` | the whole pipeline, with an LLM cache in `data/` |
| `kg/evaluate.py` | entity-pair recall and precision (as in 9.2) |
| `kg/graph.py` | networkx graph and the pyvis view |
| `kg/report.py` | fills the tables in `REPORT.md` |
| `kg/neo4j_store.py` | stretch: Neo4j + Text-to-Cypher with a read-only guard |
| `kg/temporal.py` | stretch: timestamped facts, end-dated when replaced |
| `app.py` | Streamlit app |

## Stretch: Neo4j

```bash
docker compose up -d        # Neo4j 5 on bolt://localhost:7687 (password in config.yaml)
```

Or use Neo4j AuraDB Free and set `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`. The notebook's
stretch section loads the graph and answers questions with Text-to-Cypher; it skips itself when
Neo4j is not reachable.
