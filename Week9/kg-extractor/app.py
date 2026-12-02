"""Text to knowledge graph:  streamlit run app.py

Paste text, extract triples with spaCy and/or the LLM, and explore the graph: drag, zoom, hover a
node to see its facts, or pick it in the inspector. Nodes are coloured by ontology class.
Rejected triples are listed in their own tab.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from kg import config, ontology
from kg.graph import legend_html, node_facts, pyvis_html
from kg.llm import ollama_up
from kg.pipeline import Pipeline, split_paragraphs

st.set_page_config(page_title="Text to Knowledge Graph", layout="wide")
cfg = config.load_config()
LLM_UP = ollama_up(cfg)
METHOD_NAMES = {"llm": "LLM + ontology", "spacy": "spaCy + ontology"}


@st.cache_resource
def get_pipeline(llm_up: bool) -> Pipeline:
    return Pipeline(cfg, use_spacy=True, use_llm=llm_up)


@st.cache_data
def sample_text() -> str:
    return "\n\n".join(p["text"] for p in config.load_eval_set(cfg))


# ---- sidebar -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    use_spacy = st.checkbox("spaCy (dependency parse)", value=True)
    use_llm = st.checkbox(f"LLM ({cfg['llm']['model']})", value=LLM_UP, disabled=not LLM_UP)
    if not LLM_UP:
        st.warning("Ollama is not running, so only spaCy is available.")
    cfg["llm"]["max_retries"] = st.slider("Repair rounds for rejected triples", 0, 2,
                                          cfg["llm"]["max_retries"])
    if st.button("Load the sample text"):
        st.session_state.text = sample_text()
    st.markdown("**Ontology classes**")
    st.markdown(legend_html(), unsafe_allow_html=True)
    with st.expander("Relations (domain -> range)"):
        for r, (d, g, _) in ontology.RELATIONS.items():
            st.markdown(f"`{r}`: {'/'.join(sorted(d))} -> {'/'.join(sorted(g))}")

st.title("Text to Knowledge Graph")
st.caption("Paste paragraphs (separate them with a blank line), extract, then explore the graph.")
text = st.text_area("Text", key="text", height=180,
                    placeholder="The Transformer was introduced in the paper ...")

methods = [m for m, on in (("spacy", use_spacy), ("llm", use_llm)) if on]
if st.button("Extract triples", type="primary", disabled=not (text.strip() and methods)):
    paragraphs = list(enumerate(split_paragraphs(text), start=1))
    bar = st.progress(0.0, text="Extracting ...")

    def progress(method, i, n):
        bar.progress((i + 1) / n, text=f"{METHOD_NAMES[method]}: paragraph {i + 1} of {n}")

    pipe = get_pipeline(LLM_UP)
    pipe.cfg["llm"]["max_retries"] = cfg["llm"]["max_retries"]
    st.session_state.result = pipe.run(paragraphs, methods=methods, with_free=False,
                                       progress=progress)
    bar.empty()

result = st.session_state.get("result")
if not result:
    st.stop()

# ---- results -----------------------------------------------------------------------------
shown = st.radio("Show the graph from", list(result), format_func=METHOD_NAMES.get, horizontal=True)
res = result[shown]
graph = res["graph"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Triples in the graph", len(graph))
c2.metric("Rejected", len(res["rejected"]))
c3.metric("Merges", len(res["merges"]) + len(res["references"]))
c4.metric("Distinct relations", len({t["relation"] for t in graph}))

tab_graph, tab_triples, tab_rejected, tab_merges = st.tabs(
    ["Graph", "Triples", "Rejected triples", "Merges"])

with tab_graph:
    st.markdown(legend_html(), unsafe_allow_html=True)
    if graph:
        page = pyvis_html(graph, height="600px")
        if hasattr(st, "iframe"):
            st.iframe(page, height=620)
        else:  # older Streamlit
            import streamlit.components.v1 as components

            components.html(page, height=620)
        nodes = sorted({t["subject"] for t in graph} | {t["object"] for t in graph})
        node = st.selectbox("Inspect a node", nodes)
        cls = next((t[f"{s}_type"] for t in graph for s in ("subject", "object") if t[s] == node), None)
        aliases = [m["alias"] for m in res["merges"] if m["canonical"] == node]
        st.markdown(f"**{node}**: class `{cls}`" + (f", also called {aliases}" if aliases else ""))
        st.dataframe(pd.DataFrame({"fact": node_facts(graph)[node]}), width="stretch")
    else:
        st.info("No valid triples. Look at the rejected tab.")

with tab_triples:
    cols = ["subject", "subject_type", "relation", "object", "object_type", "paragraph"]
    st.dataframe(pd.DataFrame(graph, columns=cols), width="stretch")

with tab_rejected:
    st.caption("Triples that broke the ontology. LLM triples were sent back to the model once "
               "with these errors; what is listed here still failed after the repair.")
    rej = [{**t, "errors": "; ".join(t["errors"])} for t in res["rejected"]]
    st.dataframe(pd.DataFrame(rej, columns=["subject", "relation", "object", "errors", "paragraph"]),
                 width="stretch")

with tab_merges:
    st.caption("References resolved inside a paragraph (\"the model\" -> BERT), then names "
               "merged across paragraphs (normalised names, acronyms, short person names).")
    st.dataframe(pd.DataFrame(res["references"] + res["merges"],
                              columns=["alias", "canonical", "reason"]),
                 width="stretch")
