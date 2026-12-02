"""Build the graph (networkx) and the interactive force-directed view (pyvis / vis-network)."""

from __future__ import annotations

import html
from collections import defaultdict

import networkx as nx
from pyvis.network import Network

from kg import ontology


def to_networkx(triples: list[dict]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for t in triples:
        g.add_node(t["subject"], cls=t.get("subject_type"))
        g.add_node(t["object"], cls=t.get("object_type"))
        g.add_edge(t["subject"], t["object"], relation=t["relation"], paragraph=t.get("paragraph"))
    return g


def node_facts(triples: list[dict]) -> dict[str, list[str]]:
    facts = defaultdict(list)
    for t in triples:
        line = f"{t['subject']} --{t['relation']}--> {t['object']}"
        facts[t["subject"]].append(line)
        facts[t["object"]].append(line)
    return facts


def pyvis_html(triples: list[dict], height: str = "620px") -> str:
    """A standalone HTML page: drag nodes, zoom, hover a node to see its class and facts."""
    net = Network(height=height, width="100%", directed=True, cdn_resources="remote")
    g = to_networkx(triples)
    facts = node_facts(triples)
    for node, data in g.nodes(data=True):
        cls = data.get("cls") or "unknown"
        tip = f"{node}\nclass: {cls}\n\n" + "\n".join(facts[node])
        net.add_node(node, label=node, title=tip, color=ontology.colour(data.get("cls")),
                     size=12 + 4 * g.degree(node), font={"size": 16})
    for s, o, data in g.edges(data=True):
        net.add_edge(s, o, label=data["relation"], title=data["relation"],
                     font={"size": 11, "align": "middle"}, color="#9a9a9a")
    net.force_atlas_2based(gravity=-60, spring_length=140)  # force-directed layout
    net.toggle_physics(True)
    return net.generate_html()


def notebook_view(triples: list[dict], height: int = 560):
    """Show the pyvis graph inside Jupyter or Colab (an iframe with the page inline)."""
    import warnings

    from IPython.display import HTML

    warnings.filterwarnings("ignore", message="Consider using IPython.display.IFrame")
    page = pyvis_html(triples, height=f"{height - 20}px")
    return HTML(f'<iframe srcdoc="{html.escape(page)}" width="100%" height="{height}" '
                'style="border:1px solid #ddd"></iframe>')


def legend_html() -> str:
    items = "".join(
        f'<span style="display:inline-block;margin:0 12px 4px 0">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
        f'background:{c};margin-right:4px;vertical-align:middle"></span>{name}</span>'
        for name, (_, c) in ontology.CLASSES.items()
    )
    return f'<div style="font-size:14px">{items}</div>'
