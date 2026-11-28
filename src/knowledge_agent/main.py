from collections import Counter
from pathlib import Path

from knowledge_agent.graph.model import build_graph
from knowledge_agent.ingestion.catalog_files import load_entities


def main() -> None:
    entities = load_entities(Path("data/catalog"))
    nodes, edges = build_graph(entities)

    print(f"Nodes: {len(nodes)}")
    print(f"Edges: {len(edges)}")
    for relation, count in Counter(e.type for e in edges).most_common():
        print(f"  {relation}: {count}")

    known = {n.ref for n in nodes}
    missing = sorted({e.target for e in edges if e.target not in known})
    print(f"Missing entities: {missing}")

    print()
    for edge in edges:
        if "artist-lookup" in edge.source or "artist-lookup" in edge.target:
            print(f"  {edge.source} -[{edge.type}]-> {edge.target}")