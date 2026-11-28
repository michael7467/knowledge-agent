from knowledge_agent.config import settings
from knowledge_agent.graph.model import build_graph
from knowledge_agent.graph.store import GraphStore
from knowledge_agent.ingestion.catalog_files import load_entities


def main() -> None:
    entities = load_entities(settings.catalog_path)
    nodes, edges = build_graph(entities)

    with GraphStore(
        settings.neo4j_uri,
        settings.neo4j_user,
        settings.neo4j_password.get_secret_value(),
    ) as store:
        store.setup()
        store.clear()
        store.write_nodes(nodes)
        store.write_edges(edges)
        node_count, rel_count = store.count()

    print(f"Wrote {node_count} nodes and {rel_count} relationships to Neo4j")