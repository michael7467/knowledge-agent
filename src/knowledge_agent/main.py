import uuid

import structlog

from knowledge_agent.config import settings
from knowledge_agent.graph.model import build_graph
from knowledge_agent.graph.store import GraphStore
from knowledge_agent.ingestion.catalog_files import load_entities
from knowledge_agent.observability import configure_logging, step
from knowledge_agent.ingestion.techdocs import load_techdocs

def main() -> None:
    configure_logging(settings.log_level, settings.log_json)
    structlog.contextvars.bind_contextvars(run_id=uuid.uuid4().hex[:8])
    log = structlog.get_logger()

    with step("ingest", source=str(settings.catalog_path)):
        with step("load_catalog") as result:
            entities = load_entities(settings.catalog_path)
            result["entities"] = len(entities)

        with step("build_graph") as result:
            nodes, edges = build_graph(entities)
            result.update(nodes=len(nodes), edges=len(edges))

        with step("load_techdocs") as result:
            documents = load_techdocs(settings.techdocs_path)
            result.update(documents=len(documents), chunks=sum(len(d.chunks) for d in documents))

        known = {n.ref for n in nodes}
        orphans = [d.id for d in documents if d.entity_ref not in known]
        if orphans:
            log.warning("techdocs.unknown_entity", documents=orphans)

        missing = sorted({e.target for e in edges} - {n.ref for n in nodes})
        if missing:
            log.warning("graph.missing_entities", refs=missing)

        with GraphStore(
            settings.neo4j_uri,
            settings.neo4j_user,
            settings.neo4j_password.get_secret_value(),
        ) as store:
            with step("write_neo4j") as result:
                store.setup()
                store.clear()
                store.write_nodes(nodes)
                store.write_edges(edges)
                store.write_documents(documents)
                result["nodes"], result["relationships"] = store.count()