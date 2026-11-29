import sys
import uuid

import structlog

from knowledge_agent.config import settings
from knowledge_agent.graph.model import build_graph
from knowledge_agent.graph.store import GraphStore
from knowledge_agent.ingestion.catalog import catalog_source
from knowledge_agent.ingestion.techdocs import load_techdocs
from knowledge_agent.observability import configure_logging, step
from knowledge_agent.retrieval.embeddings import Embedder


def _start():
    configure_logging(settings.log_level, settings.log_json)
    structlog.contextvars.bind_contextvars(run_id=uuid.uuid4().hex[:8])
    return structlog.get_logger()


def _store() -> GraphStore:
    return GraphStore(
        settings.neo4j_uri,
        settings.neo4j_user,
        settings.neo4j_password.get_secret_value(),
    )


def ingest() -> None:
    log = _start()
    embedder = Embedder(settings.embedding_model, settings.model_cache)

    with step("ingest", source=str(settings.catalog_source)):
        with step("load_catalog", source=settings.catalog_source) as result:
            entities = catalog_source(settings).entities()
            result["entities"] = len(entities)

        with step("build_graph") as result:
            nodes, edges = build_graph(entities)
            result.update(nodes=len(nodes), edges=len(edges))

        known = {n.ref for n in nodes}
        missing = sorted({e.target for e in edges} - known)
        if missing:
            log.warning("graph.missing_entities", refs=missing)

        with step("load_techdocs") as result:
            documents = load_techdocs(settings.techdocs_path)
            result.update(documents=len(documents), chunks=sum(len(d.chunks) for d in documents))

        orphans = [d.id for d in documents if d.entity_ref not in known]
        if orphans:
            log.warning("techdocs.unknown_entity", documents=orphans)

        with step("embed_chunks", model=settings.embedding_model) as result:
            pairs = [(d, c) for d in documents for c in d.chunks]
            texts = [f"{d.title} - {c.heading}\n{c.text}" for d, c in pairs]
            for (_, chunk), vector in zip(pairs, embedder.embed_documents(texts)):
                chunk.embedding = vector
            result["chunks"] = len(pairs)

        with _store() as store, step("write_neo4j") as result:
            store.setup(settings.embedding_dimensions)
            store.clear()
            store.write_nodes(nodes)
            store.write_edges(edges)
            store.write_documents(documents)
            result["nodes"], result["relationships"] = store.count()


def search() -> None:
    _start()
    question = " ".join(sys.argv[1:])
    if not question:
        print('Usage: ka-search "your question"')
        return

    embedder = Embedder(settings.embedding_model, settings.model_cache)
    with _store() as store, step("search", question=question) as result:
        hits = store.search_chunks(embedder.embed_query(question), k=3)
        result["hits"] = len(hits)

    for hit in hits:
        print(f"\n[{hit['score']:.3f}] {hit['entity']} > {hit['document']} > {hit['heading']}")
        print(hit["text"])
        print(f"source: {hit['id']}")