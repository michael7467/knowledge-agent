from typing import Protocol

from knowledge_agent.config import Settings
from knowledge_agent.ingestion.catalog_api import BackstageApiSource
from knowledge_agent.ingestion.catalog_files import FileCatalogSource


class CatalogSource(Protocol):
    def entities(self) -> list[dict]: ...


def catalog_source(settings: Settings) -> CatalogSource:
    if settings.catalog_source == "api":
        return BackstageApiSource(settings.backstage_url, settings.backstage_token.get_secret_value())
    return FileCatalogSource(settings.catalog_path)



"""Fetch entity-system from the Backstage Catalog API, save a snapshot,
and load nodes + edges into PostgreSQL."""
import json
from pathlib import Path

import httpx
import psycopg

from knowledge_agent.config import settings

SNAPSHOT = Path("data/raw/catalog/snapshot.json")

# Keep one direction only (the inverse types are duplicates of these)
RELATIONS = {
    "partOf": "PART_OF",
    "ownedBy": "OWNED_BY",
    "dependsOn": "DEPENDS_ON",
    "providesApi": "PROVIDES_API",
    "consumesApi": "CONSUMES_API",
}


def ref(e: dict) -> str:
    m = e["metadata"]
    return f'{e["kind"].lower()}:{m.get("namespace", "default")}/{m["name"]}'


def fetch() -> list[dict]:
    base = settings.backstage_url.rstrip("/") + "/api/catalog"
    headers = {"Authorization": f"Bearer {settings.backstage_token}"}
    system_ref = settings.load_sources()["backstage"]["system"]   # system:default/entity-system
    kind, rest = system_ref.split(":")
    ns, name = rest.split("/")

    with httpx.Client(headers=headers, timeout=30) as c:
        system = c.get(f"{base}/entities/by-name/{kind}/{ns}/{name}").raise_for_status().json()
        # everything that is part of the system (components + APIs)
        parts = c.get(f"{base}/entities",
                      params={"filter": f"relations.partOf={system_ref}"}).raise_for_status().json()
        # the domain and the owner group, found in the system's relations
        extra = []
        for r in system.get("relations", []):
            if r["type"] in ("partOf", "ownedBy"):
                k, rest = r["targetRef"].split(":")
                n_ns, n_name = rest.split("/")
                extra.append(c.get(f"{base}/entities/by-name/{k}/{n_ns}/{n_name}")
                              .raise_for_status().json())

    entities = [system, *parts, *extra]
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(entities, indent=2), encoding="utf-8")
    print(f"Fetched {len(entities)} entities -> {SNAPSHOT}")
    return entities


def load(entities: list[dict]) -> None:
    known = {ref(e) for e in entities}
    nodes, edges = [], []
    for e in entities:
        m, spec = e["metadata"], e.get("spec", {}) or {}
        nodes.append((ref(e), e["kind"], m["name"], m.get("title"), m.get("description"),
                      spec.get("owner"),
                      json.dumps({"type": spec.get("type"), "lifecycle": spec.get("lifecycle"),
                                  "tags": m.get("tags", []),
                                  "annotations": m.get("annotations", {})})))
        for r in e.get("relations", []):
            rel = RELATIONS.get(r["type"])
            if rel and r["targetRef"] in known:        # only edges between loaded entities
                edges.append((ref(e), rel, r["targetRef"]))

    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO nodes (entity_ref, kind, name, title, description, owner, metadata)
               VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (entity_ref) DO UPDATE SET kind=EXCLUDED.kind, name=EXCLUDED.name,
                 title=EXCLUDED.title, description=EXCLUDED.description,
                 owner=EXCLUDED.owner, metadata=EXCLUDED.metadata, updated_at=now()""", nodes)
        cur.executemany(
            """INSERT INTO edges (source_ref, relation, target_ref, origin)
               VALUES (%s,%s,%s,'catalog') ON CONFLICT DO NOTHING""", edges)
    print(f"Loaded {len(nodes)} nodes and {len(edges)} edges.")


if __name__ == "__main__":
    load(fetch())



from __future__ import annotations

import re

import psycopg

from knowledge_agent.config import settings

GRAPH = "catalog"


def q(value) -> str:
    if isinstance(value, (int, float)):
        return str(value)
    s = str(value).replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ").replace("$$", "$ $")
    return f"'{s}'"


def props(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {q(v)}" for k, v in d.items() if v not in (None, "")) + "}"


def label(text: str) -> str:
    return re.sub(r"\W", "_", text)


def cypher(cur, query: str) -> None:
    cur.execute(f"SELECT * FROM cypher('{GRAPH}', $$ {query} $$) AS (a agtype)")


def reset_graph(cur) -> None:
    cur.execute("LOAD 'age'")
    cur.execute('SET search_path = ag_catalog, "$user", public')
    cur.execute("SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s", (GRAPH,))
    if cur.fetchone():
        cur.execute("SELECT drop_graph(%s, true)", (GRAPH,))
    cur.execute("SELECT create_graph(%s)", (GRAPH,))


def add_entities(cur) -> int:
    cur.execute("""
        SELECT entity_ref, kind, name, title, description, owner,
               metadata->>'type', metadata->>'lifecycle'
        FROM public.nodes
    """)
    rows = cur.fetchall()
    for ref, kind, name, title, description, owner, type_, lifecycle in rows:
        p = props({
            "entity_ref": ref, "name": name, "title": title, "description": description,
            "owner": owner, "type": type_, "lifecycle": lifecycle,
        })
        cypher(cur, f"CREATE (:{label(kind)} {p})")
    return len(rows)


def add_edges(cur) -> int:
    cur.execute("SELECT source_ref, relation, target_ref, origin, confidence FROM public.edges")
    rows = cur.fetchall()
    for source, relation, target, origin, confidence in rows:
        p = props({"origin": origin, "confidence": float(confidence) if confidence is not None else None})
        cypher(cur, f"MATCH (a {{entity_ref: {q(source)}}}), (b {{entity_ref: {q(target)}}}) "
                    f"CREATE (a)-[:{label(relation)} {p}]->(b)")
    return len(rows)


def add_documents(cur) -> tuple[int, int]:
    cur.execute("""
        SELECT d.id, d.path, d.title, count(DISTINCT c.id), array_agg(DISTINCT ce.entity_ref)
        FROM public.documents d
        JOIN public.chunks c ON c.document_id = d.id
        JOIN public.chunk_entities ce ON ce.chunk_id = c.id
        GROUP BY d.id, d.path, d.title
    """)
    docs = cur.fetchall()
    links = 0
    for doc_id, path, title, n_chunks, refs in docs:
        p = props({"doc_id": doc_id, "name": path, "title": title or path, "chunks": n_chunks})
        cypher(cur, f"CREATE (:Document {p})")
        for ref in refs:
            cypher(cur, f"MATCH (d:Document {{doc_id: {doc_id}}}), (e {{entity_ref: {q(ref)}}}) "
                        f"CREATE (d)-[:DOCUMENTS]->(e)")
            links += 1
    return len(docs), links


def main() -> None:
    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        reset_graph(cur)
        n_nodes = add_entities(cur)
        n_edges = add_edges(cur)
        n_docs, n_links = add_documents(cur)
        conn.commit()
    print(f"AGE graph '{GRAPH}' rebuilt: {n_nodes} entities, {n_edges} edges, "
          f"{n_docs} documents, {n_links} DOCUMENTS links")


if __name__ == "__main__":
    main()
