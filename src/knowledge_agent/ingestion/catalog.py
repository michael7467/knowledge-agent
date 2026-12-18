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

import argparse
from dataclasses import dataclass

import httpx
import psycopg

from knowledge_agent.config import settings
from knowledge_agent.ingestion.embed_chunks import embed, to_pgvector

CANDIDATES = 40
RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    path: str
    section: str
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


VECTOR_SQL = """
    SELECT c.id
    FROM chunks c
    WHERE c.embedding IS NOT NULL
      AND (%(entity)s::text IS NULL OR EXISTS (
            SELECT 1 FROM chunk_entities ce WHERE ce.chunk_id = c.id AND ce.entity_ref = %(entity)s))
    ORDER BY c.embedding <=> %(vec)s::vector
    LIMIT %(limit)s
"""

KEYWORD_SQL = """
    SELECT c.id
    FROM chunks c, websearch_to_tsquery('english', %(query)s) q
    WHERE to_tsvector('english', c.text) @@ q
      AND (%(entity)s::text IS NULL OR EXISTS (
            SELECT 1 FROM chunk_entities ce WHERE ce.chunk_id = c.id AND ce.entity_ref = %(entity)s))
    ORDER BY ts_rank_cd(to_tsvector('english', c.text), q) DESC
    LIMIT %(limit)s
"""

DETAILS_SQL = """
    SELECT c.id, d.path, c.section, c.text
    FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE c.id = ANY(%s)
"""


def embed_query(text: str) -> list[float]:
    key = settings.llm_api_key.get_secret_value()
    headers = {"Authorization": f"Bearer {key}"} if settings.llm_auth_header == "Authorization" \
        else {settings.llm_auth_header: key}
    with httpx.Client(base_url=settings.llm_base_url, headers=headers, timeout=30) as client:
        return embed(client, [text])[0]


def search(query: str, k: int = 5, entity: str | None = None) -> list[Hit]:
    vec = to_pgvector(embed_query(query))
    params = {"query": query, "vec": vec, "entity": entity, "limit": CANDIDATES}

    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute(VECTOR_SQL, params)
        vector_ids = [r[0] for r in cur.fetchall()]
        cur.execute(KEYWORD_SQL, params)
        keyword_ids = [r[0] for r in cur.fetchall()]

        v_rank = {cid: i + 1 for i, cid in enumerate(vector_ids)}
        k_rank = {cid: i + 1 for i, cid in enumerate(keyword_ids)}
        scores = {
            cid: sum(1 / (RRF_K + r[cid]) for r in (v_rank, k_rank) if cid in r)
            for cid in set(v_rank) | set(k_rank)
        }
        top = sorted(scores, key=scores.get, reverse=True)[:k]

        cur.execute(DETAILS_SQL, (top,))
        details = {r[0]: r[1:] for r in cur.fetchall()}

    return [
        Hit(cid, *details[cid], score=scores[cid], vector_rank=v_rank.get(cid), keyword_rank=k_rank.get(cid))
        for cid in top
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid search over the docs")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--entity", help="e.g. component:default/rag-sync")
    args = parser.parse_args()

    for i, h in enumerate(search(args.query, args.k, args.entity), 1):
        print(f"\n#{i}  score={h.score:.4f}  vector={h.vector_rank}  keyword={h.keyword_rank}")
        print(f"    {h.path}  [{h.section}]")
        print("    " + h.text[:300].replace("\n", " "))


if __name__ == "__main__":
    main()





"""Document sources: where ingestable content comes from."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol


@dataclass(frozen=True)
class RawDocument:
    """A document before sanitization, tagged with its catalog reference."""
    text: str
    source_path: Path
    entity_ref: str  # e.g. "component:default/gdm-ingestor"


class DocumentSource(Protocol):
    """Anything that can yield raw documents for ingestion."""

    def iter_documents(self) -> Iterator[RawDocument]:
        ...


class TechDocsSource:
    """Reads markdown TechDocs from a local mirror of the catalog's docs tree."""

    def __init__(self, docs_root: Path) -> None:
        self._docs_root = docs_root

    def iter_documents(self) -> Iterator[RawDocument]:
        for path in sorted(self._docs_root.rglob("*.md")):
            rel = path.relative_to(self._docs_root)
            entity_ref = (
                f"component:default/{rel.parts[0]}"
                if len(rel.parts) > 1
                else "component:default/unknown"
            )
            yield RawDocument(
                text=path.read_text(encoding="utf-8"),
                source_path=path,
                entity_ref=entity_ref,
            )
