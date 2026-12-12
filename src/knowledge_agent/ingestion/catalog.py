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




backstage:
  system: system:default/entity-system

docs:
  repo: data/raw/repos/entity-system
  branch: develop
  mkdocs: mkdocs.yml
  default_entity: system:default/entity-system
  sections:
    core/:                           [component:default/entity-system-core]
    match/:                          [component:default/entity-system-match]
    gdm-ingestor/:                   [component:default/gdm-ingestor, component:default/gdm-ingestor-v1]
    gdm-data-ingestor/:              [component:default/gdm-data-ingestor, component:default/gdm-data-ingestor-v1]
    rag-sync/:                       [component:default/rag-sync]
    rfcs/ingestion-v1/:              [component:default/gdm-ingestor-v1, component:default/gdm-data-ingestor-v1]
    runbooks/rag-sync-alerts/:       [component:default/rag-sync]
    runbooks/match-alerts/:          [component:default/entity-system-match]
    runbooks/ingestion-alerts/:      [component:default/gdm-ingestor, component:default/gdm-data-ingestor]
    runbooks/pod-health-alerts/core.md:              [component:default/entity-system-core]
    runbooks/pod-health-alerts/match.md:             [component:default/entity-system-match]
    runbooks/pod-health-alerts/gdm-ingestor.md:      [component:default/gdm-ingestor]
    runbooks/pod-health-alerts/gdm-data-ingestor.md: [component:default/gdm-data-ingestor]
