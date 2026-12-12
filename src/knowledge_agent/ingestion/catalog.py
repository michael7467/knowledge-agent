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

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

from knowledge_agent.config import settings

MAX_CHARS = 3000
OVERLAP_CHARS = 300
MIN_CHARS = 200
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")


@dataclass
class Chunk:
    section: str
    text: str


def entities_for(rel_path: str, sections: dict[str, list[str]], default: str,
                 components: dict[str, str] | None = None) -> list[str]:
    if rel_path in sections:
        return sections[rel_path]
    stem = rel_path.rsplit("/", 1)[-1].removesuffix(".md").lower()
    hits = [name for name in (components or {}) if name in stem]
    if hits:
        return [components[max(hits, key=len)]]
    matches = [k for k in sections if k.endswith("/") and rel_path.startswith(k)]
    if matches:
        return sections[max(matches, key=len)]
    return [default]


def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    title = ""
    path: list[str] = []
    sections: list[tuple[str, str]] = []
    buf: list[str] = []
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(p for p in path if p) or title or "Intro", body))
        buf.clear()

    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if not m:
            buf.append(line)
            continue
        level, text = len(m.group(1)), m.group(2)
        if level == 1:
            flush()
            title = title or text
            path = []
        else:
            flush()
            path = (path + [""])[:level - 2] + [text]
        buf.append(line)
    flush()
    return title, sections


def cut_long(body: str) -> list[str]:
    if len(body) <= MAX_CHARS:
        return [body]
    pieces, current = [], ""
    for para in body.split("\n\n"):
        if current and len(current) + len(para) + 2 > MAX_CHARS:
            pieces.append(current.strip())
            current = current[-OVERLAP_CHARS:]
        current += para + "\n\n"
        while len(current) > MAX_CHARS:
            pieces.append(current[:MAX_CHARS].strip())
            current = current[MAX_CHARS - OVERLAP_CHARS:]
    if current.strip():
        pieces.append(current.strip())
    return pieces


def merge_tiny(sections: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    pending_name, pending = "", ""
    for section, body in sections:
        if pending:
            section = f"{pending_name}, {section}" if pending_name != section else section
            body = f"{pending}\n\n{body}"
            pending_name, pending = "", ""
        if len(body) < MIN_CHARS:
            pending_name, pending = section, body
            continue
        merged.append((section, body))
    if pending:
        if merged:
            section, body = merged[-1]
            merged[-1] = (f"{section}, {pending_name}", f"{body}\n\n{pending}")
        else:
            merged.append((pending_name, pending))
    return merged


FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def strip_front_matter(markdown: str) -> tuple[dict[str, str], str]:
    m = FRONT_MATTER.match(markdown)
    if not m:
        return {}, markdown
    meta = {}
    for line in m.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and not line.startswith((" ", "\t", "-")):
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, markdown[m.end():]


def chunk_file(markdown: str, fallback_title: str) -> tuple[str, list[Chunk]]:
    meta, markdown = strip_front_matter(markdown)
    title, sections = split_sections(markdown)
    title = meta.get("title") or title or fallback_title
    chunks = []
    for section, body in merge_tiny(sections):
        for piece in cut_long(body):

            chunks.append(Chunk(section, f"{title} | {section}\n\n{piece}"))
    return title, chunks


def load(force: bool = False) -> None:
    cfg = settings.load_sources()["docs"]
    docs_dir = Path(cfg["repo"]) / "docs"
    sections = cfg.get("sections", {})
    default = cfg["default_entity"]

    files = sorted(docs_dir.rglob("*.md"))
    if not files:
        sys.exit(f"No .md files under {docs_dir}")

    n_docs = n_skipped = n_chunks = 0
    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT entity_ref, kind FROM nodes")
        rows = cur.fetchall()
        known = {r[0] for r in rows}
        components = {ref.split("/", 1)[1].lower(): ref for ref, kind in rows if kind.lower() == "component"}
        unknown: set[str] = set()

        for f in files:
            rel = f.relative_to(docs_dir).as_posix()
            text = f.read_text(encoding="utf-8")
            digest = hashlib.sha256(text.encode()).hexdigest()
            refs = entities_for(rel, sections, default, components)
            unknown |= set(refs) - known

            cur.execute("SELECT id, content_hash FROM documents WHERE path = %s", (f"docs/{rel}",))
            row = cur.fetchone()
            if row and row[1] == digest and not force:
                n_skipped += 1
                continue

            title, chunks = chunk_file(text, f.stem.replace("-", " "))
            cur.execute(
                """INSERT INTO documents (entity_ref, path, title, content_hash)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (path) DO UPDATE
                     SET entity_ref = EXCLUDED.entity_ref, title = EXCLUDED.title,
                         content_hash = EXCLUDED.content_hash
                   RETURNING id""",
                (refs[0], f"docs/{rel}", title, digest),
            )
            doc_id = cur.fetchone()[0]
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

            for i, c in enumerate(chunks):
                cur.execute(
                    """INSERT INTO chunks (document_id, entity_ref, section, chunk_index, text)
                       VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                    (doc_id, refs[0], c.section, i, c.text),
                )
                chunk_id = cur.fetchone()[0]
                cur.executemany(
                    "INSERT INTO chunk_entities (chunk_id, entity_ref) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    [(chunk_id, r) for r in refs],
                )
            n_docs += 1
            n_chunks += len(chunks)
            print(f"  {rel}: {len(chunks)} chunks -> {', '.join(refs)}")

        conn.commit()

    print(f"\nLoaded {n_docs} files, {n_chunks} chunks. Skipped {n_skipped} unchanged.")
    if unknown:
        print("WARNING: these refs are not in nodes (check names in Backstage / sources.yaml):")
        for r in sorted(unknown):
            print("   ", r)


if __name__ == "__main__":
    load(force="--force" in sys.argv)
