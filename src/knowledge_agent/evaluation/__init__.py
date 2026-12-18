"""Evaluation: candidate question generation and verification against
authoritative sources (Catalog API, TechDocs) — never against LightRAG's
own output, to avoid evaluating the system against its own mistakes."""


"""Candidate question generation. Two strategies, same output shape:
doc-text based (grounded in raw TechDocs) and graph based (grounded in
LightRAG's own extracted entities/relationships).

Output is always a DRAFT for expert review — never the final golden dataset.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache


@dataclass(frozen=True)
class CandidateQuestion:
    question: str
    reference_answer: str
    category: str
    source: str  # file path, or "entity_a -> entity_b" for graph-based
    verified: bool = False


class QuestionGenerator(Protocol):
    async def generate(self) -> list[CandidateQuestion]:
        ...


_DOC_PROMPT = """You are generating evaluation questions for a technical Q&A system.
Below is a TechDocs page. Generate up to 2 candidate questions a platform engineer
might realistically ask, answerable ONLY from this text, each tagged with one category
from: ownership_dependency, data_flow, documentation.

Extract the reference answer as a direct quote or close paraphrase from THIS
document only. Do not invent facts.

Return strict JSON: a list of objects with fields
"question", "reference_answer", "category".

Document ({source_file}):
---
{content}
---
"""


class DocTextQuestionGenerator:
    """Generates candidates from raw TechDocs content."""

    def __init__(self, docs_root: Path) -> None:
        self._docs_root = docs_root

    async def generate(self) -> list[CandidateQuestion]:
        candidates: list[CandidateQuestion] = []
        for path in sorted(self._docs_root.rglob("*.md")):
            content = path.read_text(encoding="utf-8")
            if len(content.strip()) < 200:
                continue  # skip near-empty stub pages

            prompt = _DOC_PROMPT.format(
                source_file=str(path.relative_to(self._docs_root)),
                content=content[:6000],
            )
            raw = await openai_complete_if_cache(
                os.getenv("LLM_MODEL", "gpt-4o-mini"),
                prompt,
                api_key=os.getenv("LLM_API_KEY"),
                base_url=os.getenv("LLM_BASE_URL"),
            )
            for item in _parse_json_items(raw):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category=item["category"],
                        source=str(path.relative_to(self._docs_root)),
                    )
                )
        return candidates


_GRAPH_PROMPT = """Given this relationship extracted from technical documentation:

Entity A: {src} ({src_desc})
Entity B: {tgt} ({tgt_desc})
Relationship: {rel_desc}

Write ONE realistic question a platform engineer might ask that this relationship
answers (ownership, dependency, or data flow), and the reference answer using
ONLY the relationship info above. Tag it with a category:
"ownership_dependency", "data_flow", or "multi_hop".

Return strict JSON: {{"question": "...", "reference_answer": "...", "category": "..."}}
"""


class GraphQuestionGenerator:
    """Generates candidates from LightRAG's own extracted knowledge graph."""

    def __init__(self, rag: LightRAG, max_nodes: int = 1000) -> None:
        self._rag = rag
        self._max_nodes = max_nodes

    async def generate(self) -> list[CandidateQuestion]:
        kg = await self._rag.chunk_entity_relation_graph.get_knowledge_graph(
            node_label="*", max_nodes=self._max_nodes
        )
        candidates: list[CandidateQuestion] = []
        for edge in kg.edges:
            src_node = await self._rag.chunk_entity_relation_graph.get_node(edge.source) or {}
            tgt_node = await self._rag.chunk_entity_relation_graph.get_node(edge.target) or {}

            prompt = _GRAPH_PROMPT.format(
                src=edge.source,
                src_desc=src_node.get("description", ""),
                tgt=edge.target,
                tgt_desc=tgt_node.get("description", ""),
                rel_desc=getattr(edge, "description", ""),
            )
            raw = await openai_complete_if_cache(
                os.getenv("LLM_MODEL", "gpt-4o-mini"),
                prompt,
                api_key=os.getenv("LLM_API_KEY"),
                base_url=os.getenv("LLM_BASE_URL"),
            )
            for item in _parse_json_items(raw, single_object_ok=True):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category=item["category"],
                        source=f"{edge.source} -> {edge.target}",
                    )
                )
        return candidates


def _parse_json_items(raw: str, single_object_ok: bool = False) -> list[dict]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return parsed
    if single_object_ok and isinstance(parsed, dict):
        return [parsed]
    return []


@dataclass
class CandidateSet:
    candidates: list[CandidateQuestion] = field(default_factory=list)

    def extend_from(self, new_items: list[CandidateQuestion]) -> None:
        self.candidates.extend(new_items)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([c.__dict__ for c in self.candidates], indent=2),
            encoding="utf-8",
        )






"""Verification: cross-checks candidate answers against authoritative
sources (live Catalog API, original TechDocs) — never against LightRAG's
own output, so evaluation stays independent of the system under test.

NOT YET WIRED UP: CatalogVerifier depends on the get_entity/query_relationships
Catalog API tools described in the RFC (section 3.2, item 3), which don't
exist yet. This file defines the shape so IngestionPipeline-style wiring is
a drop-in once those tools are built — it is not runnable as-is.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from platform_tooling_rag.evaluation.generators import CandidateQuestion


@dataclass(frozen=True)
class VerificationResult:
    candidate: CandidateQuestion
    verified: bool
    verification_source: str  # e.g. "catalog_api" or "techdocs"
    note: str = ""


class Verifier(Protocol):
    async def verify(self, candidate: CandidateQuestion) -> VerificationResult:
        ...


class CatalogVerifier:
    """Cross-checks ownership/dependency/consumer candidates against the
    live Backstage Catalog API. Requires a catalog client with get_entity
    and query_relationships methods — placeholder until those tools exist."""

    def __init__(self, catalog_client) -> None:  # type: ignore[no-untyped-def]
        self._catalog_client = catalog_client

    async def verify(self, candidate: CandidateQuestion) -> VerificationResult:
        raise NotImplementedError(
            "CatalogVerifier needs get_entity/query_relationships tools, "
            "per RFC section 3.2 item 3 — not yet built."
        )


class TechDocsVerifier:
    """Cross-checks documentation-category candidates against the original
    TechDocs text, flagging for human confirmation rather than auto-passing."""

    async def verify(self, candidate: CandidateQuestion) -> VerificationResult:
        # A real implementation would re-fetch the source file and do a
        # containment/similarity check; for now this always defers to a human.
        return VerificationResult(
            candidate=candidate,
            verified=False,
            verification_source="techdocs",
            note="Needs manual confirmation against source TechDocs page.",
        )
