kg = await rag.chunk_entity_relation_graph.get_knowledge_graph(node_label="*", max_nodes=5)
edge = kg.edges[0]
print(edge.__dict__ if hasattr(edge, "__dict__") else edge)
node = await rag.chunk_entity_relation_graph.get_node(edge.source)
print(node)


"""Entrypoint: generates a DRAFT candidate evaluation set spanning all four
of LightRAG's query modes (naive, local, global, hybrid), from both TechDocs
text and LightRAG's own extracted knowledge graph.

This is NOT the golden dataset — it is unverified candidates for expert
review (see evaluation/generators.py module docstring). Verification against
authoritative sources (Catalog API, TechDocs) happens separately, per
evaluation/verification.py, once those tools exist.

Four generators, each targeting one query mode so later evaluation can test
whether that mode actually answers its candidates correctly:
  - DocTextQuestionGenerator  -> naive  (one document, one fact)
  - GraphQuestionGenerator    -> local  (one graph edge)
  - MultiHopQuestionGenerator -> hybrid (two chained edges, genuine multi-hop)
  - HubQuestionGenerator      -> global (one hub entity's several relationships)

Cost control: the graph-based generators sample edges/chains/hubs BEFORE
making any LLM call (not after), so cost scales with your target counts,
not with the full graph size. Doc-text candidates are cheap enough (one call
per source document) that they're generated in full, then stratified-sampled
down to their target afterward for even coverage across docs/ subfolders.

Usage:
    uv run python -m platform_tooling_rag.scripts.generate_eval_set
    uv run python -m platform_tooling_rag.scripts.generate_eval_set --max-candidates 200
    uv run python -m platform_tooling_rag.scripts.generate_eval_set \\
        --naive-count 50 --local-count 50 --hybrid-count 70 --global-count 30
    uv run python -m platform_tooling_rag.scripts.generate_eval_set --skip-doc-text
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Sequence

from dotenv import load_dotenv

from platform_tooling_rag.evaluation.generators import (
    CandidateQuestion,
    CandidateSet,
    DocTextQuestionGenerator,
    GraphQuestionGenerator,
    HubQuestionGenerator,
    MultiHopQuestionGenerator,
)
from platform_tooling_rag.rag.engine import build_rag

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DOCS_PATH = ROOT / "data" / "raw" / "repos" / "entity-system" / "docs"
WORKING_DIR = ROOT / "data" / "lightrag_workdir"
OUTPUT_PATH = ROOT / "data" / "eval" / "candidate_questions.json"

_VALID_CATEGORIES = {
    "ownership_dependency",
    "data_flow",
    "documentation",
    "multi_hop",
}
_MIN_ANSWER_CHARS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-root", type=Path, default=DOCS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=1000,
        help="Max graph nodes pulled from LightRAG for the graph-based generators "
        "(default: %(default)s). Edges/chains/hubs are then sampled down from "
        "this subgraph BEFORE any LLM call.",
    )
    parser.add_argument("--naive-count", type=int, default=50, help="Target doc-text (naive) candidates.")
    parser.add_argument("--local-count", type=int, default=50, help="Target single-edge (local) candidates.")
    parser.add_argument("--hybrid-count", type=int, default=70, help="Target 2-hop chain (hybrid) candidates.")
    parser.add_argument("--global-count", type=int, default=30, help="Target hub-based (global) candidates.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=200,
        help="Final safety cap after combining all buckets (default: %(default)s). "
        "Pass 0 for no cap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-doc-text", action="store_true")
    parser.add_argument("--skip-local", action="store_true")
    parser.add_argument("--skip-hybrid", action="store_true")
    parser.add_argument("--skip-global", action="store_true")
    return parser.parse_args()


def _sanity_filter(candidates: list[CandidateQuestion]) -> list[CandidateQuestion]:
    """Drop obviously-broken candidates. Cannot certify a candidate is
    *good* -- only that it's not obvious junk. Real quality judgment still
    needs a human reviewer (output here is always a DRAFT)."""
    kept: list[CandidateQuestion] = []
    seen_questions: set[str] = set()
    dropped = 0
    for c in candidates:
        question = (c.question or "").strip()
        answer = (c.reference_answer or "").strip()
        category = (c.category or "").strip()

        if not question or not answer:
            dropped += 1
            continue
        if len(answer) < _MIN_ANSWER_CHARS:
            dropped += 1
            continue
        if category not in _VALID_CATEGORIES:
            dropped += 1
            continue
        if question.strip().lower() == answer.strip().lower():
            dropped += 1
            continue
        key = question.strip().lower()
        if key in seen_questions:
            dropped += 1
            continue
        seen_questions.add(key)
        kept.append(c)

    if dropped:
        logger.info("    sanity filter dropped %d/%d", dropped, len(candidates))
    return kept


def _stratified_sample(
    candidates: Sequence[CandidateQuestion],
    group_key: Callable[[CandidateQuestion], str],
    limit: int,
    rng: random.Random,
) -> list[CandidateQuestion]:
    if limit <= 0 or not candidates:
        return []
    groups: dict[str, list[CandidateQuestion]] = defaultdict(list)
    for c in candidates:
        groups[group_key(c)].append(c)
    for group in groups.values():
        rng.shuffle(group)

    order = list(groups.keys())
    rng.shuffle(order)
    iterators = {key: iter(groups[key]) for key in order}

    selected: list[CandidateQuestion] = []
    active = list(order)
    while active and len(selected) < limit:
        for key in list(active):
            try:
                selected.append(next(iterators[key]))
            except StopIteration:
                active.remove(key)
                continue
            if len(selected) >= limit:
                break
    return selected


def _doc_text_group(candidate: CandidateQuestion) -> str:
    parts = Path(candidate.source).parts
    return parts[0] if parts else "misc"


async def main() -> None:
    args = parse_args()
    WORKING_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    final_by_mode: dict[str, list[CandidateQuestion]] = {
        "naive": [],
        "local": [],
        "hybrid": [],
        "global": [],
    }

    if not args.skip_doc_text and args.naive_count > 0:
        logger.info("Generating naive (doc-text) candidates from %s ...", args.docs_root)
        doc_gen = DocTextQuestionGenerator(args.docs_root)
        raw_doc = _sanity_filter(await doc_gen.generate())
        final_by_mode["naive"] = _stratified_sample(raw_doc, _doc_text_group, args.naive_count, rng)
        logger.info("  naive: %d raw -> %d sampled", len(raw_doc), len(final_by_mode["naive"]))
    else:
        logger.info("Skipping naive (doc-text) generation.")

    need_rag = not (args.skip_local and args.skip_hybrid and args.skip_global)
    if need_rag:
        logger.info("Connecting to LightRAG (working_dir=%s) ...", WORKING_DIR)
        rag = await build_rag(WORKING_DIR)
        try:
            if not args.skip_local and args.local_count > 0:
                logger.info("Generating local (single-edge) candidates ...")
                local_gen = GraphQuestionGenerator(
                    rag, max_nodes=args.max_nodes, max_edges=args.local_count, seed=args.seed
                )
                final_by_mode["local"] = _sanity_filter(await local_gen.generate())
                logger.info("  local: %d candidates", len(final_by_mode["local"]))
            else:
                logger.info("Skipping local generation.")

            if not args.skip_hybrid and args.hybrid_count > 0:
                logger.info("Generating hybrid (multi-hop) candidates ...")
                hybrid_gen = MultiHopQuestionGenerator(
                    rag, max_nodes=args.max_nodes, max_chains=args.hybrid_count, seed=args.seed + 1
                )
                final_by_mode["hybrid"] = _sanity_filter(await hybrid_gen.generate())
                logger.info("  hybrid: %d candidates", len(final_by_mode["hybrid"]))
            else:
                logger.info("Skipping hybrid generation.")

            if not args.skip_global and args.global_count > 0:
                logger.info("Generating global (hub) candidates ...")
                global_gen = HubQuestionGenerator(
                    rag, max_nodes=args.max_nodes, max_hubs=args.global_count, seed=args.seed + 2
                )
                final_by_mode["global"] = _sanity_filter(await global_gen.generate())
                logger.info("  global: %d candidates", len(final_by_mode["global"]))
            else:
                logger.info("Skipping global generation.")
        finally:
            await rag.finalize_storages()

    combined: list[CandidateQuestion] = []
    for mode_candidates in final_by_mode.values():
        combined.extend(mode_candidates)
    rng.shuffle(combined)

    if args.max_candidates > 0 and len(combined) > args.max_candidates:
        logger.info(
            "Trimming %d combined candidates down to --max-candidates %d",
            len(combined),
            args.max_candidates,
        )
        combined = combined[: args.max_candidates]

    candidate_set = CandidateSet()
    candidate_set.extend_from(combined)

    mode_counts = {mode: len(c) for mode, c in final_by_mode.items()}
    logger.info("Final set: %d total -- by mode: %s", len(combined), mode_counts)

    doc_folder_counts: dict[str, int] = defaultdict(int)
    for c in final_by_mode["naive"]:
        doc_folder_counts[_doc_text_group(c)] += 1
    if doc_folder_counts:
        logger.info("  naive coverage by folder: %s", dict(sorted(doc_folder_counts.items())))

    candidate_set.to_json(args.output)
    logger.info("Wrote %d total candidates to %s", len(candidate_set.candidates), args.output)
    logger.info("Reminder: these are DRAFT candidates. Run verification before using as golden data.")


if __name__ == "__main__":
    asyncio.run(main()) 




"""Evaluation: candidate question generation and verification against
authoritative sources (Catalog API, TechDocs) — never against LightRAG's
own output, to avoid evaluating the system against its own mistakes.

Candidate question generation. Four strategies, same output shape, each
tagged with a target_mode so later evaluation can test whether LightRAG's
corresponding query mode (naive / local / global / hybrid) actually answers
it correctly:

  - DocTextQuestionGenerator  -> target_mode="naive"  (one document, one fact)
  - GraphQuestionGenerator    -> target_mode="local"  (one graph edge)
  - MultiHopQuestionGenerator -> target_mode="hybrid" (two chained edges,
    genuine multi-hop -- unanswerable from either edge alone)
  - HubQuestionGenerator      -> target_mode="global" (one well-connected
    entity's several relationships synthesized together)

Output is always a DRAFT for expert review — never the final golden dataset.
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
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
    source: str  # file path, "entity_a -> entity_b", a chain, or "hub:<entity>"
    target_mode: str = "hybrid"  # naive | local | global | hybrid
    verified: bool = False
    # Real LightRAG chunk ids the reference answer was grounded in (via
    # _fetch_chunk_text's source_id -> text_chunks.get_by_id lookup), so
    # retrieval metrics (Precision@K, Recall@K, Hit Rate@K, MRR) have a
    # machine-checkable ground truth to compare retrieved chunk ids against.
    # Empty for naive/doc-text candidates, which are grounded at the
    # document level (`source` is already the file path), not a chunk id.
    source_chunk_ids: list[str] = field(default_factory=list)


class QuestionGenerator(Protocol):
    async def generate(self) -> list[CandidateQuestion]:
        ...


async def _complete(prompt: str) -> str:
    return await openai_complete_if_cache(
        os.getenv("LLM_MODEL", "gpt-4o-mini"),
        prompt,
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    )


def _edge_field(edge, key: str, default: str = "") -> str:
    """Edges from get_knowledge_graph() carry id/type/source/target at the
    top level, but description/source_id/file_path/keywords are nested
    inside a `properties` dict -- NOT top-level attributes. getattr(edge,
    key, default) silently returns default for these, which is a real bug
    found by inspecting raw edge.__dict__ output: every relationship
    description was being passed to prompts as an empty string. Falls back
    to getattr for safety in case a future LightRAG version flattens this."""
    props = getattr(edge, "properties", None)
    if isinstance(props, dict) and key in props:
        return props[key]
    return getattr(edge, key, default)


def _chunk_ids(source_id_field: str, max_chunks: int = 2) -> list[str]:
    """Pure string split of a node/edge's source_id field into the real
    chunk ids behind it (LightRAG's GRAPH_FIELD_SEP="<SEP>" convention).
    No DB/LLM call -- safe to call anywhere _fetch_chunk_text is also
    called, to carry the same ids forward as ground truth on the
    candidate, instead of discarding them after building the prompt."""
    if not source_id_field:
        return []
    return [c for c in source_id_field.split("<SEP>") if c][:max_chunks]


async def _fetch_chunk_text(rag: LightRAG, source_id_field: str, max_chunks: int = 2, max_chars: int = 1500) -> str:
    """Fetch the REAL source document text behind a node/edge's source_id
    field, instead of trusting LightRAG's own synthesized `description`.
    source_id_field may hold several chunk ids joined by "<SEP>" (LightRAG's
    GRAPH_FIELD_SEP convention) when an entity/edge was extracted from
    multiple chunks; this pulls the first few for grounding, not all of
    them, to keep prompts and cost bounded."""
    if not source_id_field:
        return ""
    chunk_ids = _chunk_ids(source_id_field, max_chunks=max_chunks)
    texts: list[str] = []
    for chunk_id in chunk_ids:
        try:
            chunk = await rag.text_chunks.get_by_id(chunk_id)
        except Exception:
            continue
        if not chunk:
            continue
        content = chunk.get("content") or chunk.get("text") or ""
        if content:
            texts.append(content[:max_chars])
    return "\n---\n".join(texts)


def _parse_json_items(raw: str, single_object_ok: bool = False) -> list[dict]:
    text = raw.strip()
    # Strip a ```json ... ``` or ``` ... ``` fence if the model wrapped its
    # answer in one despite being asked for strict JSON -- without this, a
    # fenced response silently parses to zero candidates with no warning.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]  # drop opening fence (``` or ```json)
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return parsed
    if single_object_ok and isinstance(parsed, dict):
        return [parsed]
    return []


# ---------------------------------------------------------------------------
# naive: doc-text based
# ---------------------------------------------------------------------------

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
    """Generates candidates from raw TechDocs content. target_mode="naive":
    answerable by plain vector/semantic search over one chunk, no graph needed."""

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
            raw = await _complete(prompt)
            for item in _parse_json_items(raw):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category=item["category"],
                        source=str(path.relative_to(self._docs_root)),
                        target_mode="naive",
                    )
                )
        return candidates


# ---------------------------------------------------------------------------
# local: single graph edge based
# ---------------------------------------------------------------------------

_GRAPH_PROMPT = """Given this relationship extracted from technical documentation,
and the REAL source document text it was extracted from:

Entity A: {src} ({src_desc})
Entity B: {tgt} ({tgt_desc})
Relationship: {rel_desc}

Source document excerpt (ground truth -- use this, not just the summaries above,
for the reference answer):
---
{source_text}
---

Write ONE realistic question a platform engineer might ask that this relationship
answers (ownership, dependency, or data flow). The reference answer MUST be
supported by the source document excerpt above, not invented from the summaries
alone. Tag it with a category: "ownership_dependency" or "data_flow".

Return strict JSON: {{"question": "...", "reference_answer": "...", "category": "..."}}
"""


class GraphQuestionGenerator:
    """Generates candidates from single edges in LightRAG's own extracted
    knowledge graph. target_mode="local": answerable from vector search plus
    one entity's immediate graph neighborhood.

    max_edges, when set, randomly samples that many edges BEFORE making any
    LLM call, so cost scales with your target candidate count instead of the
    full graph size -- important once max_nodes pulls in a large subgraph.
    """

    def __init__(
        self,
        rag: LightRAG,
        max_nodes: int = 1000,
        max_edges: int | None = None,
        seed: int = 0,
    ) -> None:
        self._rag = rag
        self._max_nodes = max_nodes
        self._max_edges = max_edges
        self._rng = random.Random(seed)

    async def generate(self) -> list[CandidateQuestion]:
        kg = await self._rag.chunk_entity_relation_graph.get_knowledge_graph(
            node_label="*", max_nodes=self._max_nodes
        )
        edges = list(kg.edges)
        if self._max_edges is not None and len(edges) > self._max_edges:
            self._rng.shuffle(edges)
            edges = edges[: self._max_edges]

        candidates: list[CandidateQuestion] = []
        for edge in edges:
            src_node = await self._rag.chunk_entity_relation_graph.get_node(edge.source) or {}
            tgt_node = await self._rag.chunk_entity_relation_graph.get_node(edge.target) or {}

            edge_source_id = _edge_field(edge, "source_id")
            source_text = await _fetch_chunk_text(self._rag, edge_source_id)
            chunk_ids = _chunk_ids(edge_source_id)
            prompt = _GRAPH_PROMPT.format(
                src=edge.source,
                src_desc=src_node.get("description", ""),
                tgt=edge.target,
                tgt_desc=tgt_node.get("description", ""),
                rel_desc=_edge_field(edge, "description"),
                source_text=source_text or "(no source excerpt available -- use the summaries above)",
            )
            raw = await _complete(prompt)
            for item in _parse_json_items(raw, single_object_ok=True):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category=item["category"],
                        source=f"{edge.source} -> {edge.target}",
                        target_mode="local",
                        source_chunk_ids=chunk_ids,
                    )
                )
        return candidates


# ---------------------------------------------------------------------------
# hybrid: multi-hop chain based
# ---------------------------------------------------------------------------

_MULTIHOP_PROMPT = """Given this two-step chain of relationships extracted from
technical documentation, and the REAL source text behind each step:

Step 1: {a} ({a_desc}) --[{rel1}]--> {b} ({b_desc})
Step 1 source excerpt:
---
{source1}
---

Step 2: {b} --[{rel2}]--> {c} ({c_desc})
Step 2 source excerpt:
---
{source2}
---

Write ONE realistic question a platform engineer might ask that can ONLY be
answered by combining BOTH steps of this chain (not answerable from either
step alone) -- for example an escalation, blast-radius, or "what happens if
X changes" style question. The reference answer MUST be supported by the
source excerpts above, not invented from the summaries alone. Tag it with
category "multi_hop".

Return strict JSON: {{"question": "...", "reference_answer": "..."}}
"""


class MultiHopQuestionGenerator:
    """Generates genuine 2-hop chain questions (A -> B -> C) purely from
    graph structure already available via get_knowledge_graph -- no
    dependency on chunk-storage internals. target_mode="hybrid": requires
    traversing beyond one entity's immediate neighborhood.

    Chains are enumerated and sampled BEFORE any LLM call, so cost scales
    with max_chains, not with the full graph's edge count.
    """

    def __init__(
        self,
        rag: LightRAG,
        max_nodes: int = 1000,
        max_chains: int = 50,
        seed: int = 1,
    ) -> None:
        self._rag = rag
        self._max_nodes = max_nodes
        self._max_chains = max_chains
        self._rng = random.Random(seed)

    async def generate(self) -> list[CandidateQuestion]:
        kg = await self._rag.chunk_entity_relation_graph.get_knowledge_graph(
            node_label="*", max_nodes=self._max_nodes
        )
        by_source: dict[str, list] = defaultdict(list)
        for edge in kg.edges:
            by_source[edge.source].append(edge)

        chains: list[tuple] = []
        for edge1 in kg.edges:
            for edge2 in by_source.get(edge1.target, []):
                if edge2.target == edge1.source:
                    continue  # skip trivial A -> B -> A
                chains.append((edge1, edge2))  # type: ignore[arg-type]

        if not chains:
            return []

        # Round-robin by starting entity so chains aren't all rooted at the
        # same handful of heavily-connected nodes.
        grouped: dict[str, list] = defaultdict(list)
        for chain in chains:
            grouped[chain[0].source].append(chain)
        for group in grouped.values():
            self._rng.shuffle(group)

        keys = list(grouped.keys())
        self._rng.shuffle(keys)
        sampled: list[tuple] = []
        active = list(keys)
        while active and len(sampled) < self._max_chains:
            for key in list(active):
                group = grouped[key]
                if not group:
                    active.remove(key)
                    continue
                sampled.append(group.pop())
                if len(sampled) >= self._max_chains:
                    break

        candidates: list[CandidateQuestion] = []
        for edge1, edge2 in sampled:
            node_a = await self._rag.chunk_entity_relation_graph.get_node(edge1.source) or {}
            node_b = await self._rag.chunk_entity_relation_graph.get_node(edge1.target) or {}
            node_c = await self._rag.chunk_entity_relation_graph.get_node(edge2.target) or {}
            edge1_source_id = _edge_field(edge1, "source_id")
            edge2_source_id = _edge_field(edge2, "source_id")
            source1 = await _fetch_chunk_text(self._rag, edge1_source_id)
            source2 = await _fetch_chunk_text(self._rag, edge2_source_id)
            chunk_ids = _chunk_ids(edge1_source_id) + _chunk_ids(edge2_source_id)
            prompt = _MULTIHOP_PROMPT.format(
                a=edge1.source,
                a_desc=node_a.get("description", ""),
                b=edge1.target,
                b_desc=node_b.get("description", ""),
                rel1=_edge_field(edge1, "description"),
                source1=source1 or "(no source excerpt available)",
                c=edge2.target,
                c_desc=node_c.get("description", ""),
                rel2=_edge_field(edge2, "description"),
                source2=source2 or "(no source excerpt available)",
            )
            raw = await _complete(prompt)
            for item in _parse_json_items(raw, single_object_ok=True):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category="multi_hop",
                        source=f"{edge1.source} -> {edge1.target} -> {edge2.target}",
                        target_mode="hybrid",
                        source_chunk_ids=chunk_ids,
                    )
                )
        return candidates


# ---------------------------------------------------------------------------
# global: hub entity based ("global-lite" -- no community-detection needed)
# ---------------------------------------------------------------------------

_HUB_PROMPT = """Entity: {hub} ({hub_desc})

Its known relationships to other components:
{relationships}

Real source document excerpts backing these relationships (ground truth):
---
{source_text}
---

Write ONE broad question a platform engineer might ask that requires
understanding SEVERAL of these relationships together (not just one) --
for example about the entity's overall role, its blast radius, or everything
that connects to it. The reference answer MUST be supported by the source
excerpts above, not invented from the summaries alone. Tag it with category
"data_flow".

Return strict JSON: {{"question": "...", "reference_answer": "..."}}
"""


class HubQuestionGenerator:
    """Generates broad, multi-relationship questions by synthesizing several
    edges of one well-connected ('hub') entity at once. target_mode="global":
    approximates community-level reasoning without requiring confirmed
    community-detection/community_schema support in the installed LightRAG
    version -- a simpler, always-available substitute.

    Hubs are selected and sampled BEFORE any LLM call, so cost scales with
    max_hubs, not with the full graph.
    """

    def __init__(
        self,
        rag: LightRAG,
        max_nodes: int = 1000,
        max_hubs: int = 30,
        edges_per_hub: int = 4,
        min_degree: int = 3,
        seed: int = 2,
    ) -> None:
        self._rag = rag
        self._max_nodes = max_nodes
        self._max_hubs = max_hubs
        self._edges_per_hub = edges_per_hub
        self._min_degree = min_degree
        self._rng = random.Random(seed)

    async def generate(self) -> list[CandidateQuestion]:
        kg = await self._rag.chunk_entity_relation_graph.get_knowledge_graph(
            node_label="*", max_nodes=self._max_nodes
        )
        by_node: dict[str, list] = defaultdict(list)
        for edge in kg.edges:
            by_node[edge.source].append(edge)

        hubs = [node for node, edges in by_node.items() if len(edges) >= self._min_degree]
        if not hubs:
            return []
        self._rng.shuffle(hubs)
        hubs = hubs[: self._max_hubs]

        candidates: list[CandidateQuestion] = []
        for hub in hubs:
            edges = by_node[hub][: self._edges_per_hub]
            hub_node = await self._rag.chunk_entity_relation_graph.get_node(hub) or {}
            rel_lines = []
            source_texts = []
            chunk_ids: list[str] = []
            for e in edges:
                tgt_node = await self._rag.chunk_entity_relation_graph.get_node(e.target) or {}
                rel_lines.append(
                    f"- {hub} --[{_edge_field(e, 'description')}]--> "
                    f"{e.target} ({tgt_node.get('description', '')})"
                )
                e_source_id = _edge_field(e, "source_id")
                chunk_text = await _fetch_chunk_text(self._rag, e_source_id, max_chunks=1)
                if chunk_text:
                    source_texts.append(chunk_text)
                chunk_ids.extend(_chunk_ids(e_source_id, max_chunks=1))
            prompt = _HUB_PROMPT.format(
                hub=hub,
                hub_desc=hub_node.get("description", ""),
                relationships="\n".join(rel_lines),
                source_text="\n---\n".join(source_texts) or "(no source excerpts available)",
            )
            raw = await _complete(prompt)
            for item in _parse_json_items(raw, single_object_ok=True):
                candidates.append(
                    CandidateQuestion(
                        question=item["question"],
                        reference_answer=item["reference_answer"],
                        category="data_flow",
                        source=f"hub:{hub}",
                        target_mode="global",
                        source_chunk_ids=chunk_ids,
                    )
                )
        return candidates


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
