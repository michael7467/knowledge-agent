import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING = re.compile(r"^#{1,3} ")


@dataclass
class Chunk:
    id: str
    heading: str
    text: str
    position: int


@dataclass
class Document:
    id: str
    entity_ref: str
    path: str
    title: str
    chunks: list[Chunk] = field(default_factory=list)


def split_sections(text: str) -> list[tuple[str, str]]:
    sections = []
    heading = "Introduction"
    lines: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and HEADING.match(line):
            if any(l.strip() for l in lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading = line.lstrip("#").strip()
            lines = []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def load_techdocs(root: Path) -> list[Document]:
    documents = []
    for path in sorted(root.glob("*/*/*.md")):
        kind, name = path.parent.parent.name, path.parent.name
        doc_id = f"doc:{kind}/{name}/{path.stem}"
        sections = split_sections(path.read_text(encoding="utf-8"))
        if not sections:
            continue
        documents.append(
            Document(
                id=doc_id,
                entity_ref=f"{kind}:default/{name}",
                path=str(path.relative_to(root)),
                title=sections[0][0],
                chunks=[
                    Chunk(id=f"{doc_id}#{i}", heading=heading, text=body, position=i)
                    for i, (heading, body) in enumerate(sections)
                ],
            )
        )
    return documents

@dataclass
class Chunk:
    id: str
    heading: str
    text: str
    position: int
    embedding: list[float] | None = None



"""Entrypoint: wires concrete implementations into the ingestion pipeline.

Usage:
    uv run python -m platform_tooling_rag.scripts.ingest
"""
import asyncio
import logging
from pathlib import Path

from dotenv import load_dotenv

from platform_tooling_rag.ingestion.pipeline import IngestionPipeline
from platform_tooling_rag.ingestion.sanitizer import (
    CompositeSanitizer,
    PresidioSanitizer,
    RegexSanitizer,
)
from platform_tooling_rag.ingestion.sources import TechDocsSource
from platform_tooling_rag.rag.engine import build_rag

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DOCS_PATH = ROOT / "data" / "raw" / "repos" / "entity-system" / "docs"
WORKING_DIR = ROOT / "data" / "lightrag_workdir"


async def main() -> None:
    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    rag = await build_rag(WORKING_DIR)
    pipeline = IngestionPipeline(
        source=TechDocsSource(DOCS_PATH),
        sanitizer=CompositeSanitizer(RegexSanitizer(), PresidioSanitizer()),
        rag=rag,
    )

    try:
        report = await pipeline.run()
    finally:
        await rag.finalize_storages()

    logger.info("Ingestion complete.")
    logger.info("  Ingested: %d", report.ingested)
    logger.info("  Total redactions: %d", report.total_redactions)
    if report.flagged_for_review:
        logger.warning("  Flagged for manual review (%d):", len(report.flagged_for_review))
        for path in report.flagged_for_review:
            logger.warning("    - %s", path)


if __name__ == "__main__":
    asyncio.run(main())





"""Entrypoint: generates a DRAFT candidate evaluation set from both TechDocs
text and LightRAG's own extracted knowledge graph.

This is NOT the golden dataset — it is unverified candidates for expert
review (see evaluation/generators.py module docstring). Verification against
authoritative sources (Catalog API, TechDocs) happens separately, per
evaluation/verification.py, once those tools exist.

Usage:
    uv run python -m platform_tooling_rag.scripts.generate_eval_set
    uv run python -m platform_tooling_rag.scripts.generate_eval_set --skip-graph
    uv run python -m platform_tooling_rag.scripts.generate_eval_set --max-nodes 500
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from dotenv import load_dotenv

from platform_tooling_rag.evaluation.generators import (
    CandidateSet,
    DocTextQuestionGenerator,
    GraphQuestionGenerator,
)
from platform_tooling_rag.rag.engine import build_rag

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DOCS_PATH = ROOT / "data" / "raw" / "repos" / "entity-system" / "docs"
WORKING_DIR = ROOT / "data" / "lightrag_workdir"
OUTPUT_PATH = ROOT / "data" / "eval" / "candidate_questions.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs-root",
        type=Path,
        default=DOCS_PATH,
        help="Root dir of raw TechDocs .md files (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Where to write the candidate JSON (default: %(default)s)",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=1000,
        help="Max graph nodes to pull for GraphQuestionGenerator (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-doc-text",
        action="store_true",
        help="Skip DocTextQuestionGenerator (graph-based candidates only).",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="Skip GraphQuestionGenerator (doc-text candidates only).",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    WORKING_DIR.mkdir(parents=True, exist_ok=True)

    candidate_set = CandidateSet()

    if not args.skip_doc_text:
        logger.info("Generating doc-text candidates from %s ...", args.docs_root)
        doc_gen = DocTextQuestionGenerator(args.docs_root)
        doc_candidates = await doc_gen.generate()
        logger.info("  Doc-text candidates: %d", len(doc_candidates))
        candidate_set.extend_from(doc_candidates)
    else:
        logger.info("Skipping doc-text generation (--skip-doc-text).")

    if not args.skip_graph:
        logger.info("Connecting to LightRAG (working_dir=%s) ...", WORKING_DIR)
        rag = await build_rag(WORKING_DIR)
        try:
            logger.info("Generating graph candidates (max_nodes=%d) ...", args.max_nodes)
            graph_gen = GraphQuestionGenerator(rag, max_nodes=args.max_nodes)
            graph_candidates = await graph_gen.generate()
            logger.info("  Graph candidates: %d", len(graph_candidates))
            candidate_set.extend_from(graph_candidates)
        finally:
            await rag.finalize_storages()
    else:
        logger.info("Skipping graph generation (--skip-graph).")

    candidate_set.to_json(args.output)
    logger.info("Wrote %d total candidates to %s", len(candidate_set.candidates), args.output)
    logger.info("Reminder: these are DRAFT candidates. Run verification before using as golden data.")


if __name__ == "__main__":
    asyncio.run(main())
