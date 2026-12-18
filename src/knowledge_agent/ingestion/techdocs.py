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
