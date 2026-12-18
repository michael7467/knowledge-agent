from pathlib import Path

import yaml

KINDS = {"Domain", "System", "Component", "API", "Resource", "Group", "User"}


class FileCatalogSource:
    def __init__(self, root: Path):
        self.root = root

    def entities(self) -> list[dict]:
        result = []
        for path in sorted(self.root.rglob("*.yaml")):
            for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
                if isinstance(doc, dict) and doc.get("kind") in KINDS:
                    result.append(doc)
        return result



"""Ingestion orchestration: wires a DocumentSource and a Sanitizer together.
Depends only on the protocols above (DIP) — knows nothing about TechDocs or
LightRAG specifically."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from lightrag import LightRAG

from platform_tooling_rag.ingestion.sanitizer import Sanitizer
from platform_tooling_rag.ingestion.sources import DocumentSource

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    ingested: int = 0
    flagged_for_review: list[str] = field(default_factory=list)
    total_redactions: int = 0


class IngestionPipeline:
    def __init__(self, source: DocumentSource, sanitizer: Sanitizer, rag: LightRAG) -> None:
        self._source = source
        self._sanitizer = sanitizer
        self._rag = rag

    async def run(self) -> IngestionReport:
        report = IngestionReport()
        for doc in self._source.iter_documents():
            sanitized = self._sanitizer.sanitize(doc.text)

            if sanitized.flagged:
                report.flagged_for_review.append(str(doc.source_path))
                logger.warning(
                    "Held back %s: possible secret material, needs review", doc.source_path
                )
                continue

            if sanitized.redaction_count:
                logger.info(
                    "Redacted %d match(es) in %s before ingestion",
                    sanitized.redaction_count,
                    doc.source_path,
                )
                report.total_redactions += sanitized.redaction_count

            await self._rag.ainsert(sanitized.text, file_paths=[str(doc.source_path)])
            report.ingested += 1

        return report
