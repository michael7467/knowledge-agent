import httpx

from knowledge_agent.ingestion.catalog_files import KINDS


class BackstageApiSource:
    def __init__(self, base_url: str, token: str, page_size: int = 200):
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
        )
        self.page_size = page_size

    def entities(self) -> list[dict]:
        result = []
        params = {"limit": self.page_size, "filter": [f"kind={k.lower()}" for k in sorted(KINDS)]}
        while True:
            response = self.client.get("/api/catalog/entities/by-query", params=params)
            response.raise_for_status()
            body = response.json()
            result.extend(body["items"])
            cursor = body.get("pageInfo", {}).get("nextCursor")
            if not cursor:
                return result
            params = {"limit": self.page_size, "cursor": cursor}



"""Sensitive-data filtering, applied before any content reaches the LLM or index.

RegexSanitizer handles structural secrets (API keys, private keys, connection
strings). PresidioSanitizer handles unstructured PII (names, emails, phone
numbers) via NER. CompositeSanitizer runs both behind one interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


@dataclass(frozen=True)
class SanitizedDocument:
    text: str
    redaction_count: int
    flagged: bool  # True if sanitization could not confidently clear this doc


class Sanitizer(Protocol):
    def sanitize(self, text: str) -> SanitizedDocument:
        ...


_SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "generic_api_key": re.compile(
        r"(?i)\b(api[_-]?key|secret|token)\b\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}['\"]?"
    ),
    "private_key_block": re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    "connection_string_with_password": re.compile(
        r"(?i)(postgres|mysql|mongodb)(\+\w+)?://[^:\s]+:[^@\s]+@"
    ),
}

_HARD_STOP_PATTERNS = {"aws_access_key", "private_key_block"}


class RegexSanitizer:
    def sanitize(self, text: str) -> SanitizedDocument:
        redaction_count = 0
        flagged = False
        result = text
        for name, pattern in _SECRET_PATTERNS.items():
            matches = list(pattern.finditer(result))
            if not matches:
                continue
            if name in _HARD_STOP_PATTERNS:
                flagged = True
            redaction_count += len(matches)
            result = pattern.sub(f"[REDACTED:{name}]", result)
        return SanitizedDocument(text=result, redaction_count=redaction_count, flagged=flagged)


class PresidioSanitizer:
    _PII_ENTITIES = [
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "LOCATION",
        "IBAN_CODE",
        "CREDIT_CARD",
        "US_SSN",
    ]

    def __init__(self) -> None:
        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()

    def sanitize(self, text: str) -> SanitizedDocument:
        results = self._analyzer.analyze(text=text, language="en", entities=self._PII_ENTITIES)
        if not results:
            return SanitizedDocument(text=text, redaction_count=0, flagged=False)

        operators = {
            entity: OperatorConfig("replace", {"new_value": f"[REDACTED:{entity}]"})
            for entity in self._PII_ENTITIES
        }
        anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results, operators=operators)
        return SanitizedDocument(text=anonymized.text, redaction_count=len(results), flagged=False)


class CompositeSanitizer:
    """Runs sanitizers in sequence: secrets first, then PII, so redaction
    tokens are never mistaken for PII by the next stage."""

    def __init__(self, *sanitizers: Sanitizer) -> None:
        self._sanitizers = sanitizers

    def sanitize(self, text: str) -> SanitizedDocument:
        current_text = text
        total_redactions = 0
        flagged = False
        for sanitizer in self._sanitizers:
            result = sanitizer.sanitize(current_text)
            current_text = result.text
            total_redactions += result.redaction_count
            flagged = flagged or result.flagged
        return SanitizedDocument(text=current_text, redaction_count=total_redactions, flagged=flagged)
