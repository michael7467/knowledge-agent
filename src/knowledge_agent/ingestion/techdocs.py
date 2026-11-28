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