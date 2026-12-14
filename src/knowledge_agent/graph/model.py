from dataclasses import dataclass, field


@dataclass
class Node:
    ref: str
    kind: str
    name: str
    properties: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    source: str
    type: str
    target: str


RULES = [
    ("owner", "OWNED_BY", "group", False),
    ("system", "PART_OF", "system", False),
    ("domain", "PART_OF", "domain", False),
    ("subdomainOf", "PART_OF", "domain", False),
    ("subcomponentOf", "PART_OF", "component", False),
    ("dependsOn", "DEPENDS_ON", "component", False),
    ("providesApis", "PROVIDES_API", "api", False),
    ("consumesApis", "CONSUMES_API", "api", False),
    ("memberOf", "MEMBER_OF", "group", False),
    ("parent", "CHILD_OF", "group", False),
    ("apiConsumedBy", "CONSUMES_API", "component", True),
]


def to_ref(value: str, default_kind: str, namespace: str = "default") -> str:
    kind, rest = value.split(":", 1) if ":" in value else (default_kind, value)
    ns, name = rest.split("/", 1) if "/" in rest else (namespace, rest)
    return f"{kind.lower()}:{ns}/{name}"


def entity_ref(entity: dict) -> str:
    metadata = entity["metadata"]
    return to_ref(metadata["name"], entity["kind"], metadata.get("namespace", "default"))


def build_graph(entities: list[dict]) -> tuple[list[Node], list[Edge]]:
    nodes = []
    edges = set()
    for entity in entities:
        ref = entity_ref(entity)
        metadata = entity["metadata"]
        spec = entity.get("spec") or {}
        nodes.append(
            Node(
                ref=ref,
                kind=entity["kind"],
                name=metadata["name"],
                properties={
                    "title": metadata.get("title"),
                    "description": metadata.get("description"),
                    "type": spec.get("type"),
                    "lifecycle": spec.get("lifecycle"),
                },
            )
        )
        for field_name, relation, default_kind, reverse in RULES:
            values = spec.get(field_name) or []
            if isinstance(values, str):
                values = [values]
            for value in values:
                target = to_ref(value, default_kind, metadata.get("namespace", "default"))
                edges.add(Edge(target, relation, ref) if reverse else Edge(ref, relation, target))
    return nodes, sorted(edges, key=lambda e: (e.type, e.source, e.target))


from __future__ import annotations

from knowledge_agent.retrieval.search import search

SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": (
            "Hybrid search (vector + keyword, RRF-fused) over the Entity System "
            "documentation. Call this before answering any question about the Entity "
            "System, its services, runbooks, RFCs, or ontology. Never answer from "
            "memory, only from what this returns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language question or search phrase.",
                },
                "entity": {
                    "type": "string",
                    "description": (
                        "Optional Backstage entity ref to scope the search, e.g. "
                        "component:default/rag-sync. Omit to search everything."
                    ),
                },
                "k": {
                    "type": "integer",
                    "description": "How many results to return.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}


def run_search_tool(args: dict) -> list[dict]:
    """Execute a search_docs tool call and return JSON-serializable hits."""
    hits = search(args["query"], k=args.get("k", 5), entity=args.get("entity") or None)
    return [
        {
            "path": h.path,
            "section": h.section,
            "text": h.text,
            "score": round(h.score, 4),
            "vector_rank": h.vector_rank,
            "keyword_rank": h.keyword_rank,
        }
        for h in hits
    ]
