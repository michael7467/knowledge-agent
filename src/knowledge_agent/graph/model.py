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

import time

import httpx

from knowledge_agent.config import settings

RETRIES = 5


def _client() -> httpx.Client:
    key = settings.llm_api_key.get_secret_value()
    headers = {"Authorization": f"Bearer {key}"} if settings.llm_auth_header == "Authorization" \
        else {settings.llm_auth_header: key}
    return httpx.Client(base_url=settings.llm_base_url, headers=headers, timeout=60)


def chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Call the gateway's chat endpoint. Returns the assistant message dict
    (may contain 'content' and/or 'tool_calls'), same shape as OpenAI's
    chat.completions response message -- mirrors the /embeddings call in
    embed_chunks.py, same gateway, same auth, same retry policy."""
    payload = {"model": settings.chat_model, "messages": messages}
    if tools:
        payload["tools"] = tools

    with _client() as client:
        for attempt in range(RETRIES):
            r = client.post("/chat/completions", json=payload)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]
        r.raise_for_status()
