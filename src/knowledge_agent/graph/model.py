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

import argparse
import json

from knowledge_agent.agent.generation import chat
from knowledge_agent.agent.tools import SEARCH_TOOL_SCHEMA, run_search_tool

SYSTEM_PROMPT = """\
You are the Entity System knowledge agent for the DCS Platform.
Answer only using the search_docs tool. Call it for every question before
answering, even if you think you know the answer. If search_docs doesn't
surface the answer, say you don't know rather than guessing.
Always cite the doc path and section you used."""

TOOLS = [SEARCH_TOOL_SCHEMA]


def answer(question: str, entity: str | None = None, max_tool_calls: int = 4) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(max_tool_calls):
        msg = chat(messages, tools=TOOLS)
        messages.append(msg)

        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or ""

        for call in calls:
            args = json.loads(call["function"]["arguments"])
            if entity and "entity" not in args:
                args["entity"] = entity
            result = run_search_tool(args)
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result),
            })

    messages.append({"role": "user", "content": "Answer now with what you have, you're out of searches."})
    return chat(messages).get("content") or ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Entity System knowledge agent")
    parser.add_argument("question")
    parser.add_argument("--entity", help="e.g. component:default/rag-sync")
    args = parser.parse_args()
    print(answer(args.question, args.entity))


if __name__ == "__main__":
    main()
