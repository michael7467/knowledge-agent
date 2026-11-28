from collections import defaultdict

from neo4j import GraphDatabase

from knowledge_agent.graph.model import RULES, Edge, Node
from knowledge_agent.ingestion.catalog_files import KINDS

RELATIONS = {rule[1] for rule in RULES}


class GraphStore:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.driver.close()

    def setup(self) -> None:
        self.driver.verify_connectivity()
        self.driver.execute_query(
            "CREATE CONSTRAINT entity_ref IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.ref IS UNIQUE"
        )

    def clear(self) -> None:
        self.driver.execute_query("MATCH (n) DETACH DELETE n")

    def write_nodes(self, nodes: list[Node]) -> None:
        by_kind = defaultdict(list)
        for node in nodes:
            by_kind[node.kind].append(
                {"ref": node.ref, "name": node.name, "kind": node.kind, "properties": node.properties}
            )
        for kind, rows in by_kind.items():
            if kind not in KINDS:
                raise ValueError(f"Unknown kind: {kind}")
            self.driver.execute_query(
                "UNWIND $rows AS row "
                "MERGE (e:Entity {ref: row.ref}) "
                f"SET e:{kind}, e.name = row.name, e.kind = row.kind, e += row.properties",
                rows=rows,
            )

    def write_edges(self, edges: list[Edge]) -> None:
        by_type = defaultdict(list)
        for edge in edges:
            by_type[edge.type].append({"source": edge.source, "target": edge.target})
        for relation, rows in by_type.items():
            if relation not in RELATIONS:
                raise ValueError(f"Unknown relation: {relation}")
            self.driver.execute_query(
                "UNWIND $rows AS row "
                "MATCH (a:Entity {ref: row.source}) "
                "MATCH (b:Entity {ref: row.target}) "
                f"MERGE (a)-[r:{relation}]->(b) "
                "SET r.source = 'catalog'",
                rows=rows,
            )

    def count(self) -> tuple[int, int]:
        nodes, _, _ = self.driver.execute_query("MATCH (n) RETURN count(n) AS c")
        rels, _, _ = self.driver.execute_query("MATCH ()-[r]->() RETURN count(r) AS c")
        return nodes[0]["c"], rels[0]["c"]