from collections import defaultdict

from neo4j import GraphDatabase

from knowledge_agent.graph.model import RULES, Edge, Node
from knowledge_agent.ingestion.catalog_files import KINDS
from knowledge_agent.ingestion.techdocs import Document

RELATIONS = {rule[1] for rule in RULES}


class GraphStore:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.driver.close()

    def setup(self, dimensions: int) -> None:
        self.driver.verify_connectivity()
        self.driver.execute_query(
            "CREATE CONSTRAINT entity_ref IF NOT EXISTS FOR (e:Entity) REQUIRE e.ref IS UNIQUE"
        )
        self.driver.execute_query(
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE"
        )
        self.driver.execute_query(
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE"
        )
        self.driver.execute_query(
            "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS "
            "FOR (c:Chunk) ON c.embedding "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dimensions)}, "
            "`vector.similarity_function`: 'cosine'}}"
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

    def write_documents(self, documents: list[Document]) -> None:
        rows = [
            {
                "id": d.id,
                "entity_ref": d.entity_ref,
                "path": d.path,
                "title": d.title,
                "chunks": [
                    {"id": c.id, "heading": c.heading, "text": c.text, "position": c.position,"embedding": c.embedding}
                    for c in d.chunks
                ],
            }
            for d in documents
        ]
        self.driver.execute_query(
            "UNWIND $rows AS row "
            "MATCH (e:Entity {ref: row.entity_ref}) "
            "MERGE (d:Document {id: row.id}) "
            "SET d.title = row.title, d.path = row.path "
            "MERGE (e)-[h:HAS_DOC]->(d) SET h.source = 'techdocs' "
            "WITH d, row "
            "UNWIND row.chunks AS chunk "
            "MERGE (c:Chunk {id: chunk.id}) "
            "SET c.heading = chunk.heading, c.text = chunk.text, "
            "c.position = chunk.position, c.embedding = chunk.embedding "
            "MERGE (d)-[r:HAS_CHUNK]->(c) SET r.source = 'techdocs'",
            rows=rows,
        )

    def search_chunks(self, vector: list[float], k: int = 3) -> list[dict]:
        records, _, _ = self.driver.execute_query(
            "CALL db.index.vector.queryNodes('chunk_embedding', $k, $vector) "
            "YIELD node, score "
            "MATCH (e:Entity)-[:HAS_DOC]->(d:Document)-[:HAS_CHUNK]->(node) "
            "RETURN e.ref AS entity, d.title AS document, node.heading AS heading, "
            "node.text AS text, node.id AS id, score "
            "ORDER BY score DESC",
            k=k,
            vector=vector,
        )
        return [record.data() for record in records]