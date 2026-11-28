from collections import Counter
from pathlib import Path

from knowledge_agent.ingestion.catalog_files import load_entities


def main() -> None:
    entities = load_entities(Path("data/catalog"))
    print(f"Loaded {len(entities)} entities")
    for kind, count in Counter(e["kind"] for e in entities).most_common():
        print(f"  {kind}: {count}")