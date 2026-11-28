from pathlib import Path

import yaml

KINDS = {"Domain", "System", "Component", "API", "Resource", "Group", "User"}


def load_entities(root: Path) -> list[dict]:
    entities = []
    for path in sorted(root.rglob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if isinstance(doc, dict) and doc.get("kind") in KINDS:
                entities.append(doc)
    return entities