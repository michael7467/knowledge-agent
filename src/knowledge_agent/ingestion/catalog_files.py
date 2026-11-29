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