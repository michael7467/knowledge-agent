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