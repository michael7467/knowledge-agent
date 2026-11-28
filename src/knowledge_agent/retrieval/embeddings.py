from functools import cached_property

from fastembed import TextEmbedding
from pathlib import Path

class Embedder:
    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.cache_dir = cache_dir

    @cached_property
    def model(self) -> TextEmbedding:
        return TextEmbedding(self.model_name, cache_dir=str(self.cache_dir))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed([text]))).tolist()