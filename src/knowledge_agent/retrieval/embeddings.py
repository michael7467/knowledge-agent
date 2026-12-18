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




"""LightRAG engine construction.

Builds a LightRAG instance configured against the four Postgres-backed
storage backends from the RAG-as-a-Service pattern (issue #661):
PGKVStorage, PGVectorStorage, PGTableGraphStorage, PGDocStatusStorage.
"""
from __future__ import annotations

import os
from pathlib import Path

from lightrag import LightRAG
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


async def _llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    **kwargs,
) -> str:
    return await openai_complete_if_cache(
        os.getenv("LLM_MODEL", "gpt-4o-mini"),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
        **kwargs,
    )


def _build_embedding_func() -> EmbeddingFunc:
    return EmbeddingFunc(
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "1536")),
        max_token_size=8192,
        func=lambda texts: openai_embed(
            texts,
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
        ),
    )


async def build_rag(working_dir: Path) -> LightRAG:
    """Construct and initialize a LightRAG instance. Caller is responsible
    for calling `await rag.finalize_storages()` when done."""
    rag = LightRAG(
        working_dir=str(working_dir),
        kv_storage=os.getenv("LIGHTRAG_KV_STORAGE", "PGKVStorage"),
        vector_storage=os.getenv("LIGHTRAG_VECTOR_STORAGE", "PGVectorStorage"),
        graph_storage=os.getenv("LIGHTRAG_GRAPH_STORAGE", "PGTableGraphStorage"),
        doc_status_storage=os.getenv("LIGHTRAG_DOC_STATUS_STORAGE", "PGDocStatusStorage"),
        llm_model_func=_llm_model_func,
        embedding_func=_build_embedding_func(),
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag
