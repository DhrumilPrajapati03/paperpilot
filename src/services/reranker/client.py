import asyncio
import logging
import threading
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class Reranker:
    """Reorders search hits with a cross-encoder, which reads the query and chunk together."""

    def __init__(self, model_name: str, candidate_multiplier: int = 4):
        self.model_name = model_name
        self.candidate_multiplier = candidate_multiplier
        self._model = None
        self._lock = threading.Lock()

    def candidate_count(self, top_k: int) -> int:
        """Number of chunks to fetch so that reranking has something to choose from."""
        return top_k * self.candidate_multiplier

    def _score(self, query: str, texts: List[str]) -> List[float]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info(f"Loading reranker model {self.model_name}")
                self._model = CrossEncoder(self.model_name)
            return [float(score) for score in self._model.predict([(query, text) for text in texts])]

    async def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Return the top_k hits by cross-encoder score, best first."""
        if not hits:
            return []

        # The model is CPU-bound, so keep it off the event loop
        scores = await asyncio.to_thread(self._score, query, [hit.get("chunk_text") or "" for hit in hits])
        scored = [{**hit, "score": score} for hit, score in zip(hits, scores)]
        return sorted(scored, key=lambda hit: hit["score"], reverse=True)[:top_k]

    async def rerank_or_keep(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """Like rerank, but keep the search order if the model fails."""
        try:
            return await self.rerank(query, hits, top_k)
        except Exception as e:
            logger.warning(f"Reranking failed, keeping search order: {e}")
            return hits[:top_k]
