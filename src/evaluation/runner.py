"""Compare retrieval strategies on the same questions."""

import time
from statistics import mean, median
from typing import Dict, List, Sequence

from pydantic import BaseModel
from src.evaluation.dataset import EvalQuestion, paper_id
from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient
from src.services.reranker.client import Reranker

MODES = ("bm25", "hybrid", "bm25+rerank", "hybrid+rerank")

# Several chunks can come from one paper, so fetch more chunks than the number of papers scored
CHUNKS_PER_PAPER = 5


class ModeResult(BaseModel):
    mode: str
    questions: int
    recall: float
    mrr: float
    ndcg: float
    median_latency_ms: float


async def evaluate(
    questions: List[EvalQuestion],
    opensearch: OpenSearchClient,
    embeddings: JinaEmbeddingsClient,
    reranker: Reranker,
    modes: Sequence[str] = MODES,
    k: int = 5,
) -> List[ModeResult]:
    """Score each mode. Any search, embedding or reranking error stops the run, so failures never look like low scores."""
    scores: Dict[str, List[tuple]] = {mode: [] for mode in modes}

    if any(mode.endswith("+rerank") for mode in modes):
        await reranker.rerank("warm up", [{"chunk_text": "warm up"}], 1)  # Keep model loading out of the latency

    for item in questions:
        relevant = {paper_id(arxiv_id) for arxiv_id in item.relevant_ids}
        for mode in modes:
            started = time.perf_counter()
            use_hybrid = mode.startswith("hybrid")
            size = k * CHUNKS_PER_PAPER
            hits = opensearch.search_unified(
                query=item.question,
                query_embedding=await embeddings.embed_query(item.question) if use_hybrid else None,
                size=size,
                use_hybrid=use_hybrid,
                raise_on_error=True,
            )["hits"]
            if mode.endswith("+rerank"):
                hits = await reranker.rerank(item.question, hits, size)
            latency_ms = (time.perf_counter() - started) * 1000

            ranked = list(dict.fromkeys(paper_id(hit["arxiv_id"]) for hit in hits))
            scores[mode].append(
                (
                    recall_at_k(ranked, relevant, k),
                    reciprocal_rank(ranked, relevant, k),
                    ndcg_at_k(ranked, relevant, k),
                    latency_ms,
                )
            )

    results = []
    for mode, rows in scores.items():
        recall, mrr, ndcg, latency = zip(*rows)
        results.append(
            ModeResult(
                mode=mode,
                questions=len(rows),
                recall=mean(recall),
                mrr=mean(mrr),
                ndcg=mean(ndcg),
                median_latency_ms=median(latency),
            )
        )
    return results


def to_markdown(results: List[ModeResult], k: int) -> str:
    lines = [f"| Mode | Questions | Recall@{k} | MRR@{k} | nDCG@{k} | Median latency |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.mode} | {r.questions} | {r.recall:.3f} | {r.mrr:.3f} | {r.ndcg:.3f} | {r.median_latency_ms:.0f} ms |")
    return "\n".join(lines)
