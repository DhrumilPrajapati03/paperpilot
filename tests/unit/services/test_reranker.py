from unittest.mock import AsyncMock, Mock

import pytest
from src.config import RerankerSettings, Settings
from src.services.agents.tools import create_retriever_tool
from src.services.reranker.client import Reranker
from src.services.reranker.factory import make_reranker

HITS = [{"arxiv_id": str(i), "chunk_text": text, "score": 1.0} for i, text in enumerate(["bad", "good", "ok"])]


@pytest.fixture
def reranker():
    """Reranker whose model scores chunks from a fixed table."""
    reranker = Reranker("test-model", candidate_multiplier=4)
    table = {"bad": -5.0, "ok": 1.0, "good": 9.0}
    reranker._model = Mock()
    reranker._model.predict.side_effect = lambda pairs: [table[text] for _, text in pairs]
    return reranker


async def test_rerank_orders_by_score_and_truncates(reranker):
    result = await reranker.rerank("q", HITS, top_k=2)

    assert [hit["chunk_text"] for hit in result] == ["good", "ok"]
    assert result[0]["score"] == 9.0
    assert HITS[1]["score"] == 1.0  # Input is left alone


async def test_rerank_without_hits_skips_the_model(reranker):
    assert await reranker.rerank("q", [], top_k=2) == []
    reranker._model.predict.assert_not_called()


async def test_model_failure_keeps_search_order(reranker):
    reranker._model.predict.side_effect = RuntimeError("out of memory")

    assert await reranker.rerank_or_keep("q", HITS, top_k=2) == HITS[:2]
    with pytest.raises(RuntimeError):
        await reranker.rerank("q", HITS, top_k=2)


async def test_retriever_tool_fetches_candidates_and_reranks(reranker):
    opensearch = Mock()
    opensearch.search_unified.return_value = {"hits": HITS}
    tool = create_retriever_tool(opensearch, Mock(embed_query=AsyncMock(return_value=[0.1])), top_k=1, reranker=reranker)

    docs = await tool.ainvoke({"query": "q"})

    assert opensearch.search_unified.call_args.kwargs["size"] == 4
    assert [doc.page_content for doc in docs] == ["good"]


def test_factory_respects_enabled_flag():
    assert make_reranker(Settings(reranker=RerankerSettings(enabled=False))) is None
    assert make_reranker(Settings(reranker=RerankerSettings(enabled=True, model="m"))).model_name == "m"
