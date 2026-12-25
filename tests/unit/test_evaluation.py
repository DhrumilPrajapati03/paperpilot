import math
from unittest.mock import AsyncMock, Mock

import pytest
from src.evaluation.dataset import EvalQuestion, GeneratedQuestion, generate_questions, load_questions, save_questions
from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.evaluation.runner import evaluate, to_markdown


def test_metrics_on_a_known_ranking():
    ranked, relevant = ["a", "b", "c", "d"], {"b", "d"}

    assert recall_at_k(ranked, relevant, 3) == 0.5
    assert reciprocal_rank(ranked, relevant, 3) == 0.5
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k(["b", "d"], relevant, 3) == 1.0
    assert reciprocal_rank(ranked, {"d"}, 3) == 0.0


def test_dataset_round_trip(tmp_path):
    questions = [EvalQuestion(question="Où?", relevant_ids=["1706.03762"])]
    save_questions(tmp_path / "eval" / "q.jsonl", questions)

    assert load_questions(tmp_path / "eval" / "q.jsonl") == questions


async def test_generate_skips_chunks_the_llm_fails_on():
    hits = [{"_source": {"arxiv_id": f"240{i}.00001v2", "chunk_text": "text"}} for i in range(3)]
    opensearch = Mock(index_name="idx")
    opensearch.client.search.return_value = {"hits": {"hits": hits}}
    ollama = Mock()
    ollama.get_langchain_model.return_value.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=[GeneratedQuestion(question="Q1?"), ValueError("bad JSON"), GeneratedQuestion(question="Q2?")]
    )

    questions = await generate_questions(opensearch, ollama, "model", count=3)

    assert [q.question for q in questions] == ["Q1?", "Q2?"]
    assert all("v" not in q.relevant_ids[0] for q in questions)


async def test_evaluate_scores_papers_not_chunks():
    """BM25 ranks the right paper second, behind two chunks of another paper. Reranking puts it first."""
    hits = [{"arxiv_id": i, "chunk_text": i} for i in ("1111.1v1", "1111.1v1", "2222.2v3")]
    opensearch = Mock()
    opensearch.search_unified.return_value = {"hits": hits}
    reranker = Mock(rerank=AsyncMock(side_effect=lambda query, found, k: list(reversed(found))))
    embeddings = Mock(embed_query=AsyncMock())

    results = await evaluate(
        [EvalQuestion(question="q", relevant_ids=["2222.2"])], opensearch, embeddings, reranker, ["bm25", "bm25+rerank"], k=2
    )

    assert [r.mrr for r in results] == [0.5, 1.0]
    assert [r.recall for r in results] == [1.0, 1.0]
    embeddings.embed_query.assert_not_called()
    assert "| bm25+rerank | 1 | 1.000 | 1.000 |" in to_markdown(results, 2)


async def test_evaluate_does_not_hide_search_errors():
    opensearch = Mock()
    opensearch.search_unified.side_effect = ConnectionError("down")

    with pytest.raises(ConnectionError):
        await evaluate([EvalQuestion(question="q", relevant_ids=["1"])], opensearch, Mock(), Mock(), ["bm25"])
    assert opensearch.search_unified.call_args.kwargs["raise_on_error"] is True
