"""Tests for AgenticRAGService using LangGraph 2.0 Runtime pattern."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.dependencies import get_agentic_rag_service
from src.main import app
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.agents.models import GradeDocuments, GuardrailScoring
from src.services.agents.nodes.rewrite_query_node import QueryRewriteOutput


@pytest.fixture
def test_service(mock_opensearch_client, mock_ollama_client, mock_jina_embeddings_client):
    """Create AgenticRAGService with mocked dependencies."""
    config = GraphConfig(
        model="llama3.2:1b",
        temperature=0.0,
        top_k=3,
        use_hybrid=True,
        max_retrieval_attempts=2,
        guardrail_threshold=60,
    )
    return AgenticRAGService(
        opensearch_client=mock_opensearch_client,
        ollama_client=mock_ollama_client,
        embeddings_client=mock_jina_embeddings_client,
        langfuse_tracer=None,
        graph_config=config,
    )


class TestAgenticRAGServiceInitialization:
    """Tests for service initialization."""

    def test_service_initialization(self, test_service):
        """Test that service initializes correctly."""
        assert test_service.opensearch is not None
        assert test_service.ollama is not None
        assert test_service.embeddings is not None
        assert test_service.graph is not None
        assert test_service.graph_config is not None

    def test_graph_config_values(self, test_service):
        """Test graph configuration values."""
        assert test_service.graph_config.model == "llama3.2:1b"
        assert test_service.graph_config.top_k == 3
        assert test_service.graph_config.use_hybrid is True
        assert test_service.graph_config.max_retrieval_attempts == 2
        assert test_service.graph_config.guardrail_threshold == 60


class TestAgenticRAGAskMethod:
    """Tests for the ask() method."""

    @pytest.mark.asyncio
    async def test_ask_empty_query_validation(self, test_service):
        """Test that empty query raises ValueError."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await test_service.ask(query="")

        with pytest.raises(ValueError, match="Query cannot be empty"):
            await test_service.ask(query="   ")

    @pytest.mark.asyncio
    async def test_ask_with_model_override(self, test_service):
        """Test ask method with model parameter override."""
        mock_final_state = {
            "messages": [
                HumanMessage(content="Test query"),
                AIMessage(content="Test answer"),
            ],
            "retrieval_attempts": 0,
            "guardrail_result": GuardrailScoring(score=85, reason="Relevant"),
            "sources": [],
            "relevant_sources": [],
            "grading_results": [],
            "metadata": {},
            "original_query": "Test query",
            "rewritten_query": None,
            "routing_decision": "generate_answer",
            "relevant_tool_artefacts": None,
        }

        test_service.graph.ainvoke = AsyncMock(return_value=mock_final_state)

        result = await test_service.ask(query="Test query", model="llama3.2:3b")

        assert result is not None
        # Verify graph was called
        test_service.graph.ainvoke.assert_called_once()
        assert test_service.graph.ainvoke.call_args.kwargs["context"].model_name == "llama3.2:3b"


class TestAgenticRAGGraphVisualization:
    """Tests for graph visualization methods."""

    def test_get_graph_mermaid(self, test_service):
        """Test Mermaid diagram generation."""
        mermaid = test_service.get_graph_mermaid()

        assert isinstance(mermaid, str)
        assert len(mermaid) > 0
        assert "graph" in mermaid.lower() or "flowchart" in mermaid.lower()


class TestAgenticRAGErrorHandling:
    """Tests for error handling scenarios."""

    @pytest.mark.asyncio
    async def test_ask_with_graph_execution_error(self, test_service):
        """Test error handling when graph execution fails."""
        # Mock graph to raise an exception
        test_service.graph.ainvoke = AsyncMock(side_effect=Exception("Graph execution failed"))

        with pytest.raises(Exception, match="Graph execution failed"):
            await test_service.ask(query="Test query")


class TestAgenticRAGFullWorkflow:
    """Tests that run the real graph, with only the external clients mocked."""

    @pytest.fixture
    def scripted_llm(self, mock_ollama_client):
        """LLM that rejects the first retrieval, rewrites the query, then accepts the second."""
        replies = {
            GuardrailScoring: [GuardrailScoring(score=90, reason="On topic")],
            GradeDocuments: [
                GradeDocuments(binary_score="no", reasoning="Off topic"),
                GradeDocuments(binary_score="yes", reasoning="Relevant"),
            ],
            QueryRewriteOutput: [QueryRewriteOutput(rewritten_query="transformer self-attention", reasoning="Specific")],
        }
        llm = Mock()
        llm.with_structured_output.side_effect = lambda schema: Mock(
            ainvoke=AsyncMock(side_effect=lambda prompt: replies[schema].pop(0))
        )
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="Final answer"))
        mock_ollama_client.get_langchain_model.return_value = llm
        return llm

    @pytest.mark.asyncio
    async def test_overrides_reach_search_and_llm(
        self, test_service, scripted_llm, mock_opensearch_client, mock_ollama_client, mock_jina_embeddings_client
    ):
        """Per-request settings apply to every search and LLM call, including after a rewrite."""
        result = await test_service.ask(
            query="attention stuff", model="llama3.2:3b", top_k=7, use_hybrid=False, categories=["cs.AI"]
        )

        assert result["answer"] == "Final answer"
        assert result["rewritten_query"] == "transformer self-attention"
        assert result["retrieval_attempts"] == 2
        assert result["chunks_used"] == 2  # Found by the search, although 7 were requested
        assert result["sources"] == ["https://arxiv.org/pdf/1706.03762.pdf", "https://arxiv.org/pdf/1810.04805.pdf"]

        searches = [call.kwargs for call in mock_opensearch_client.search_unified.call_args_list]
        assert [search["query"] for search in searches] == ["attention stuff", "transformer self-attention"]
        assert all(search["size"] == 7 and search["use_hybrid"] is False for search in searches)
        assert all(search["categories"] == ["cs.AI"] for search in searches)
        mock_jina_embeddings_client.embed_query.assert_not_called()

        models = {call.kwargs["model"] for call in mock_ollama_client.get_langchain_model.call_args_list}
        assert models == {"llama3.2:3b"}

    @pytest.mark.asyncio
    async def test_defaults_come_from_graph_config(self, test_service, scripted_llm, mock_opensearch_client):
        """Without overrides, the search uses the service's own configuration."""
        await test_service.ask(query="attention stuff")

        search = mock_opensearch_client.search_unified.call_args.kwargs
        assert search["size"] == 3
        assert search["use_hybrid"] is True
        assert search["categories"] is None

    @pytest.mark.asyncio
    async def test_out_of_scope_question_uses_no_chunks(self, test_service, scripted_llm, mock_opensearch_client):
        """A question rejected by the guardrail reports no chunks and no sources."""
        scripted_llm.with_structured_output.side_effect = lambda schema: Mock(
            ainvoke=AsyncMock(return_value=GuardrailScoring(score=5, reason="Off topic"))
        )

        result = await test_service.ask(query="best pizza")

        mock_opensearch_client.search_unified.assert_not_called()
        assert result["chunks_used"] == 0
        assert result["sources"] == []

    @pytest.mark.asyncio
    async def test_no_sources_when_all_retrievals_are_rejected(self, test_service, scripted_llm, mock_ollama_client):
        """Papers the grader rejected are not listed as sources."""
        replies = {
            GuardrailScoring: GuardrailScoring(score=90, reason="On topic"),
            GradeDocuments: GradeDocuments(binary_score="no", reasoning="Off topic"),
            QueryRewriteOutput: QueryRewriteOutput(rewritten_query="another query", reasoning="Retry"),
        }
        scripted_llm.with_structured_output.side_effect = lambda schema: Mock(ainvoke=AsyncMock(return_value=replies[schema]))

        result = await test_service.ask(query="attention stuff")

        assert "couldn't find relevant research papers" in result["answer"]
        assert result["reasoning_steps"][-1] == "Declined to answer"
        assert result["sources"] == []
        assert result["chunks_used"] == 0

    def test_endpoint_returns_sources(self, test_service, scripted_llm):
        """The real service output, sources included, fits the API response schema."""
        app.dependency_overrides[get_agentic_rag_service] = lambda: test_service
        try:
            response = TestClient(app).post("/api/v1/ask-agentic", json={"query": "attention stuff"})
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json()["chunks_used"] == 2
        assert response.json()["sources"] == [
            "https://arxiv.org/pdf/1706.03762.pdf",
            "https://arxiv.org/pdf/1810.04805.pdf",
        ]
