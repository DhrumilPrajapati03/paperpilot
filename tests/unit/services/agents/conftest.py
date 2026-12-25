"""Shared fixtures for the agent tests."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.services.agents.context import Context
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient


@pytest.fixture
def mock_opensearch_client():
    """OpenSearch client that returns two transformer papers."""
    client = Mock(spec=OpenSearchClient)
    client.search_unified.return_value = {
        "total": 2,
        "hits": [
            {
                "chunk_text": "Transformers are neural network architectures based on self-attention mechanisms.",
                "arxiv_id": "1706.03762",
                "title": "Attention Is All You Need",
                "authors": "Ashish Vaswani, Noam Shazeer",
                "score": 0.95,
                "section_name": "Introduction",
            },
            {
                "chunk_text": "BERT is a bidirectional transformer pre-trained on unlabeled text.",
                "arxiv_id": "1810.04805",
                "title": "BERT: Pre-training of Deep Bidirectional Transformers",
                "authors": "Jacob Devlin, Ming-Wei Chang",
                "score": 0.87,
                "section_name": "Abstract",
            },
        ],
    }
    return client


@pytest.fixture
def mock_jina_embeddings_client():
    """Embeddings client that returns a fixed 1024-dimension vector."""
    client = Mock(spec=JinaEmbeddingsClient)
    client.embed_query = AsyncMock(return_value=[0.1] * 1024)
    return client


@pytest.fixture
def mock_ollama_client():
    """Ollama client. Tests that reach the LLM set get_langchain_model themselves."""
    return Mock(spec=OllamaClient)


@pytest.fixture
def test_context(mock_ollama_client, mock_opensearch_client, mock_jina_embeddings_client):
    """Runtime context with mocked clients and tracing disabled."""
    return Context(
        ollama_client=mock_ollama_client,
        opensearch_client=mock_opensearch_client,
        embeddings_client=mock_jina_embeddings_client,
        langfuse_tracer=None,
    )


@pytest.fixture
def sample_human_message():
    return HumanMessage(content="What is machine learning?")


@pytest.fixture
def sample_ai_message():
    return AIMessage(content="Machine learning is a subset of AI.")


@pytest.fixture
def sample_tool_message():
    return ToolMessage(
        content="Transformers are neural network architectures based on self-attention mechanisms.",
        name="retrieve_papers",
        tool_call_id="retrieve_1",
    )
