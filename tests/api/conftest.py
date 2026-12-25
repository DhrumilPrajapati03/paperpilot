from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from src.config import LangfuseSettings, Settings
from src.main import app
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

HIT = {
    "arxiv_id": "1706.03762v5",
    "title": "Attention Is All You Need",
    "authors": "Ashish Vaswani, Noam Shazeer",
    "abstract": "We propose the Transformer.",
    "published_date": "2017-06-12",
    "pdf_url": "https://arxiv.org/pdf/1706.03762v5",
    "chunk_text": "The Transformer relies entirely on self-attention.",
    "chunk_id": "chunk-1",
    "section_name": "Introduction",
    "score": 0.9,
}


@pytest.fixture
def services():
    """Mocked versions of every external service the API connects to."""
    opensearch = Mock(spec=OpenSearchClient)
    opensearch.client = MagicMock()
    opensearch.index_name = "test-index"
    opensearch.health_check.return_value = True
    opensearch.setup_indices.return_value = {}
    opensearch.get_index_stats.return_value = {"index_name": "test-index", "document_count": 1}
    opensearch.search_unified.side_effect = lambda **_: {"total": 1, "hits": [dict(HIT)]}

    embeddings = Mock(spec=JinaEmbeddingsClient)
    embeddings.embed_query = AsyncMock(return_value=[0.1] * 1024)

    async def stream(**_):
        yield {"response": "Attention "}
        yield {"response": "helps.", "done": True}

    ollama = Mock(spec=OllamaClient)
    ollama.generate_rag_answer = AsyncMock(return_value={"answer": "Attention helps."})
    ollama.generate_rag_answer_stream = stream

    return Mock(database=MagicMock(), opensearch=opensearch, embeddings=embeddings, ollama=ollama)


@pytest.fixture
async def client(services):
    """HTTP client for an app that started up with mocked services and no Redis."""
    untraced = Settings(langfuse=LangfuseSettings(enabled=False))
    with (
        patch("src.main.make_database", return_value=services.database),
        patch("src.main.make_opensearch_client", return_value=services.opensearch),
        patch("src.main.make_embeddings_service", return_value=services.embeddings),
        patch("src.main.make_ollama_client", return_value=services.ollama),
        patch("src.main.make_langfuse_tracer", return_value=LangfuseTracer(untraced)),
        patch("src.main.make_cache_client", side_effect=ConnectionError("no Redis in tests")),
        patch("src.main.make_telegram_service", return_value=None),
        patch("src.routers.ping.OllamaClient") as health_ollama,
    ):
        health_ollama.return_value.health_check = AsyncMock(return_value={"status": "healthy", "message": "ok"})

        async with LifespanManager(app) as manager:
            async with AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client:
                yield client
