from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from src.services.indexing.hybrid_indexer import HybridIndexingService
from src.services.indexing.text_chunker import TextChunker
from src.services.opensearch.client import OpenSearchClient

PAPER = {"id": "1", "arxiv_id": "2501.00001", "title": "T", "abstract": "A", "raw_text": "word " * 700, "authors": ["X"]}


def make_service(api_key):
    embeddings = MagicMock(api_key=api_key)
    embeddings.embed_passages = AsyncMock(side_effect=lambda texts, batch_size: [[0.1] * 1024 for _ in texts])
    opensearch = OpenSearchClient("http://localhost:9200", MagicMock())
    return HybridIndexingService(TextChunker(), embeddings, opensearch), embeddings


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", ["", "key"])
async def test_index_paper_with_and_without_jina_key(api_key):
    service, embeddings = make_service(api_key)

    with patch("opensearchpy.helpers.bulk", side_effect=lambda client, actions, refresh: (len(actions), [])) as bulk:
        stats = await service.index_paper(PAPER)

    documents = [action["_source"] for action in bulk.call_args.args[1]]
    assert stats["errors"] == 0
    assert stats["chunks_indexed"] == len(documents) > 0
    assert stats["embeddings_generated"] == (len(documents) if api_key else 0)
    assert all(("embedding" in document) == bool(api_key) for document in documents)
    assert embeddings.embed_passages.called == bool(api_key)


@pytest.mark.parametrize("raw_text", [None, "", "  "])
def test_paper_without_pdf_text_is_chunked_from_title_and_abstract(raw_text):
    chunks = TextChunker().chunk_paper("A title", "A short abstract.", raw_text, "2501.00001", "1", sections=None)

    assert [chunk.text for chunk in chunks] == ["A title A short abstract."]
