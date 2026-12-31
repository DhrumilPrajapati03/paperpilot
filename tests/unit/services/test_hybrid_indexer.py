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
    opensearch.client = MagicMock()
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


async def reindex_one(service):
    return await service.reindex_paper(PAPER["arxiv_id"], PAPER)


async def reindex_batch(service):
    return await service.index_papers_batch([PAPER], replace_existing=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("reindex", [reindex_one, reindex_batch])
async def test_failed_embedding_keeps_the_old_chunks(reindex):
    service, embeddings = make_service("key")
    embeddings.embed_passages.side_effect = RuntimeError("429 Too Many Requests")

    stats = await reindex(service)

    assert 1 in (stats.get("errors"), stats.get("total_errors"))
    service.opensearch_client.client.delete_by_query.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("reindex", [reindex_one, reindex_batch])
async def test_reindexing_deletes_old_chunks_before_adding_new_ones(reindex):
    service, embeddings = make_service("key")
    calls = []
    embeddings.embed_passages.side_effect = lambda texts, batch_size: calls.append("embed") or [[0.1] * 1024 for _ in texts]
    service.opensearch_client.client.delete_by_query.side_effect = lambda **_: calls.append("delete") or {"deleted": 2}

    def bulk(client, actions, refresh):
        calls.append("index")
        return len(actions), []

    with patch("opensearchpy.helpers.bulk", side_effect=bulk):
        await reindex(service)

    assert calls == ["embed", "delete", "index"]


@pytest.mark.parametrize("raw_text", [None, "", "  "])
def test_paper_without_pdf_text_is_chunked_from_title_and_abstract(raw_text):
    chunks = TextChunker().chunk_paper("A title", "A short abstract.", raw_text, "2501.00001", "1", sections=None)

    assert [chunk.text for chunk in chunks] == ["A title A short abstract."]
