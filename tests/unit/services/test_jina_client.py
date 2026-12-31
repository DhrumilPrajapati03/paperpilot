from unittest.mock import AsyncMock, patch

import httpx
import pytest
from src.services.embeddings.jina_client import RATE_LIMIT_WAITS, JinaEmbeddingsClient

OK = {"model": "jina-embeddings-v3", "usage": {"total_tokens": 1}, "data": [{"embedding": [0.1, 0.2]}]}


def make_client(responses):
    """A client whose server gives these (status, headers) answers in order, plus the list of requests it received."""
    answers, requests = iter(responses), []

    def handler(request):
        requests.append(request)
        status, headers = next(answers)
        return httpx.Response(status, headers=headers, json=OK if status == 200 else {})

    client = JinaEmbeddingsClient("key")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, requests


@pytest.fixture
def sleep():
    with patch("src.services.embeddings.jina_client.asyncio.sleep", new_callable=AsyncMock) as mock:
        yield mock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected_wait",
    [
        ({}, RATE_LIMIT_WAITS[0]),
        ({"Retry-After": "7"}, 7),
        ({"Retry-After": "9999"}, 60),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, RATE_LIMIT_WAITS[0]),
    ],
)
async def test_passages_are_retried_after_a_rate_limit(sleep, headers, expected_wait):
    client, requests = make_client([(429, headers), (200, {})])

    assert await client.embed_passages(["text"]) == [[0.1, 0.2]]
    assert len(requests) == 2
    sleep.assert_awaited_once_with(expected_wait)


@pytest.mark.asyncio
async def test_retries_are_limited(sleep):
    client, requests = make_client([(429, {})] * 10)

    with pytest.raises(httpx.HTTPStatusError):
        await client.embed_passages(["text"])
    assert len(requests) == len(RATE_LIMIT_WAITS) + 1


@pytest.mark.asyncio
async def test_other_errors_are_not_retried(sleep):
    client, requests = make_client([(401, {})])

    with pytest.raises(httpx.HTTPStatusError):
        await client.embed_passages(["text"])
    assert len(requests) == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_questions_do_not_wait_for_the_rate_limit(sleep):
    """A question falls back to keyword search instead of keeping the user waiting."""
    client, requests = make_client([(429, {})])

    with pytest.raises(httpx.HTTPStatusError):
        await client.embed_query("question")
    assert len(requests) == 1
    sleep.assert_not_awaited()
