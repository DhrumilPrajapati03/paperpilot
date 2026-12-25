import pytest
from src.config import Settings
from src.dependencies import get_settings
from src.main import app

PROTECTED = ["/api/v1/ask", "/api/v1/stream", "/api/v1/ask-agentic", "/api/v1/feedback", "/api/v1/hybrid-search/"]


@pytest.fixture
def api_key():
    app.dependency_overrides[get_settings] = lambda: Settings(api_key="s3cret")
    yield "s3cret"
    app.dependency_overrides.clear()


@pytest.mark.parametrize("path", PROTECTED)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
async def test_protected_endpoints_reject_bad_keys(client, api_key, path, headers):
    response = await client.post(path, json={"query": "attention"}, headers=headers)
    assert response.status_code == 401


async def test_valid_key_is_accepted(client, api_key):
    response = await client.post("/api/v1/ask", json={"query": "attention"}, headers={"X-API-Key": api_key})
    assert response.status_code == 200


async def test_health_stays_public(client, api_key):
    assert (await client.get("/api/v1/health")).status_code == 200
