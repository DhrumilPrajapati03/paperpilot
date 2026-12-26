from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from src.db.interfaces.postgresql import Base
from src.dependencies import get_db_session
from src.main import app
from src.models.paper import Paper
from src.schemas.api.papers import PaperSummary

SUMMARY = PaperSummary(tldr="t", problem="p", method="m", results="r", limitations="Not stated")


def make_paper(arxiv_id, year, **extra):
    return Paper(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["A One"],
        abstract="An abstract.",
        categories=["cs.AI"],
        published_date=datetime(year, 1, 1),
        pdf_url="https://arxiv.org/pdf/x",
        **extra,
    )


@pytest.fixture(autouse=True)
def library():
    """In-memory database holding three papers."""
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([make_paper("1706.03762v5", 2017, raw_text="Full text"), make_paper("2401.00001v1", 2024)])
        session.add(make_paper("cs/0112017v1", 2001))
        session.commit()
        app.dependency_overrides[get_db_session] = lambda: session
        yield
        app.dependency_overrides.clear()
    engine.dispose()


async def test_list_is_paginated_newest_first(client):
    data = (await client.get("/api/v1/papers", params={"limit": 2})).json()

    assert data["total"] == 3
    assert [paper["arxiv_id"] for paper in data["papers"]] == ["2401.00001v1", "1706.03762v5"]


@pytest.mark.parametrize("arxiv_id", ["1706.03762", "1706.03762v5", "cs/0112017"])
async def test_get_paper_with_or_without_version(client, arxiv_id):
    response = await client.get(f"/api/v1/papers/{arxiv_id}")

    assert response.status_code == 200
    assert response.json()["arxiv_id"].startswith(arxiv_id)


@pytest.mark.parametrize("path", ["9999.99999", "9999.99999/summary"])
async def test_unknown_paper_is_404(client, path):
    assert (await client.get(f"/api/v1/papers/{path}")).status_code == 404


async def test_summary_uses_the_full_text(client, services):
    llm = Mock()
    llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=SUMMARY)
    services.ollama.get_langchain_model.return_value = llm

    data = (await client.get("/api/v1/papers/1706.03762/summary")).json()

    assert data["summary"] == SUMMARY.model_dump()
    assert data["full_text_used"] is True
    prompt = llm.with_structured_output.return_value.ainvoke.call_args.args[0]
    assert "Full text" in prompt
    assert "- tldr: The paper in one or two sentences" in prompt


async def test_summary_reports_llm_failure(client, services):
    services.ollama.get_langchain_model.side_effect = ConnectionError("down")

    assert (await client.get("/api/v1/papers/2401.00001/summary")).status_code == 502
