"""The indexing task of the Airflow pipeline. Its module does not import Airflow, so it can run here."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from src.models.paper import Paper
from src.services.indexing.hybrid_indexer import HybridIndexingService

NOW = datetime.now(timezone.utc)


def make_paper(arxiv_id, age_days):
    created = NOW - timedelta(days=age_days)
    return Paper(
        arxiv_id=arxiv_id,
        title="T",
        authors=["X"],
        abstract="A",
        categories=["cs.AI"],
        published_date=created,
        pdf_url="",
        created_at=created,
    )


@pytest.fixture
def pipeline(monkeypatch):
    """Runs the task with one new and two old papers. Returns run(indexed, failing) -> (IDs it tried, task instance)."""
    monkeypatch.syspath_prepend("airflow/dags")
    from arxiv_ingestion import indexing

    engine = create_engine("sqlite://")
    Paper.__table__.create(engine)
    with Session(engine) as session:
        session.add_all([make_paper("new", 0), make_paper("old-1", 5), make_paper("old-2", 5)])
        session.commit()

    @contextmanager
    def get_session():
        with Session(engine) as session:
            yield session

    tried = []
    ti = MagicMock()
    ti.xcom_pull.return_value = None

    def run(indexed, failing=()):
        async def index_paper(paper, replace_existing):
            tried.append(paper["arxiv_id"])
            failed = paper["arxiv_id"] in failing
            done = 0 if failed else 1
            return {"chunks_created": done, "chunks_indexed": done, "embeddings_generated": done, "errors": int(failed)}

        service = HybridIndexingService(MagicMock(), MagicMock(), MagicMock())
        service.index_paper = AsyncMock(side_effect=index_paper)
        search = MagicMock()
        search.client.search.return_value = {"aggregations": {"papers": {"buckets": [{"key": key} for key in indexed]}}}

        monkeypatch.setattr(indexing, "make_database", lambda: MagicMock(get_session=get_session))
        monkeypatch.setattr(indexing, "make_hybrid_indexing_service", lambda: service)
        monkeypatch.setattr(indexing, "make_opensearch_client_fresh", lambda: search)
        return indexing.index_papers_hybrid(ti=ti)

    return run, tried, ti


def test_task_succeeds_when_every_paper_is_indexed(pipeline):
    run, tried, _ = pipeline

    assert run(indexed=["old-1", "old-2"])["failed_papers"] == []
    assert tried == ["new"]


def test_task_fails_and_names_the_papers_that_were_not_indexed(pipeline):
    run, tried, ti = pipeline

    with pytest.raises(RuntimeError, match="1 of 2 papers could not be indexed: new$"):
        run(indexed=["old-1"], failing=["new"])

    assert tried == ["new", "old-2"]  # One failure does not stop the others
    assert ti.xcom_push.call_args.kwargs["value"]["failed_papers"] == ["new"]


def test_old_papers_missing_from_the_index_are_indexed_again(pipeline):
    run, tried, _ = pipeline

    run(indexed=["new", "old-1"])

    assert sorted(tried) == ["new", "old-2"]
