from unittest.mock import create_autospec

import pytest
from langfuse import Langfuse
from src.config import LangfuseSettings, Settings
from src.services.langfuse.client import LangfuseTracer
from src.services.langfuse.tracer import RAGTracer


@pytest.fixture
def disabled():
    return LangfuseTracer(Settings(langfuse=LangfuseSettings(enabled=False)))


@pytest.fixture
def enabled(disabled):
    """Tracer whose client only accepts calls that exist in the installed Langfuse SDK."""
    disabled.client = create_autospec(Langfuse, instance=True)
    return disabled


def run_request(tracer):
    rag = RAGTracer(tracer)
    with rag.trace_request("user", "question") as trace:
        with rag.trace_search(trace, "question", 3) as span:
            rag.end_search(span, [{}], ["1706.03762"], 1)
        rag.end_request(trace, "answer", 0.1)
    return trace


def test_request_works_with_tracing_off(disabled):
    assert run_request(disabled) is None


def test_request_records_root_and_child_spans(enabled):
    trace = run_request(enabled)

    assert enabled.client.start_as_current_span.call_args.kwargs["name"] == "rag_request"
    trace.update_trace.assert_called_once_with(user_id="user", session_id="session_user")
    assert trace.start_span.call_args.kwargs["name"] == "search_retrieval"
    assert trace.start_span.return_value.update.call_args.kwargs["output"]["chunks_returned"] == 1
    trace.start_span.return_value.end.assert_called_once()


def test_feedback_is_sent_as_a_score(enabled):
    assert enabled.submit_feedback(trace_id="abc", score=1.0) is True
    assert enabled.client.create_score.call_args.kwargs["trace_id"] == "abc"
