import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ..models import ReasoningStep, SourceItem, ToolArtefact

logger = logging.getLogger(__name__)


def get_latest_documents(messages: List) -> List[Document]:
    """Get the documents returned by the latest retrieval.

    :param messages: List of messages from graph state
    :returns: Retrieved chunks in search rank order, or an empty list
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.name == "retrieve_papers":
            return msg.artifact or []

    return []


def extract_sources_from_tool_messages(messages: List) -> List[SourceItem]:
    """Extract the papers behind the latest retrieval.

    Earlier retrievals are skipped because the answer only uses the latest one.
    Papers are listed once each, in search rank order.

    :param messages: List of messages from graph state
    :returns: List of SourceItem objects
    """
    sources = {}
    for doc in get_latest_documents(messages):
        arxiv_id = doc.metadata["arxiv_id"].split("v")[0]  # Drop the version, e.g. 1706.03762v5
        if arxiv_id in sources:
            continue
        authors = doc.metadata.get("authors") or ""
        sources[arxiv_id] = SourceItem(
            arxiv_id=arxiv_id,
            title=doc.metadata.get("title") or "",
            authors=[name.strip() for name in authors.split(",") if name.strip()],
            url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            relevance_score=doc.metadata.get("score") or 0.0,
        )

    return list(sources.values())


def extract_tool_artefacts(messages: List) -> List[ToolArtefact]:
    """Extract tool artifacts from messages.

    :param messages: List of messages from graph state
    :returns: List of ToolArtefact objects
    """
    artefacts = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            artefact = ToolArtefact(
                tool_name=getattr(msg, "name", "unknown"),
                tool_call_id=getattr(msg, "tool_call_id", ""),
                content=msg.content,
                metadata={},
            )
            artefacts.append(artefact)

    return artefacts


def create_reasoning_step(
    step_name: str,
    description: str,
    metadata: Optional[Dict] = None,
) -> ReasoningStep:
    """Create a reasoning step record.

    :param step_name: Name of the step/node
    :param description: Human-readable description
    :param metadata: Additional metadata
    :returns: ReasoningStep object
    """
    return ReasoningStep(
        step_name=step_name,
        description=description,
        metadata=metadata or {},
    )


def filter_messages(messages: List) -> List[AIMessage | HumanMessage]:
    """Filter messages to include only HumanMessage and AIMessage types.

    Excludes tool messages and other internal message types.

    :param messages: List of messages to filter
    :returns: Filtered list of messages
    """
    return [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))]


def get_latest_query(messages: List) -> str:
    """Get the latest user query from messages.

    :param messages: List of messages
    :returns: Latest query text
    :raises ValueError: If no user query found
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content

    raise ValueError("No user query found in messages")


def get_latest_context(messages: List) -> str:
    """Get the latest context from tool messages.

    :param messages: List of messages
    :returns: Latest context text or empty string
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            return msg.content if hasattr(msg, "content") else ""

    return ""
