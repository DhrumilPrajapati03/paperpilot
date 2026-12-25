from typing import Optional

from src.config import Settings

from .client import Reranker


def make_reranker(settings: Settings) -> Optional[Reranker]:
    """Create the reranker, or None when it is disabled."""
    if not settings.reranker.enabled:
        return None
    return Reranker(settings.reranker.model, settings.reranker.candidate_multiplier)
