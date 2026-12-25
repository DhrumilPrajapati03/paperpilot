import logging
from typing import Optional

from src.config import get_settings
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.telegram.bot import TelegramBot

logger = logging.getLogger(__name__)


def make_telegram_service(
    opensearch_client,
    embeddings_client,
    agent: AgenticRAGService,
) -> Optional[TelegramBot]:
    """
    Create Telegram bot if enabled.

    Args:
        opensearch_client: OpenSearch client
        embeddings_client: Embeddings service client
        agent: RAG agent that answers the questions

    Returns:
        TelegramBot instance or None if disabled
    """
    settings = get_settings()

    if not settings.telegram.enabled:
        logger.info("Telegram bot is disabled")
        return None

    if not settings.telegram.bot_token:
        logger.warning("Telegram bot token not configured")
        return None

    bot = TelegramBot(
        bot_token=settings.telegram.bot_token,
        opensearch_client=opensearch_client,
        embeddings_client=embeddings_client,
        agent=agent,
    )

    logger.info("Telegram bot created successfully")
    return bot
