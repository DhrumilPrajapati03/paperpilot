from unittest.mock import AsyncMock, MagicMock, patch

from src.config import TelegramSettings
from src.services.telegram.bot import TelegramBot
from src.services.telegram.factory import make_telegram_service


class TestTelegramBot:
    """Test Telegram bot."""

    def test_bot_creation(self):
        """Test creating bot instance."""
        bot = TelegramBot(
            bot_token="test_token",
            opensearch_client=MagicMock(),
            embeddings_client=MagicMock(),
            agent=MagicMock(),
        )

        assert bot.bot_token == "test_token"
        assert bot.opensearch is not None
        assert bot.embeddings is not None
        assert bot.agent is not None


class TestTelegramSettings:
    """Test Telegram settings."""

    def test_default_settings(self):
        """Test default settings."""
        # Explicitly set default values to test the schema, ignoring .env
        settings = TelegramSettings(bot_token="", enabled=False)
        assert settings.enabled is False
        assert settings.bot_token == ""

    def test_custom_settings(self):
        """Test custom settings."""
        settings = TelegramSettings(bot_token="test", enabled=True)
        assert settings.enabled is True
        assert settings.bot_token == "test"


class TestTelegramFactory:
    """Test factory."""

    @patch("src.services.telegram.factory.get_settings")
    def test_factory_disabled(self, mock_settings):
        """Test factory returns None when disabled."""
        mock_settings.return_value.telegram.enabled = False
        bot = make_telegram_service(
            opensearch_client=MagicMock(),
            embeddings_client=MagicMock(),
            agent=MagicMock(),
        )
        assert bot is None

    @patch("src.services.telegram.factory.get_settings")
    def test_factory_no_token(self, mock_settings):
        """Test factory returns None without token."""
        mock_settings.return_value.telegram.enabled = True
        mock_settings.return_value.telegram.bot_token = ""
        bot = make_telegram_service(
            opensearch_client=MagicMock(),
            embeddings_client=MagicMock(),
            agent=MagicMock(),
        )
        assert bot is None

    @patch("src.services.telegram.factory.get_settings")
    def test_factory_success(self, mock_settings):
        """Test factory creates bot."""
        mock_settings.return_value.telegram.enabled = True
        mock_settings.return_value.telegram.bot_token = "test_token"
        bot = make_telegram_service(
            opensearch_client=MagicMock(),
            embeddings_client=MagicMock(),
            agent=MagicMock(),
        )
        assert bot is not None
        assert bot.bot_token == "test_token"


class TestTelegramQuestions:
    """Test answering questions."""

    async def ask(self, agent_ask):
        update = MagicMock()
        update.message.text = "What is attention?"
        update.message.chat.send_action = AsyncMock()
        update.message.reply_text = AsyncMock()
        update.effective_user.id = 7
        agent = MagicMock(ask=agent_ask)
        bot = TelegramBot("token", opensearch_client=MagicMock(), embeddings_client=MagicMock(), agent=agent)
        await bot._handle_question(update, MagicMock())
        return update.message.reply_text.call_args.args[0]

    async def test_answer_comes_from_the_agent(self):
        agent_ask = AsyncMock(return_value={"answer": "It weighs tokens.", "sources": ["https://arxiv.org/pdf/1706.03762.pdf"]})

        reply = await self.ask(agent_ask)

        agent_ask.assert_awaited_once_with(query="What is attention?", user_id="telegram_7")
        assert reply == "It weighs tokens.\n\nSources:\n1. https://arxiv.org/abs/1706.03762"

    async def test_long_answer_fits_and_keeps_sources(self):
        reply = await self.ask(AsyncMock(return_value={"answer": "x" * 9000, "sources": ["https://arxiv.org/pdf/1.pdf"]}))

        assert len(reply) == 4096
        assert reply.endswith("https://arxiv.org/abs/1")

    async def test_errors_are_not_leaked(self):
        reply = await self.ask(AsyncMock(side_effect=RuntimeError("secret-host refused")))

        assert "secret-host" not in reply
