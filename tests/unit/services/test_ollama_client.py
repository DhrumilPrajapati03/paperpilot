"""Tests for OllamaClient's LangChain integration."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from src.config import Settings
from src.services.agents.models import GuardrailScoring
from src.services.ollama.client import OllamaClient


@pytest.fixture
def fake_ollama():
    """Local HTTP server that answers /api/chat like Ollama and records the requests."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            reply = {
                "model": body["model"],
                "created_at": "2025-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": json.dumps({"score": 85, "reason": "On topic"})},
                "done": True,
                "done_reason": "stop",
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode() + b"\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()


async def test_langchain_model_returns_structured_output(fake_ollama):
    """The model calls the configured server and parses replies into the agent's schemas."""
    url, requests = fake_ollama
    client = OllamaClient(Settings(ollama_host=url))

    llm = client.get_langchain_model(model="llama3.2:3b", temperature=0.3)
    result = await llm.with_structured_output(GuardrailScoring).ainvoke("Is this on topic?")

    assert result == GuardrailScoring(score=85, reason="On topic")
    path, body = requests[0]
    assert path == "/api/chat"
    assert body["model"] == "llama3.2:3b"
    assert body["options"]["temperature"] == 0.3
