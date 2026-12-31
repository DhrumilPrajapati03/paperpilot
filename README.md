# PaperPilot

Ask questions about recent arXiv papers and get answers with links to the sources. PaperPilot ingests papers
on a schedule, indexes them for keyword and vector search, and answers with an agent running on a local LLM.

![The home page: a question box, example questions, and a diagram of how an answer is made](docs/images/web-ui.png)

## Features

- **Agentic answers:** a LangGraph agent rejects off-topic questions, grades what it retrieved, and rewrites
  the query and searches again when the results are poor.
- **Hybrid search:** BM25 and vector results merged with reciprocal rank fusion in OpenSearch.
- **Reranking:** an optional cross-encoder reorders the candidates before they reach the LLM.
- **Retrieval evaluation:** compare search modes on recall, MRR, nDCG and latency with one command.
- **Paper library:** browse stored papers and get a structured summary of any of them.
- **Three interfaces:** REST API with optional API key, web UI, and Telegram bot.
- **Operations:** Airflow ingestion, Redis answer cache, Langfuse tracing, and CI.

## How it works

```mermaid
flowchart LR
    arXiv --> Airflow --> Docling[Docling PDF parser] --> Postgres[(PostgreSQL)]
    Docling --> Chunks[Chunks + Jina embeddings] --> OS[(OpenSearch)]
    Clients[REST / Web UI / Telegram] --> API[FastAPI]
    API --> Agent[LangGraph agent]
    Agent <--> OS
    Agent <--> Ollama
    API <--> Redis[(Redis)]
    API -.-> Langfuse
```

The agent:

```mermaid
flowchart LR
    Q[Question] --> G{On topic?}
    G -- no --> X[Decline]
    G -- yes --> R[Search + rerank] --> D{Relevant?}
    D -- yes --> A[Answer with sources]
    D -- no --> W[Rewrite query] --> R
```

It gives up after two searches rather than answering from irrelevant papers.

## Screenshots

**A checked answer, in dark mode:** the line under the question shows the steps the agent took.

![An answer with the steps taken: topic check, search, passage check, writing](docs/images/web-ui-dark.png)

**Agent trace in Langfuse:** every step of an answer, with timings, token counts and user feedback.

![Langfuse trace of one agent run](docs/images/langfuse-trace.png)

**Ingestion in Airflow:** fetch, parse, index and report.

![Airflow graph of the paper ingestion pipeline](docs/images/airflow-pipeline.png)

## Quick start

You need Docker with at least 12 GB of memory. On 8 GB, answers can fail while Airflow is parsing papers; run
`docker compose stop airflow opensearch-dashboards` once they are loaded. A free [Jina AI](https://jina.ai/embeddings/) key turns on hybrid
search; without one, papers are indexed for keyword search only and need reindexing once you add a key.

```bash
cp .env.example .env          # then set JINA_API_KEY, if you have one
docker compose up --build -d
docker compose exec ollama ollama pull llama3.2:1b
```

Open Airflow at http://localhost:8080 and trigger `arxiv_paper_ingestion` to load papers. Then:

```bash
curl -X POST http://localhost:8000/api/v1/ask-agentic \
  -H "Content-Type: application/json" \
  -d '{"query": "How does self-attention work?", "top_k": 3}'
```

The web UI is at http://localhost:8000. **Quick** streams an answer from one search; **Checked** uses the agent.
You can also browse the library, search passages directly, and reopen recent questions, which are kept in your browser.
It is plain HTML, CSS and JavaScript in [src/web](src/web), served by the API, with no build step.

## API

Interactive docs are at http://localhost:8000/docs.

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/ask-agentic` | Answer with the agent |
| `POST /api/v1/ask` | Answer with a single search, cached |
| `POST /api/v1/stream` | Same as `/ask`, streamed |
| `POST /api/v1/hybrid-search/` | Search without an LLM |
| `GET /api/v1/papers` | List stored papers |
| `GET /api/v1/papers/{arxiv_id}` | One paper |
| `GET /api/v1/papers/{arxiv_id}/summary` | Structured summary by the LLM |
| `POST /api/v1/feedback` | Rate an answer in Langfuse |
| `GET /api/v1/health` | Service status |

## Configuration

Every option is listed in [.env.example](.env.example). The main ones:

| Variable | Effect |
|---|---|
| `JINA_API_KEY` | Embeddings for hybrid search. Empty means keyword search only |
| `POSTGRES_HOST_PORT` | Port Postgres is published on, if 5432 is taken |
| `OLLAMA_MODEL` | Local LLM. Larger models follow the agent's structured output more reliably |
| `API_KEY` | When set, all endpoints except health require it in `X-API-Key` |
| `RERANKER__ENABLED` | Turn on reranking. The model downloads on first use |
| `TELEGRAM__ENABLED`, `TELEGRAM__BOT_TOKEN` | Turn on the Telegram bot |
| `LANGFUSE__PUBLIC_KEY`, `LANGFUSE__SECRET_KEY` | Turn on tracing |

## Evaluating retrieval

With the services running and papers indexed:

```bash
export OPENSEARCH__HOST=http://localhost:9200 OLLAMA_HOST=http://localhost:11434
uv run python -m src.evaluation generate --count 50
uv run python -m src.evaluation run --k 5
```

`generate` has the LLM write a question for each of 50 random chunks and saves them to `eval/questions.jsonl`.
Review that file first: small models write some poor questions. `run` compares BM25 and hybrid search, each
with and without reranking, and saves the scores to `eval/results.json`.

Generated questions tend to reuse the wording of their source, which favours keyword search. Hand-written
questions in the same format give a fairer comparison.

## Development

```bash
uv sync
uv run pytest tests/unit tests/api   # no running services needed
uv run ruff check src tests
```

`tests/integration` calls the live arXiv API.

## License

MIT. See [LICENSE](LICENSE), which also carries the notice of the open-source project this one started from.
