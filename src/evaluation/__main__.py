"""Command line: python -m src.evaluation generate | run"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from src.config import get_settings
from src.evaluation.dataset import generate_questions, load_questions, save_questions
from src.evaluation.runner import MODES, evaluate, to_markdown
from src.services.embeddings.factory import make_embeddings_service
from src.services.ollama.factory import make_ollama_client
from src.services.opensearch.factory import make_opensearch_client
from src.services.reranker.client import Reranker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.evaluation", description="Evaluate retrieval quality")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="write questions from indexed chunks with the local LLM")
    generate.add_argument("--count", type=int, default=50)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--output", type=Path, default=Path("eval/questions.jsonl"))

    run = commands.add_parser("run", help="compare retrieval modes")
    run.add_argument("--dataset", type=Path, default=Path("eval/questions.jsonl"))
    run.add_argument("--k", type=int, default=5)
    run.add_argument("--modes", nargs="+", choices=MODES, help="default: all that can run")
    run.add_argument("--output", type=Path, default=Path("eval/results.json"))
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    settings = get_settings()
    opensearch = make_opensearch_client()
    if not opensearch.health_check():
        sys.exit(f"OpenSearch is not reachable at {settings.opensearch.host}")

    if args.command == "generate":
        questions = await generate_questions(opensearch, make_ollama_client(), settings.ollama_model, args.count, args.seed)
        if not questions:
            sys.exit("No questions were generated. Is the index empty, or Ollama down?")
        save_questions(args.output, questions)
        print(f"Wrote {len(questions)} questions to {args.output}. Review them before using the scores.")
        return

    modes = args.modes or list(MODES)
    if not settings.jina_api_key:
        if args.modes and any(mode.startswith("hybrid") for mode in modes):
            sys.exit("Hybrid modes need JINA_API_KEY")
        modes = [mode for mode in modes if not mode.startswith("hybrid")]
        print("JINA_API_KEY is not set, so hybrid modes are skipped")

    results = await evaluate(
        load_questions(args.dataset),
        opensearch,
        make_embeddings_service(),
        Reranker(settings.reranker.model),
        modes,
        args.k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"k": args.k, "results": [r.model_dump() for r in results]}, indent=2))
    print(to_markdown(results, args.k))


if __name__ == "__main__":
    asyncio.run(main())
