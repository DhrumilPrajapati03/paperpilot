"""Evaluation questions, stored one JSON object per line."""

import json
import logging
import random
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

QUESTION_PROMPT = """Write one question that a researcher could ask and that the passage below answers.
The question must make sense to someone who has not seen the passage, so never mention "the passage",
"the paper" or "the authors". Paraphrase instead of copying phrases.

Passage:
{passage}"""


class EvalQuestion(BaseModel):
    question: str = Field(min_length=1)
    relevant_ids: List[str] = Field(min_length=1, description="arXiv IDs of the papers that answer the question")


class GeneratedQuestion(BaseModel):
    question: str = Field(description="The question")


def paper_id(arxiv_id: str) -> str:
    """Drop the version, so 1706.03762v5 and 1706.03762 are the same paper."""
    return arxiv_id.split("v")[0]


def load_questions(path: Path) -> List[EvalQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]
    if not questions:
        raise ValueError(f"{path} contains no questions")
    return questions


def save_questions(path: Path, questions: List[EvalQuestion]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(q.model_dump(), ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")


async def generate_questions(
    opensearch: OpenSearchClient, ollama: OllamaClient, model: str, count: int, seed: int = 0
) -> List[EvalQuestion]:
    """Draw random indexed chunks and have the LLM write a question that each one answers."""
    response = opensearch.client.search(
        index=opensearch.index_name,
        body={
            "size": count,
            "query": {"function_score": {"query": {"match_all": {}}, "random_score": {"seed": seed, "field": "_seq_no"}}},
            "_source": ["arxiv_id", "chunk_text"],
        },
    )
    chunks = [hit["_source"] for hit in response["hits"]["hits"]]
    random.Random(seed).shuffle(chunks)

    llm = ollama.get_langchain_model(model=model).with_structured_output(GeneratedQuestion)
    questions = []
    for number, chunk in enumerate(chunks, 1):
        try:
            result = await llm.ainvoke(QUESTION_PROMPT.format(passage=chunk["chunk_text"][:6000]))
            questions.append(EvalQuestion(question=result.question.strip(), relevant_ids=[paper_id(chunk["arxiv_id"])]))
        except Exception as e:
            logger.warning(f"Skipped chunk {number}: {e}")
    return questions
