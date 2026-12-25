import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from src.dependencies import OllamaDep, SessionDep, SettingsDep
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.schemas.api.papers import PaperItem, PaperListResponse, PaperSummary, PaperSummaryResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/papers", tags=["papers"])

# Ollama's default context is about 4,000 tokens, so leave room for the instructions and the reply
MAX_TEXT_CHARS = 10_000

SUMMARY_PROMPT = """Summarize this research paper for a technical reader.
Use only the text below. If something is not covered, write "Not stated".

Title: {title}

Abstract: {abstract}

Start of the paper:
{text}"""


def _get_paper(session, arxiv_id: str) -> Paper:
    paper = PaperRepository(session).find_by_arxiv_id(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"Paper {arxiv_id} is not in the library")
    return paper


@router.get("", response_model=PaperListResponse)
def list_papers(
    session: SessionDep, limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0)] = 0
) -> PaperListResponse:
    """List stored papers, newest first."""
    repository = PaperRepository(session)
    papers = [PaperItem.model_validate(paper) for paper in repository.get_all(limit=limit, offset=offset)]
    return PaperListResponse(papers=papers, total=repository.get_count())


# Old arXiv IDs contain a slash (cs/0112017), hence the path converter. This route must stay above get_paper.
@router.get("/{arxiv_id:path}/summary", response_model=PaperSummaryResponse)
async def summarize_paper(arxiv_id: str, session: SessionDep, ollama: OllamaDep, settings: SettingsDep) -> PaperSummaryResponse:
    """Summarize a paper with the local LLM."""
    paper = _get_paper(session, arxiv_id)
    text = (paper.raw_text or "")[:MAX_TEXT_CHARS]
    prompt = SUMMARY_PROMPT.format(title=paper.title, abstract=paper.abstract, text=text or "(not available)")

    try:
        llm = ollama.get_langchain_model(model=settings.ollama_model)
        summary = await llm.with_structured_output(PaperSummary).ainvoke(prompt)
    except Exception as e:
        logger.error(f"Summarizing {paper.arxiv_id} failed: {e}")
        raise HTTPException(status_code=502, detail="The language model could not summarize this paper")
    if summary is None:
        raise HTTPException(status_code=502, detail="The language model could not summarize this paper")

    return PaperSummaryResponse(arxiv_id=paper.arxiv_id, title=paper.title, summary=summary, full_text_used=bool(text))


@router.get("/{arxiv_id:path}", response_model=PaperItem)
def get_paper(arxiv_id: str, session: SessionDep) -> PaperItem:
    """Get one paper. The version suffix is optional."""
    return PaperItem.model_validate(_get_paper(session, arxiv_id))
