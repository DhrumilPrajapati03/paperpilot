from datetime import datetime
from typing import List

from pydantic import BaseModel, ConfigDict, Field


class PaperItem(BaseModel):
    """A stored paper, without its full text."""

    model_config = ConfigDict(from_attributes=True)

    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    categories: List[str]
    published_date: datetime
    pdf_url: str
    pdf_processed: bool


class PaperListResponse(BaseModel):
    papers: List[PaperItem]
    total: int = Field(description="Number of stored papers, across all pages")


class PaperSummary(BaseModel):
    """Structured summary written by the LLM."""

    tldr: str = Field(description="The paper in one or two sentences")
    problem: str = Field(description="The problem the paper addresses")
    method: str = Field(description="How the authors approach it")
    results: str = Field(description="The main findings")
    limitations: str = Field(description="Limitations stated in the text, or 'Not stated'")


class PaperSummaryResponse(BaseModel):
    arxiv_id: str
    title: str
    summary: PaperSummary
    full_text_used: bool = Field(description="False when only the abstract was available")
