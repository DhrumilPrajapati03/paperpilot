import logging
from typing import Optional

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient
from src.services.reranker.client import Reranker

logger = logging.getLogger(__name__)


def create_retriever_tool(
    opensearch_client: OpenSearchClient,
    embeddings_client: JinaEmbeddingsClient,
    top_k: int = 3,
    use_hybrid: bool = True,
    reranker: Optional[Reranker] = None,
):
    """Create a retriever tool that wraps OpenSearch service.

    top_k and use_hybrid are defaults: a single run can override them, and filter
    by arXiv categories, through the "configurable" section of its RunnableConfig.

    :param opensearch_client: Existing OpenSearch service
    :param embeddings_client: Existing Jina embeddings service
    :param top_k: Number of chunks to retrieve
    :param use_hybrid: Use hybrid search (BM25 + vector)
    :param reranker: Optional reranker applied to the search results
    :returns: LangChain tool for retrieving papers
    """

    # The artifact keeps the Documents on the ToolMessage, whose content is flattened to text
    @tool(response_format="content_and_artifact")
    async def retrieve_papers(query: str, config: RunnableConfig) -> tuple[list[Document], list[Document]]:
        """Search and return relevant arXiv research papers.

        Use this tool when the user asks about:
        - Machine learning concepts or techniques
        - Deep learning architectures
        - Natural language processing
        - Computer vision methods
        - AI research topics
        - Specific algorithms or models

        :param query: The search query describing what papers to find
        :returns: Relevant paper excerpts with metadata, as both content and artifact
        """
        overrides = config.get("configurable", {})
        run_top_k = overrides.get("top_k", top_k)
        run_use_hybrid = overrides.get("use_hybrid", use_hybrid)

        logger.info(f"Retrieving papers for query: {query[:100]}...")

        # BM25 search doesn't need an embedding
        query_embedding = None
        if run_use_hybrid:
            logger.debug("Generating query embedding")
            try:
                query_embedding = await embeddings_client.embed_query(query)
            except Exception as e:
                logger.warning(f"Failed to generate embeddings, falling back to BM25: {e}")
        search_mode = "hybrid" if query_embedding else "bm25"
        logger.debug(f"Search mode: {search_mode}, top_k: {run_top_k}")

        # Search using OpenSearch
        logger.debug("Searching OpenSearch")
        search_results = opensearch_client.search_unified(
            query=query,
            query_embedding=query_embedding,
            size=reranker.candidate_count(run_top_k) if reranker else run_top_k,
            use_hybrid=run_use_hybrid,
            categories=overrides.get("categories"),
        )

        # Convert SearchHit to LangChain Document
        documents = []
        hits = search_results.get("hits", [])
        if reranker:
            hits = await reranker.rerank_or_keep(query, hits, run_top_k)
        logger.info(f"Found {len(hits)} documents from OpenSearch")

        for hit in hits:
            doc = Document(
                page_content=hit["chunk_text"],
                metadata={
                    "arxiv_id": hit["arxiv_id"],
                    "title": hit.get("title", ""),
                    "authors": hit.get("authors", ""),
                    "score": hit.get("score", 0.0),
                    "source": f"https://arxiv.org/pdf/{hit['arxiv_id']}.pdf",
                    "section": hit.get("section_name", ""),
                    "search_mode": search_mode,
                    "top_k": run_top_k,
                },
            )
            documents.append(doc)

        logger.debug(f"Converted {len(documents)} hits to LangChain Documents")
        logger.info(f"✓ Retrieved {len(documents)} papers successfully")

        return documents, documents

    return retrieve_papers
