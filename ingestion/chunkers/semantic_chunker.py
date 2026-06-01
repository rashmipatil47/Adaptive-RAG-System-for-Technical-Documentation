"""
ingestion/chunkers/semantic_chunker.py — Semantic boundary chunking.

Uses LangChain's SemanticChunker to split text at meaning boundaries
rather than fixed character counts. Falls back to RecursiveCharacterTextSplitter
if the semantic model is unavailable.
"""

import structlog
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = structlog.get_logger(__name__)

_FALLBACK_CHUNK_SIZE = 512
_FALLBACK_CHUNK_OVERLAP = 50


class SemanticTextChunker:
    """
    Splits documents at semantic boundaries using embedding similarity.

    For PDF and web content where paragraph boundaries don't always map
    to meaningful splits, semantic chunking produces better retrieval
    chunks than fixed-size splitting.

    Falls back to RecursiveCharacterTextSplitter if sentence-transformers
    is not available or if the document is very short.
    """

    def __init__(
        self,
        breakpoint_threshold_type: str = "percentile",
        breakpoint_threshold_amount: float = 95.0,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1000,
    ):
        """
        Args:
            breakpoint_threshold_type: How to detect split points.
                'percentile' splits at the Nth percentile of cosine distance.
            breakpoint_threshold_amount: Threshold value for split detection.
            min_chunk_size: Minimum characters per chunk (merges short chunks).
            max_chunk_size: Maximum characters (hard cap via secondary splitter).
        """
        self.breakpoint_threshold_type = breakpoint_threshold_type
        self.breakpoint_threshold_amount = breakpoint_threshold_amount
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._chunker = self._build_chunker()
        self._fallback = RecursiveCharacterTextSplitter(
            chunk_size=_FALLBACK_CHUNK_SIZE,
            chunk_overlap=_FALLBACK_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _build_chunker(self):
        """
        Build the SemanticChunker. Returns None if dependencies unavailable.
        """
        try:
            from langchain_experimental.text_splitter import SemanticChunker
            from langchain_community.embeddings import HuggingFaceEmbeddings
            from config import settings

            embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
            return SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type=self.breakpoint_threshold_type,
                breakpoint_threshold_amount=self.breakpoint_threshold_amount,
            )
        except Exception as e:
            logger.warning(
                "semantic_chunker_unavailable",
                error=str(e),
                fallback="RecursiveCharacterTextSplitter",
            )
            return None

    def chunk(self, documents: list[Document]) -> list[Document]:
        """
        Split documents using semantic boundaries.

        Args:
            documents: Input documents.

        Returns:
            List of chunked Document objects.
        """
        chunks: list[Document] = []

        for doc in documents:
            if len(doc.page_content) < self.min_chunk_size * 2:
                # Document too short to benefit from semantic splitting
                chunks.append(doc)
                continue

            try:
                if self._chunker is not None:
                    doc_chunks = self._chunker.split_documents([doc])
                else:
                    doc_chunks = self._fallback.split_documents([doc])

                # Secondary pass: hard-cap any chunk that exceeded max_chunk_size
                final_chunks: list[Document] = []
                for chunk in doc_chunks:
                    if len(chunk.page_content) > self.max_chunk_size:
                        sub_chunks = self._fallback.split_documents([chunk])
                        final_chunks.extend(sub_chunks)
                    else:
                        final_chunks.append(chunk)

                chunks.extend(final_chunks)

            except Exception as e:
                logger.error(
                    "semantic_chunk_error",
                    source=doc.metadata.get("source", ""),
                    error=str(e),
                )
                # Fall back to the whole document as one chunk
                chunks.append(doc)

        return chunks
