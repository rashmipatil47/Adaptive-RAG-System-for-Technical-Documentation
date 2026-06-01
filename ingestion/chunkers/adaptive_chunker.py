"""
ingestion/chunkers/adaptive_chunker.py — Routes documents to the correct chunker.

Detects document type from metadata and applies the most appropriate
chunking strategy. Enriches every chunk with standardised metadata.
"""

from datetime import datetime, timezone
from typing import Optional

import structlog
from langchain_core.documents import Document

from ingestion.chunkers.code_chunker import CodeChunker
from ingestion.chunkers.markdown_chunker import MarkdownChunker
from ingestion.chunkers.semantic_chunker import SemanticTextChunker

logger = structlog.get_logger(__name__)

# File extensions that should use the code-aware chunker
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".cs", ".rb", ".php", ".swift", ".kt",
}


class AdaptiveChunker:
    """
    Routes each Document to the appropriate chunker based on doc_type / extension.

    Routing logic:
      - doc_type == 'github' AND file_extension in CODE_EXTENSIONS → CodeChunker
      - doc_type == 'markdown'                                      → MarkdownChunker
      - doc_type == 'pdf'                                           → SemanticTextChunker
      - doc_type == 'web'                                           → SemanticTextChunker
      - fallback                                                    → SemanticTextChunker

    After chunking, every chunk receives enriched metadata:
      source_url, doc_type, chunk_index, total_chunks,
      char_count, ingested_at, collection_name
    """

    def __init__(self, collection_name: str = "rag_documents"):
        """
        Args:
            collection_name: Qdrant collection name — stored in chunk metadata.
        """
        self.collection_name = collection_name
        self._code_chunker = CodeChunker()
        self._markdown_chunker = MarkdownChunker()
        self._semantic_chunker = SemanticTextChunker()

    def chunk(
        self, documents: list[Document], source_url: Optional[str] = None
    ) -> list[Document]:
        """
        Chunk a list of documents, routing each to the correct chunker.

        Args:
            documents: Input documents from any loader.
            source_url: Override source URL for metadata (if not in doc.metadata).

        Returns:
            List of chunked Document objects with enriched metadata.
        """
        all_chunks: list[Document] = []

        for doc in documents:
            chunks = self._chunk_single(doc)
            enriched = self._enrich_metadata(chunks, doc, source_url)
            all_chunks.extend(enriched)

        logger.info(
            "adaptive_chunking_complete",
            input_docs=len(documents),
            output_chunks=len(all_chunks),
        )
        return all_chunks

    def _chunk_single(self, doc: Document) -> list[Document]:
        """
        Apply the appropriate chunker to a single document.

        Args:
            doc: Input document.

        Returns:
            List of chunk Documents.
        """
        doc_type = doc.metadata.get("doc_type", "")
        file_ext = doc.metadata.get("file_extension", "").lower()

        if doc_type == "github" and file_ext in CODE_EXTENSIONS:
            logger.debug("chunking_as_code", source=doc.metadata.get("source", ""))
            return self._code_chunker.chunk([doc])

        if doc_type == "markdown":
            logger.debug("chunking_as_markdown", source=doc.metadata.get("source", ""))
            return self._markdown_chunker.chunk([doc])

        # PDF and web → semantic chunker
        logger.debug("chunking_as_semantic", source=doc.metadata.get("source", ""))
        return self._semantic_chunker.chunk([doc])

    def _enrich_metadata(
        self,
        chunks: list[Document],
        original_doc: Document,
        source_url_override: Optional[str],
    ) -> list[Document]:
        """
        Inject standardised metadata fields into every chunk.

        Fields added:
          - source_url: canonical URL for this document
          - doc_type: preserved from original
          - chunk_index: 0-based position within this document's chunks
          - total_chunks: total chunks from this document
          - char_count: character count of this chunk
          - ingested_at: ISO-8601 timestamp
          - collection_name: target Qdrant collection

        Args:
            chunks: Chunked documents.
            original_doc: The source document before chunking.
            source_url_override: Optional URL to use instead of metadata['source'].

        Returns:
            Chunks with enriched metadata.
        """
        source_url = (
            source_url_override
            or original_doc.metadata.get("source", "")
        )
        doc_type = original_doc.metadata.get("doc_type", "unknown")
        total_chunks = len(chunks)
        ingested_at = datetime.now(timezone.utc).isoformat()

        for idx, chunk in enumerate(chunks):
            # Preserve any metadata already on the chunk, then layer on standard fields
            chunk.metadata.update(
                {
                    "source_url": source_url,
                    "doc_type": doc_type,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "char_count": len(chunk.page_content),
                    "ingested_at": ingested_at,
                    "collection_name": self.collection_name,
                }
            )
            # Ensure 'source' is always set (LangChain convention)
            if "source" not in chunk.metadata:
                chunk.metadata["source"] = source_url

        return chunks
