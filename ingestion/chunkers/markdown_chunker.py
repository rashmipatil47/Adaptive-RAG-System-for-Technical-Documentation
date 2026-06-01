"""
ingestion/chunkers/markdown_chunker.py — Header-aware markdown splitting.

Uses LangChain's MarkdownHeaderTextSplitter to split at section boundaries,
then applies a secondary character splitter for sections that are still too long.
"""

import structlog
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = structlog.get_logger(__name__)

_HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

_MAX_SECTION_SIZE = 1000
_SECTION_OVERLAP = 50


class MarkdownChunker:
    """
    Splits markdown documents at header boundaries (H1, H2, H3).

    Each chunk represents one logical section of the document.
    Sections that exceed _MAX_SECTION_SIZE are further split with
    RecursiveCharacterTextSplitter while preserving the header metadata.

    Metadata added per chunk:
      - h1, h2, h3: header hierarchy leading to this chunk
    """

    def __init__(
        self,
        max_section_size: int = _MAX_SECTION_SIZE,
        section_overlap: int = _SECTION_OVERLAP,
    ):
        """
        Args:
            max_section_size: Max characters before a section is sub-split.
            section_overlap: Character overlap for sub-split chunks.
        """
        self.max_section_size = max_section_size
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=_HEADERS_TO_SPLIT_ON,
            strip_headers=False,  # Keep header text in chunk content
        )
        self._char_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_section_size,
            chunk_overlap=section_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        """
        Split markdown documents by header hierarchy.

        Args:
            documents: Input markdown documents.

        Returns:
            List of chunked Document objects with header metadata.
        """
        all_chunks: list[Document] = []

        for doc in documents:
            try:
                # Primary split: by headers
                header_chunks = self._header_splitter.split_text(doc.page_content)

                for hchunk in header_chunks:
                    # Merge original document metadata with header metadata
                    merged_metadata = {**doc.metadata, **hchunk.metadata}
                    hchunk.metadata = merged_metadata

                    # Secondary split if section is too long
                    if len(hchunk.page_content) > self.max_section_size:
                        sub_chunks = self._char_splitter.split_documents([hchunk])
                        # Propagate header metadata to each sub-chunk
                        for sub in sub_chunks:
                            sub.metadata.update(merged_metadata)
                        all_chunks.extend(sub_chunks)
                    else:
                        all_chunks.append(hchunk)

            except Exception as e:
                logger.error(
                    "markdown_chunk_error",
                    source=doc.metadata.get("source", ""),
                    error=str(e),
                )
                all_chunks.append(doc)

        return all_chunks
