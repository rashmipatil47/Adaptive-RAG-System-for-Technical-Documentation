"""
ingestion/chunkers/code_chunker.py — Function and class-aware code splitting.

Uses LangChain's language-specific text splitters to keep functions
and class definitions intact as single chunks wherever possible.
"""

import structlog
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)

logger = structlog.get_logger(__name__)

# Map file extensions to LangChain Language enum
EXTENSION_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.JS,      # TypeScript uses same splitter as JS
    ".tsx": Language.JS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".rb": Language.RUBY,
    ".cpp": Language.CPP,
    ".c": Language.C,
    ".cs": Language.CSHARP,
    ".swift": Language.SWIFT,
    ".kt": Language.KOTLIN,
}

_DEFAULT_CHUNK_SIZE = 1000
_DEFAULT_CHUNK_OVERLAP = 100


class CodeChunker:
    """
    Splits code documents using language-aware separators.

    Keeps class and function definitions together where possible by using
    LangChain's RecursiveCharacterTextSplitter with language-specific
    separator sets (e.g. splits Python at 'class ', 'def ', then newlines).

    Falls back to generic RecursiveCharacterTextSplitter for unsupported
    languages or non-code files.
    """

    def __init__(
        self,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
    ):
        """
        Args:
            chunk_size: Target character count per chunk.
            chunk_overlap: Characters of overlap between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Cache splitters per language to avoid recreating them per document
        self._splitter_cache: dict[str, RecursiveCharacterTextSplitter] = {}
        self._fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        """
        Split code documents using language-aware separators.

        Args:
            documents: Input documents with 'file_extension' in metadata.

        Returns:
            List of chunked Document objects.
        """
        chunks: list[Document] = []

        for doc in documents:
            file_ext = doc.metadata.get("file_extension", "").lower()
            splitter = self._get_splitter(file_ext)

            try:
                doc_chunks = splitter.split_documents([doc])
                chunks.extend(doc_chunks)
            except Exception as e:
                logger.error(
                    "code_chunk_error",
                    source=doc.metadata.get("source", ""),
                    extension=file_ext,
                    error=str(e),
                )
                chunks.append(doc)

        return chunks

    def _get_splitter(
        self, file_extension: str
    ) -> RecursiveCharacterTextSplitter:
        """
        Return a cached language-aware splitter for the given file extension.

        Args:
            file_extension: File extension including the dot, e.g. '.py'.

        Returns:
            RecursiveCharacterTextSplitter configured for the language.
        """
        if file_extension in self._splitter_cache:
            return self._splitter_cache[file_extension]

        language = EXTENSION_TO_LANGUAGE.get(file_extension)
        if language is None:
            return self._fallback_splitter

        try:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=language,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            self._splitter_cache[file_extension] = splitter
            return splitter
        except Exception as e:
            logger.warning(
                "code_splitter_creation_failed",
                language=str(language),
                error=str(e),
            )
            return self._fallback_splitter
