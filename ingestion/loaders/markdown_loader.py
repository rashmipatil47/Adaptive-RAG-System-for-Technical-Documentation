"""
ingestion/loaders/markdown_loader.py — Markdown file loader.

Parses markdown files preserving header structure as metadata,
extracts front-matter if present, and returns Documents split by
top-level section for better chunking granularity.
"""

import hashlib
import re
from pathlib import Path
from typing import Optional

import structlog
from langchain_core.documents import Document

logger = structlog.get_logger(__name__)

# Regex to detect YAML front-matter block (--- ... ---)
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Regex to match any ATX-style header: # Header, ## Header, etc.
HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


class MarkdownLoader:
    """
    Loads a Markdown file and returns Documents split by top-level sections.

    If the file has no headers, returns a single Document for the whole file.

    Each Document metadata includes:
      - source: file path or URL
      - doc_type: 'markdown'
      - section_title: the header text for this chunk (empty for intro content)
      - header_level: 1-6 (the # depth)
      - content_hash: MD5 of the section content
      - front_matter: dict of parsed YAML front-matter (if present)
    """

    def __init__(self, split_by_headers: bool = True, min_section_length: int = 100):
        """
        Args:
            split_by_headers: If True, split the document by H1/H2 sections.
                              If False, return the whole file as one Document.
            min_section_length: Sections shorter than this (chars) are merged
                                with the next section rather than returned alone.
        """
        self.split_by_headers = split_by_headers
        self.min_section_length = min_section_length

    def load(
        self, file_path: str | Path, source_url: Optional[str] = None
    ) -> list[Document]:
        """
        Load a Markdown file and return a list of Documents.

        Args:
            file_path: Path to the .md file.
            source_url: Optional URL to use as the source metadata value.

        Returns:
            List of Document objects (one per section if split_by_headers=True).

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found: {path}")

        source = source_url or str(path)
        content = path.read_text(encoding="utf-8", errors="replace")

        # Parse and strip front-matter
        front_matter, content = self._parse_frontmatter(content)

        logger.info("markdown_loading", path=str(path), source=source)

        if not self.split_by_headers:
            return [self._make_document(content, source, "", 0, front_matter)]

        sections = self._split_by_headers(content)
        documents: list[Document] = []

        for section_title, header_level, section_text in sections:
            if len(section_text.strip()) < self.min_section_length:
                # Short section — append to previous document's content if exists
                if documents:
                    documents[-1].page_content += f"\n\n{section_text}"
                continue

            doc = self._make_document(
                section_text, source, section_title, header_level, front_matter
            )
            documents.append(doc)

        # If no sections passed the length filter, return the whole content
        if not documents:
            documents = [self._make_document(content, source, "", 0, front_matter)]

        logger.info(
            "markdown_loaded", path=str(path), sections=len(documents)
        )
        return documents

    async def aload(
        self, file_path: str | Path, source_url: Optional[str] = None
    ) -> list[Document]:
        """
        Async wrapper — runs load() in a thread executor.

        Args:
            file_path: Path to the .md file.
            source_url: Optional override for source metadata.

        Returns:
            List of Document objects.
        """
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.load, file_path, source_url)

    # ---------------------------------------------------------------------- #
    # Private helpers
    # ---------------------------------------------------------------------- #

    def _parse_frontmatter(self, content: str) -> tuple[dict, str]:
        """
        Strip YAML front-matter from the top of a markdown file.

        Args:
            content: Raw file content.

        Returns:
            Tuple of (front_matter_dict, content_without_frontmatter).
        """
        match = FRONTMATTER_RE.match(content)
        if not match:
            return {}, content

        try:
            import yaml
            front_matter = yaml.safe_load(match.group(1)) or {}
        except Exception:
            front_matter = {}

        return front_matter, content[match.end():]

    def _split_by_headers(
        self, content: str
    ) -> list[tuple[str, int, str]]:
        """
        Split markdown content at H1 and H2 boundaries.

        Returns a list of (section_title, header_level, section_text) tuples.
        The first element covers any content before the first header.

        Args:
            content: Markdown text (front-matter already stripped).

        Returns:
            List of (title, level, text) tuples.
        """
        sections: list[tuple[str, int, str]] = []
        last_end = 0
        last_title = ""
        last_level = 0

        for match in HEADER_RE.finditer(content):
            level = len(match.group(1))
            if level > 2:
                # Only split on H1 and H2 to keep sections substantial
                continue

            section_text = content[last_end:match.start()].strip()
            if section_text or last_title:
                sections.append((last_title, last_level, section_text))

            last_title = match.group(2).strip()
            last_level = level
            last_end = match.end() + 1  # +1 to skip the newline after the header

        # Final section
        remaining = content[last_end:].strip()
        if remaining or last_title:
            sections.append((last_title, last_level, remaining))

        return sections

    def _make_document(
        self,
        text: str,
        source: str,
        section_title: str,
        header_level: int,
        front_matter: dict,
    ) -> Document:
        """
        Build a Document from section text and metadata.

        Args:
            text: Section content.
            source: Source file path or URL.
            section_title: The header text for this section.
            header_level: Header depth (1-6, 0 = pre-header content).
            front_matter: Parsed YAML front-matter dict.

        Returns:
            Document object.
        """
        # Prepend title back into content for context
        if section_title:
            full_text = f"# {section_title}\n\n{text}"
        else:
            full_text = text

        content_hash = hashlib.md5(full_text.encode()).hexdigest()

        return Document(
            page_content=full_text,
            metadata={
                "source": source,
                "section_title": section_title,
                "header_level": header_level,
                "doc_type": "markdown",
                "content_hash": content_hash,
                **{f"fm_{k}": v for k, v in front_matter.items()},
            },
        )
