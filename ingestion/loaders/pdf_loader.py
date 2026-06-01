"""
ingestion/loaders/pdf_loader.py — PDF document loader using PyMuPDF.

Extracts text page-by-page, preserves page numbers in metadata,
and handles multi-column layouts by sorting text blocks by position.
"""

import hashlib
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import structlog
from langchain_core.documents import Document

logger = structlog.get_logger(__name__)


class PDFLoader:
    """
    Loads a PDF file and returns a list of LangChain Documents.

    Each Document represents one page and includes metadata:
      - source: file path
      - page: page number (1-indexed)
      - total_pages: total page count
      - doc_type: 'pdf'
      - content_hash: MD5 of page text (for deduplication)
    """

    def __init__(self, extract_images: bool = False):
        """
        Args:
            extract_images: If True, also extract image descriptions (not implemented
                            in this version — placeholder for future OCR integration).
        """
        self.extract_images = extract_images

    def load(self, file_path: str | Path, source_url: Optional[str] = None) -> list[Document]:
        """
        Load a PDF and return one Document per page.

        Args:
            file_path: Path to the PDF file on disk.
            source_url: Optional original URL if the PDF was downloaded.
                        Used as the source metadata value if provided.

        Returns:
            List of Document objects, one per page.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            fitz.FileDataError: If the file is not a valid PDF.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        documents: list[Document] = []
        source = source_url or str(path)

        try:
            pdf = fitz.open(str(path))
            total_pages = pdf.page_count

            logger.info("pdf_loading", path=str(path), total_pages=total_pages)

            for page_num in range(total_pages):
                page = pdf.load_page(page_num)
                text = self._extract_page_text(page)

                if not text.strip():
                    # Skip blank pages
                    continue

                content_hash = hashlib.md5(text.encode()).hexdigest()

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": source,
                        "page": page_num + 1,
                        "total_pages": total_pages,
                        "doc_type": "pdf",
                        "content_hash": content_hash,
                        "file_name": path.name,
                    },
                )
                documents.append(doc)

            pdf.close()

        except Exception as e:
            logger.error("pdf_load_error", path=str(path), error=str(e))
            raise

        logger.info(
            "pdf_loaded", path=str(path), pages_extracted=len(documents)
        )
        return documents

    def _extract_page_text(self, page: fitz.Page) -> str:
        """
        Extract text from a single PDF page, preserving reading order.

        Uses PyMuPDF's text block extraction sorted by vertical then horizontal
        position, which handles most single- and multi-column layouts.

        Args:
            page: PyMuPDF Page object.

        Returns:
            Plain text string for the page.
        """
        # Get text blocks with position info: (x0, y0, x1, y1, text, block_no, block_type)
        blocks = page.get_text("blocks")

        # Filter to text blocks only (block_type == 0), sort top-to-bottom, left-to-right
        text_blocks = [b for b in blocks if b[6] == 0]
        text_blocks.sort(key=lambda b: (round(b[1] / 10), b[0]))  # group by ~10px rows

        text = "\n".join(b[4].strip() for b in text_blocks if b[4].strip())
        return text

    async def aload(
        self, file_path: str | Path, source_url: Optional[str] = None
    ) -> list[Document]:
        """
        Async wrapper around load() — runs in a thread pool to avoid blocking.

        Args:
            file_path: Path to the PDF file.
            source_url: Optional original URL.

        Returns:
            List of Document objects.
        """
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.load, file_path, source_url)
