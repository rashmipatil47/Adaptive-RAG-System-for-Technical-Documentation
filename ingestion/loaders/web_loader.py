"""
ingestion/loaders/web_loader.py — Web page loader using httpx + BeautifulSoup4.

Fetches a URL, strips boilerplate (nav, footer, scripts), and returns
the main content as a LangChain Document with full metadata.
"""

import hashlib
from typing import Optional
from urllib.parse import urlparse

import httpx
import structlog
from bs4 import BeautifulSoup
from langchain_core.documents import Document

logger = structlog.get_logger(__name__)

# HTML tags whose content is almost always boilerplate
_NOISE_TAGS = [
    "script", "style", "nav", "footer", "header",
    "aside", "advertisement", "noscript", "iframe",
]

# Meta tags that contain useful page description
_META_DESCRIPTION_NAMES = ["description", "og:description", "twitter:description"]


class WebLoader:
    """
    Loads a web page and returns a single LangChain Document containing
    the cleaned main-body text.

    Metadata includes:
      - source: the URL
      - title: page <title>
      - description: meta description if available
      - doc_type: 'web'
      - content_hash: MD5 of extracted text
    """

    def __init__(
        self,
        timeout: float = 30.0,
        max_content_length: int = 5_000_000,  # 5 MB
        user_agent: str = "AdaptiveRAG/1.0 (document-indexer)",
    ):
        """
        Args:
            timeout: HTTP request timeout in seconds.
            max_content_length: Maximum response size to process (bytes).
            user_agent: User-Agent header sent with requests.
        """
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.headers = {"User-Agent": user_agent}

    async def aload(self, url: str) -> list[Document]:
        """
        Async fetch and parse a web page.

        Args:
            url: The URL to load.

        Returns:
            List with a single Document (or empty list if fetch fails).
        """
        logger.info("web_loading", url=url)

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                headers=self.headers,
                follow_redirects=True,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()

                content_type = response.headers.get("content-type", "")
                if "text/html" not in content_type and "text/plain" not in content_type:
                    logger.warning(
                        "web_loader_unsupported_content_type",
                        url=url,
                        content_type=content_type,
                    )
                    return []

                html = response.text

        except httpx.HTTPStatusError as e:
            logger.error("web_loader_http_error", url=url, status=e.response.status_code)
            return []
        except httpx.RequestError as e:
            logger.error("web_loader_request_error", url=url, error=str(e))
            return []

        doc = self._parse_html(html, url)
        if doc is None:
            return []

        logger.info(
            "web_loaded",
            url=url,
            text_length=len(doc.page_content),
        )
        return [doc]

    def load(self, url: str) -> list[Document]:
        """
        Sync wrapper — runs the async loader in a new event loop.
        Use aload() when inside an async context.

        Args:
            url: The URL to load.

        Returns:
            List with a single Document.
        """
        import asyncio
        return asyncio.run(self.aload(url))

    def _parse_html(self, html: str, url: str) -> Optional[Document]:
        """
        Parse raw HTML into a cleaned Document.

        Strategy:
          1. Remove noise tags (script, nav, footer, etc.)
          2. Try to find <main>, <article>, or <div role="main"> as the content root.
          3. Fall back to <body> if no semantic content container found.
          4. Collapse whitespace.

        Args:
            html: Raw HTML string.
            url: Source URL for metadata.

        Returns:
            Document or None if no usable text extracted.
        """
        soup = BeautifulSoup(html, "html.parser")

        # Remove noise tags entirely
        for tag_name in _NOISE_TAGS:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        # Extract title
        title = ""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text(strip=True)

        # Extract meta description
        description = ""
        for meta in soup.find_all("meta"):
            name = meta.get("name", "") or meta.get("property", "")
            if name.lower() in _META_DESCRIPTION_NAMES:
                description = meta.get("content", "")
                break

        # Find content root: prefer semantic containers
        content_root = (
            soup.find("main")
            or soup.find("article")
            or soup.find(attrs={"role": "main"})
            or soup.find(id="content")
            or soup.find(id="main-content")
            or soup.find("body")
        )

        if not content_root:
            return None

        # Extract text with newline separators, collapse whitespace
        raw_text = content_root.get_text(separator="\n")
        lines = [line.strip() for line in raw_text.splitlines()]
        text = "\n".join(line for line in lines if line)

        if not text:
            return None

        content_hash = hashlib.md5(text.encode()).hexdigest()
        domain = urlparse(url).netloc

        return Document(
            page_content=text,
            metadata={
                "source": url,
                "title": title,
                "description": description,
                "domain": domain,
                "doc_type": "web",
                "content_hash": content_hash,
            },
        )
