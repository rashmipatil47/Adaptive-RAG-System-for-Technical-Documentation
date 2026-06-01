"""
ingestion/loaders/github_loader.py — GitHub repository loader using GitPython.

Clones (or pulls) a repo into a temp directory, walks the file tree,
and returns one Document per supported text file.

Supported file types: .py, .js, .ts, .java, .go, .rs, .md, .rst, .txt,
                      .yaml, .yml, .json, .toml, .cfg, .ini
"""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Optional

import structlog
from git import Repo, GitCommandError
from langchain_core.documents import Document

logger = structlog.get_logger(__name__)

# File extensions to ingest; everything else is skipped
SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".c", ".cpp", ".h", ".cs", ".rb", ".php", ".swift", ".kt",
    ".md", ".rst", ".txt", ".yaml", ".yml", ".json", ".toml",
    ".cfg", ".ini", ".env.example",
}

# Skip directories that are almost never useful
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".next", ".nuxt", "target", "vendor",
}

MAX_FILE_SIZE_BYTES = 500_000  # 500 KB — skip very large files


class GitHubLoader:
    """
    Clones a GitHub repo and returns one Document per supported file.

    Metadata per Document:
      - source: original repo URL + file path
      - repo_url: repository URL
      - file_path: relative path within the repo
      - file_extension: e.g. '.py'
      - doc_type: 'github'
      - content_hash: MD5 of file content
    """

    def __init__(self, clone_depth: int = 1):
        """
        Args:
            clone_depth: Git clone depth. 1 = shallow clone (faster, no history).
        """
        self.clone_depth = clone_depth

    async def aload(self, repo_url: str) -> list[Document]:
        """
        Async entry point — runs the sync clone+walk in a thread executor.

        Args:
            repo_url: GitHub repository URL (https or ssh).

        Returns:
            List of Document objects.
        """
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.load, repo_url)

    def load(self, repo_url: str) -> list[Document]:
        """
        Clone the repository and return documents for all supported files.

        Args:
            repo_url: GitHub repository URL.

        Returns:
            List of Document objects.

        Raises:
            GitCommandError: If the clone fails (e.g. private repo, bad URL).
        """
        documents: list[Document] = []

        with tempfile.TemporaryDirectory(prefix="rag_github_") as tmpdir:
            logger.info("github_cloning", repo_url=repo_url, tmpdir=tmpdir)

            try:
                repo = Repo.clone_from(
                    repo_url,
                    tmpdir,
                    depth=self.clone_depth,
                    multi_options=["--single-branch"],
                )
            except GitCommandError as e:
                logger.error("github_clone_failed", repo_url=repo_url, error=str(e))
                raise

            repo_root = Path(tmpdir)
            files_processed = 0
            files_skipped = 0

            for file_path in self._walk_repo(repo_root):
                doc = self._load_file(file_path, repo_root, repo_url)
                if doc is not None:
                    documents.append(doc)
                    files_processed += 1
                else:
                    files_skipped += 1

        logger.info(
            "github_loaded",
            repo_url=repo_url,
            files_processed=files_processed,
            files_skipped=files_skipped,
            documents=len(documents),
        )
        return documents

    def _walk_repo(self, repo_root: Path):
        """
        Walk the repository tree, skipping noise directories.

        Args:
            repo_root: Root path of the cloned repository.

        Yields:
            Path objects for each candidate file.
        """
        for root, dirs, files in os.walk(repo_root):
            # Prune skip directories in-place (modifies dirs to skip recursion)
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

            for filename in files:
                file_path = Path(root) / filename
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    yield file_path

    def _load_file(
        self,
        file_path: Path,
        repo_root: Path,
        repo_url: str,
    ) -> Optional[Document]:
        """
        Read a single file and return a Document.

        Args:
            file_path: Absolute path to the file.
            repo_root: Repository root (for computing relative path).
            repo_url: Original GitHub URL (for metadata).

        Returns:
            Document or None if the file should be skipped.
        """
        # Skip files that are too large
        try:
            size = file_path.stat().st_size
        except OSError:
            return None

        if size > MAX_FILE_SIZE_BYTES:
            logger.debug("github_file_too_large", path=str(file_path), size=size)
            return None

        # Read content
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.debug("github_file_read_error", path=str(file_path), error=str(e))
            return None

        if not content.strip():
            return None

        relative_path = str(file_path.relative_to(repo_root))
        content_hash = hashlib.md5(content.encode()).hexdigest()

        # Build a stable source identifier: repo_url + relative path
        source = f"{repo_url.rstrip('/')}/blob/main/{relative_path}"

        return Document(
            page_content=content,
            metadata={
                "source": source,
                "repo_url": repo_url,
                "file_path": relative_path,
                "file_extension": file_path.suffix.lower(),
                "file_size_bytes": size,
                "doc_type": "github",
                "content_hash": content_hash,
            },
        )
