"""
analytics/snowflake_client.py — Snowflake analytics pipeline.

Logs queries, feedback, and eval runs to Snowflake for long-term analytics.
Only active when settings.snowflake_enabled = True.

Tables:
  RAG_QUERIES    — every query with latency, tokens, confidence
  RAG_FEEDBACK   — user ratings linked to queries
  RAG_EVAL_RUNS  — RAGAS evaluation results per strategy run

NOTE: Requires a Snowflake account. Set SNOWFLAKE_ENABLED=false to disable.
All methods are no-ops when disabled.
"""

import json
from datetime import datetime
from typing import Optional

import structlog

from config import settings

logger = structlog.get_logger(__name__)

# DDL to create tables if they don't exist
_CREATE_QUERIES_TABLE = """
CREATE TABLE IF NOT EXISTS RAG_QUERIES (
    QUERY_ID        VARCHAR(36)    PRIMARY KEY,
    QUESTION        TEXT           NOT NULL,
    RETRIEVED_SOURCES TEXT,
    RESPONSE_TOKENS INTEGER,
    LATENCY_MS      INTEGER,
    CONFIDENCE_SCORE FLOAT,
    FAITHFULNESS_SCORE FLOAT,
    RETRIEVAL_STRATEGY VARCHAR(50),
    HYDE_ENABLED    BOOLEAN,
    CREATED_AT      TIMESTAMP_NTZ  DEFAULT CURRENT_TIMESTAMP()
)
"""

_CREATE_FEEDBACK_TABLE = """
CREATE TABLE IF NOT EXISTS RAG_FEEDBACK (
    FEEDBACK_ID     VARCHAR(36)    PRIMARY KEY,
    QUERY_ID        VARCHAR(36)    NOT NULL,
    RATING          INTEGER,
    COMMENT         TEXT,
    CREATED_AT      TIMESTAMP_NTZ  DEFAULT CURRENT_TIMESTAMP()
)
"""

_CREATE_EVAL_RUNS_TABLE = """
CREATE TABLE IF NOT EXISTS RAG_EVAL_RUNS (
    RUN_ID          VARCHAR(36)    PRIMARY KEY,
    STRATEGY_NAME   VARCHAR(100),
    FAITHFULNESS    FLOAT,
    ANSWER_RELEVANCY FLOAT,
    CONTEXT_RECALL  FLOAT,
    CONTEXT_PRECISION FLOAT,
    LATENCY_AVG_MS  FLOAT,
    SAMPLE_COUNT    INTEGER,
    METRICS_JSON    TEXT,
    RUN_AT          TIMESTAMP_NTZ  DEFAULT CURRENT_TIMESTAMP()
)
"""


class SnowflakeClient:
    """
    Client for logging RAG system analytics to Snowflake.

    All methods are async-friendly wrappers around the synchronous
    snowflake-connector-python, running in a thread executor.
    """

    def __init__(self):
        self._conn = None
        self._enabled = settings.snowflake_enabled

        if self._enabled:
            self._connect()

    def _connect(self) -> None:
        """
        Establish connection to Snowflake and create tables if needed.
        Called once on instantiation when enabled.
        """
        try:
            import snowflake.connector

            self._conn = snowflake.connector.connect(
                account=settings.snowflake_account,
                user=settings.snowflake_user,
                password=settings.snowflake_password,
                database=settings.snowflake_database,
                schema=settings.snowflake_schema,
                warehouse=settings.snowflake_warehouse,
            )
            self._init_tables()
            logger.info("snowflake_connected")
        except Exception as e:
            logger.error("snowflake_connection_failed", error=str(e))
            self._conn = None
            self._enabled = False

    def _init_tables(self) -> None:
        """Create the analytics tables if they don't exist."""
        if not self._conn:
            return
        cursor = self._conn.cursor()
        for ddl in [_CREATE_QUERIES_TABLE, _CREATE_FEEDBACK_TABLE, _CREATE_EVAL_RUNS_TABLE]:
            try:
                cursor.execute(ddl)
            except Exception as e:
                logger.error("snowflake_ddl_error", error=str(e))
        cursor.close()

    def log_query(
        self,
        query_id: str,
        query_text: str,
        retrieved_sources: list[dict],
        response_tokens: int,
        latency_ms: int,
        confidence_score: float,
        faithfulness_score: Optional[float] = None,
        retrieval_strategy: str = "hybrid_hyde",
        hyde_enabled: bool = True,
    ) -> None:
        """
        Log a completed query to Snowflake RAG_QUERIES table.

        Args:
            query_id: UUID string of the query.
            query_text: The original question.
            retrieved_sources: List of source dicts used.
            response_tokens: Total tokens consumed.
            latency_ms: End-to-end latency in milliseconds.
            confidence_score: Model confidence (0-1).
            faithfulness_score: Self-evaluation faithfulness (0-1).
            retrieval_strategy: Strategy used.
            hyde_enabled: Whether HyDE was active.
        """
        if not self._enabled or not self._conn:
            return

        try:
            cursor = self._conn.cursor()
            cursor.execute(
                """
                INSERT INTO RAG_QUERIES
                    (QUERY_ID, QUESTION, RETRIEVED_SOURCES, RESPONSE_TOKENS,
                     LATENCY_MS, CONFIDENCE_SCORE, FAITHFULNESS_SCORE,
                     RETRIEVAL_STRATEGY, HYDE_ENABLED)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    query_id,
                    query_text,
                    json.dumps(retrieved_sources),
                    response_tokens,
                    latency_ms,
                    confidence_score,
                    faithfulness_score,
                    retrieval_strategy,
                    hyde_enabled,
                ),
            )
            cursor.close()
            logger.debug("snowflake_query_logged", query_id=query_id)
        except Exception as e:
            logger.error("snowflake_log_query_error", error=str(e))

    def log_feedback(
        self,
        feedback_id: str,
        query_id: str,
        rating: int,
        comment: Optional[str] = None,
    ) -> None:
        """
        Log user feedback to Snowflake RAG_FEEDBACK table.

        Args:
            feedback_id: UUID string of the feedback record.
            query_id: UUID string of the rated query.
            rating: Integer 1-5.
            comment: Optional user comment.
        """
        if not self._enabled or not self._conn:
            return

        try:
            cursor = self._conn.cursor()
            cursor.execute(
                """
                INSERT INTO RAG_FEEDBACK (FEEDBACK_ID, QUERY_ID, RATING, COMMENT)
                VALUES (%s, %s, %s, %s)
                """,
                (feedback_id, query_id, rating, comment),
            )
            cursor.close()
            logger.debug("snowflake_feedback_logged", query_id=query_id)
        except Exception as e:
            logger.error("snowflake_log_feedback_error", error=str(e))

    def log_eval_run(
        self,
        metrics_dict: dict,
        strategy_name: str,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Log a RAGAS evaluation run to Snowflake RAG_EVAL_RUNS table.

        Args:
            metrics_dict: Dict with faithfulness, answer_relevancy, etc.
            strategy_name: Strategy being evaluated (A, B, or C).
            timestamp: Run timestamp. Defaults to now.
        """
        if not self._enabled or not self._conn:
            return

        import uuid as _uuid

        run_id = str(_uuid.uuid4())

        try:
            cursor = self._conn.cursor()
            cursor.execute(
                """
                INSERT INTO RAG_EVAL_RUNS
                    (RUN_ID, STRATEGY_NAME, FAITHFULNESS, ANSWER_RELEVANCY,
                     CONTEXT_RECALL, CONTEXT_PRECISION, LATENCY_AVG_MS,
                     SAMPLE_COUNT, METRICS_JSON)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    run_id,
                    strategy_name,
                    metrics_dict.get("faithfulness"),
                    metrics_dict.get("answer_relevancy"),
                    metrics_dict.get("context_recall"),
                    metrics_dict.get("context_precision"),
                    metrics_dict.get("latency_avg_ms"),
                    metrics_dict.get("sample_count", 0),
                    json.dumps(metrics_dict),
                ),
            )
            cursor.close()
            logger.info(
                "snowflake_eval_run_logged",
                run_id=run_id,
                strategy=strategy_name,
            )
        except Exception as e:
            logger.error("snowflake_log_eval_run_error", error=str(e))

    def get_query_analytics(self, days: int = 30):
        """
        Fetch query analytics from Snowflake for the last N days.

        Args:
            days: Number of days to look back.

        Returns:
            pandas DataFrame with query metrics, or empty DataFrame if disabled.
        """
        if not self._enabled or not self._conn:
            logger.warning("snowflake_disabled_returning_empty_df")
            try:
                import pandas as pd
                return pd.DataFrame()
            except ImportError:
                return []

        try:
            import pandas as pd

            cursor = self._conn.cursor()
            cursor.execute(
                """
                SELECT
                    QUERY_ID, QUESTION, RESPONSE_TOKENS, LATENCY_MS,
                    CONFIDENCE_SCORE, FAITHFULNESS_SCORE,
                    RETRIEVAL_STRATEGY, HYDE_ENABLED, CREATED_AT
                FROM RAG_QUERIES
                WHERE CREATED_AT >= DATEADD(day, -%s, CURRENT_TIMESTAMP())
                ORDER BY CREATED_AT DESC
                """,
                (days,),
            )
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            cursor.close()
            return pd.DataFrame(rows, columns=columns)
        except Exception as e:
            logger.error("snowflake_get_analytics_error", error=str(e))
            try:
                import pandas as pd
                return pd.DataFrame()
            except ImportError:
                return []

    def close(self) -> None:
        """Close the Snowflake connection."""
        if self._conn:
            try:
                self._conn.close()
                logger.info("snowflake_disconnected")
            except Exception:
                pass
            self._conn = None
