"""
analytics_service.py
--------------------
Orchestrates the full analytics pipeline:
    query → plan → SQL → execute → insights

This module is the single entry point for all analytics requests.
It coordinates the other modules but contains no LLM calls,
no SQL logic, and no business logic of its own.
"""

import logging
from typing import Any

from app.analytics.executor import execute
from app.analytics.insight_generator import generate as generate_insights
from app.analytics.planner import plan
from app.analytics.sql_generator import generate

logger = logging.getLogger(__name__)


# ── Exceptions ────────────────────────────────────────────────────────────────

class AnalyticsPipelineError(Exception):
    """
    Raised when any stage of the analytics pipeline fails.
    Wraps the underlying exception with context about which
    stage failed so the caller can handle or log it clearly.
    """
    def __init__(self, stage: str, reason: str, original: Exception):
        self.stage    = stage
        self.reason   = reason
        self.original = original
        super().__init__(f"[{stage}] {reason}: {original}")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_analytics(query: str) -> dict[str, Any]:
    """
    Run a natural-language analytics query through the full pipeline.

    Pipeline stages:
        1. planner        — decides how many SQL queries are needed and what they should cover
        2. sql_generator  — converts the plan into one or more SQLite queries
        3. executor       — runs the queries against the database
        4. insight_generator — converts raw results into natural-language insights

    Args:
        query: A natural-language analytics question, e.g.
               "Which product category had the highest revenue last month?"

    Returns:
        A dict with the following keys:
            query    (str)       — the original question
            plan     (Any)       — the execution plan from the planner
            sql      (Any)       — the generated SQL query/queries
            results  (Any)       — raw results returned by the executor
            insights (str)       — natural-language business insight
            success  (bool)      — True if the pipeline completed without error

    Raises:
        AnalyticsPipelineError: if any stage fails, with the stage name and reason.
    """
    logger.info("Analytics query received: %s", query)

    # ── Stage 1: Plan ─────────────────────────────────────────────────────────
    try:
        execution_plan = plan(query)
        logger.debug("Plan produced: %s", execution_plan)
    except Exception as e:
        logger.error("Planner failed: %s", e)
        raise AnalyticsPipelineError("planner", "Failed to produce an execution plan", e)

    # ── Stage 2: Generate SQL ─────────────────────────────────────────────────
    try:
        sql_queries = generate(execution_plan)
        logger.debug("SQL generated: %s", sql_queries)
    except Exception as e:
        logger.error("SQL generator failed: %s", e)
        raise AnalyticsPipelineError("sql_generator", "Failed to generate SQL from plan", e)

    # ── Stage 3: Execute ──────────────────────────────────────────────────────
    try:
        results = execute(sql_queries)
        logger.debug("Execution returned %s result set(s)", len(results) if hasattr(results, '__len__') else '?')
    except Exception as e:
        logger.error("Executor failed: %s", e)
        raise AnalyticsPipelineError("executor", "Failed to execute SQL queries", e)

    # ── Stage 4: Generate Insights ────────────────────────────────────────────
    try:
        insights = generate_insights(query, results)
        logger.debug("Insights generated successfully")
    except Exception as e:
        logger.error("Insight generator failed: %s", e)
        raise AnalyticsPipelineError("insight_generator", "Failed to generate insights from results", e)

    logger.info("Analytics pipeline completed successfully")

    return {
        "query":    query,
        "plan":     execution_plan,
        "sql":      sql_queries,
        "results":  results,
        "insights": insights,
        "success":  True,
    }


def safe_run_analytics(query: str) -> dict[str, Any]:
    """
    Same as run_analytics but never raises — catches pipeline errors
    and returns a structured error response instead.

    Use this in API endpoints where you want to return a clean error
    response to the client rather than letting the exception propagate.

    Args:
        query: A natural-language analytics question.

    Returns:
        On success: same dict as run_analytics with success=True.
        On failure: a dict with success=False, the failed stage,
                    and a user-friendly error message.
    """
    try:
        return run_analytics(query)
    except AnalyticsPipelineError as e:
        logger.error("Pipeline failed at stage '%s': %s", e.stage, e.original)
        return {
            "query":   query,
            "success": False,
            "stage":   e.stage,
            "error":   str(e.reason),
            "detail":  str(e.original),
        }
    except Exception as e:
        # Unexpected error outside the pipeline stages
        logger.exception("Unexpected error during analytics run")
        return {
            "query":   query,
            "success": False,
            "stage":   "unknown",
            "error":   "An unexpected error occurred",
            "detail":  str(e),
        }
