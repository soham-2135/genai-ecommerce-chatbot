"""
product_service.py
--------------------------
Orchestrates the full recommendation pipeline:
    query → plan → SQL → execute → rank → response

This module is the single entry point for all recommendation requests.
It coordinates the other modules but contains no LLM calls,
no SQL logic, no ranking logic, and no business logic of its own.

Mirrors analytics_service.py exactly — only the pipeline stages differ.
"""

import logging
from typing import Any

from app.recommendation.executor import execute
from app.recommendation.planner import plan
from app.recommendation.ranker import rank
from app.recommendation.response_generator import generate as generate_response
from app.recommendation.sql_generator import generate

logger = logging.getLogger(__name__)


# ── Exceptions ────────────────────────────────────────────────────────────────

class RecommendationPipelineError(Exception):
    """
    Raised when any stage of the recommendation pipeline fails.
    Wraps the underlying exception with context about which
    stage failed so the caller can handle or log it clearly.

    Mirrors AnalyticsPipelineError from analytics_service.py.
    """

    def __init__(self, stage: str, reason: str, original: Exception):
        self.stage    = stage
        self.reason   = reason
        self.original = original
        super().__init__(f"[{stage}] {reason}: {original}")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_recommendation(query: str) -> dict[str, Any]:
    """
    Run a natural-language recommendation query through the full pipeline.

    Pipeline stages:
        1. planner           — decides what product data to fetch and how many to return
        2. sql_generator     — converts the plan into one or more SQLite SELECT queries
        3. executor          — runs the queries against the database
        4. ranker            — scores and ranks candidate products (pure Python, no LLM)
        5. response_generator — converts ranked products into a natural-language response

    Args:
        query: A natural-language recommendation request, e.g.
               "Recommend me the top 3 running shoes under Rs. 3000."

    Returns:
        A dict with the following keys:
            query        (str)        — the original question
            plan         (Any)        — the execution plan from the planner
            sql          (Any)        — the generated SQL query/queries
            results      (Any)        — raw results returned by the executor
            ranked       (list[dict]) — ranked product list from the ranker
            response     (dict)       — final response with message + recommendations
            success      (bool)       — True if the pipeline completed without error

    Raises:
        RecommendationPipelineError: if any stage fails, with the stage name and reason.
    """
    logger.info("Recommendation query received: %s", query)

    # ── Stage 1: Plan ─────────────────────────────────────────────────────────
    try:
        execution_plan = plan(query)
        logger.debug("Plan produced: %r", execution_plan)
    except Exception as e:
        logger.error("Planner failed: %s", e)
        raise RecommendationPipelineError(
            "planner", "Failed to produce an execution plan", e
        )
    request_count = getattr(execution_plan,"recommendation_count", 5)

    try:
        request_count = int(request_count)
    except (TypeError, ValueError):
        request_count = 5

    if request_count < 1:
        request_count = 5

    MAX_RECOMMENDATIONS = 20

    recommendation_count = min(request_count,MAX_RECOMMENDATIONS)
    execution_plan.recommendation_count = recommendation_count



    # ── Stage 2: Generate SQL ─────────────────────────────────────────────────
    try:

        sql_queries = generate(execution_plan)

        print("\n========== GENERATED SQL ==========")

        for query in sql_queries:
            print(query.sql)

        logger.debug("SQL generated: %s", sql_queries)
    except Exception as e:
        logger.error("SQL generator failed: %s", e)
        raise RecommendationPipelineError(
            "sql_generator", "Failed to generate SQL from plan", e
        )

    # ── Stage 3: Execute ──────────────────────────────────────────────────────
    try:
        results = execute(sql_queries)
        logger.debug(
            "Execution returned %s result set(s)",
            len(results) if hasattr(results, "__len__") else "?",
        )
    except Exception as e:
        logger.error("Executor failed: %s", e)
        raise RecommendationPipelineError(
            "executor", "Failed to execute SQL queries", e
        )

    # ── Stage 4: Rank ─────────────────────────────────────────────────────────
    try:
        recommendation_count = getattr(execution_plan, "recommendation_count", 5)

        '''
        print("\n========== EXECUTOR RESULTS ==========")
        print(results)

        for result in results:
            print("\nSTEP ID:", result.step_id)
            print("ROW COUNT:", result.row_count)
            print("FIRST 2 ROWS:", result.rows[:2])
            '''

        ranked_products = rank(results, top_n=recommendation_count)
        logger.debug("Ranker returned %d ranked product(s)", len(ranked_products))
    except Exception as e:
        logger.error("Ranker failed: %s", e)
        raise RecommendationPipelineError(
            "ranker", "Failed to rank candidate products", e
        )

    # ── Stage 5: Generate Response ────────────────────────────────────────────
    try:
        response = generate_response(query, ranked_products, execution_plan)
        logger.debug("Response generated successfully")
    except Exception as e:
        logger.error("Response generator failed: %s", e)
        raise RecommendationPipelineError(
            "response_generator", "Failed to generate recommendation response", e
        )

    logger.info("Recommendation pipeline completed successfully")

    return {
        "query":    query,
        "plan":     execution_plan,
        "sql":      sql_queries,
        "results":  results,
        "ranked":   ranked_products,
        "response": response,
        "success":  True,
    }


def safe_run_recommendation(query: str) -> dict[str, Any]:
    """
    Same as run_recommendation but never raises — catches pipeline errors
    and returns a structured error response instead.

    Use this in API endpoints where you want to return a clean JSON error
    to the client rather than letting the exception propagate.

    Args:
        query: A natural-language recommendation request.

    Returns:
        On success: same dict as run_recommendation with success=True.
        On failure: a dict with success=False, the failed stage,
                    and a user-friendly error message.
    """
    try:
        return run_recommendation(query)
    except RecommendationPipelineError as e:
        logger.error("Pipeline failed at stage '%s': %s", e.stage, e.original)
        return {
            "query":   query,
            "success": False,
            "stage":   e.stage,
            "error":   str(e.reason),
            "detail":  str(e.original),
        }
    except Exception as e:
        # Unexpected error outside the named pipeline stages
        logger.exception("Unexpected error during recommendation run")
        return {
            "query":   query,
            "success": False,
            "stage":   "unknown",
            "error":   "An unexpected error occurred",
            "detail":  str(e),
        }
