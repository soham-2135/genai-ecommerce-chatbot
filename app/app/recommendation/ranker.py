"""
ranker.py
---------
Scores and ranks candidate products retrieved by the executor.

Responsibilities:
  - Flatten raw QueryResult rows into a single candidate pool
  - Deduplicate candidates by product_id
  - Score each candidate using a weighted formula
  - Return the top N ranked products as a list of dicts

Does NOT:
  - Call any LLM
  - Execute SQL queries
  - Format the final response

Design:
  The scoring formula is intentionally simple and transparent so it is
  easy to extend. Each signal is normalised to [0, 1] before weighting
  so no single signal dominates purely because of its numeric scale.

  Current signals:
    - rating       (weight 0.6) — average star rating, normalised over 0–5
    - review_count (weight 0.4) — social proof via number of reviews,
                                   normalised using log scale to reduce the
                                   outsized influence of products with very
                                   large review counts

  Planned extensions (add new signals here without changing the interface):
    - purchase_count  — product popularity from Orders table
    - profit_margin   — (price - cost_price) / price, from Products table
    - recency         — boost products added or purchased recently
    - personalisation — user history or click behaviour from Click_Logs
"""

import logging
import math
from typing import Any

from app.recommendation.executor import QueryResult

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

# Scoring weights — must sum to 1.0
_WEIGHT_RATING       = 0.6
_WEIGHT_REVIEW_COUNT = 0.4

# Normalisation constants
_MAX_RATING      = 5.0          # maximum possible star rating
_LOG_REVIEW_BASE = math.e       # natural log base for review count normalisation
_LOG_REVIEW_CAP  = 10_000       # review counts above this are treated as equal


# ── Errors ────────────────────────────────────────────────────────────────────

class RankerError(Exception):
    """Raised when the ranker cannot process the candidate products."""


# ── Core ──────────────────────────────────────────────────────────────────────

def rank(results: list[QueryResult], top_n: int = 5) -> list[list[dict[str, any]]]:
    """
    Score and rank candidate products from one or more QueryResult sets.

    Products from all result sets are pooled together and deduplicated
    before scoring. This allows multi-step plans that fetch products from
    different categories to be ranked uniformly.

    Args:
        results: List of QueryResult objects from executor.execute().
        top_n:   Number of top-ranked products to return. Defaults to 5.

    Returns:
        A list of product dicts sorted by descending score, length <= top_n.
        Each dict contains all original product fields plus:
            - rank  (int)   — 1-based rank position
            - score (float) — composite score rounded to 4 decimal places

    Raises:
        RankerError: if results are empty or no valid candidates are found.
    """
    if not results:
        logger.warning("Ranker received empty results list")
        raise RankerError("No query results to rank")

    ranked_groups: list[list[dict[str, Any]]] = []

    for result in results:

        candidates = _flatten_and_deduplicate(result)

        if not candidates:
            logger.warning(
                "Step %d produced no valid candidates",
                result.step_id,
            )

            ranked_groups.append([])
            continue

        logger.info(
            "Ranking %d candidate(s) for step %d",
            len(candidates),
            result.step_id,
        )

        scored = _score_candidates(candidates)

        ranked = sorted(
            scored,
            key=lambda p: (
                -p["score"],
                p["product_id"]
            )
        )

        top = ranked[:top_n]

        for position, product in enumerate(top, start=1):
            product["rank"] = position

        ranked_groups.append(top)

    if not any(ranked_groups):
        raise RankerError("No candidate products available to rank")

    return ranked_groups


# ── Helpers ───────────────────────────────────────────────────────────────────

def _flatten_and_deduplicate(result: QueryResult) -> list[dict[str, Any]]:
    """
    Merge all rows from all QueryResult sets into a single list,
    keeping only the first occurrence of each product_id.

    Args:
        result:  QueryResult objects.

    Returns:
        A deduplicated list of product row dicts.
    """
    seen:       set[int]            = set()
    candidates: list[dict[str, Any]] = []

    if result.row_count == 0:
        logger.debug(
            "Step %d returned 0 rows",
            result.step_id,
        )
        return candidates

    for row in result.rows:

        pid = row.get("product_id")

        if pid is None:
            logger.warning(
                "Row missing product_id: %s",
                row,
            )
            continue

        if pid in seen:
            logger.debug(
                "Duplicate product_id %d",
                pid,
            )
            continue

        seen.add(pid)
        candidates.append(row)

    logger.debug(
        "Step %d -> %d unique candidates",
        result.step_id,
        len(candidates),
    )

    return candidates


def _score_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Compute a composite score for each candidate product.

    Scoring formula:
        score = (rating_norm * 0.6) + (review_norm * 0.4)

    Where:
        rating_norm = rating / 5.0
        review_norm = log(min(review_count, 10000) + 1) / log(10001)

    The log normalisation for review_count ensures that a product with
    10,000 reviews doesn't score infinitely higher than one with 1,000 reviews.
    The +1 prevents log(0) for products with no reviews.

    Args:
        candidates: List of product row dicts, each with 'rating' and 'review_count'.

    Returns:
        The same list with a 'score' field added to each dict.
    """
    log_denominator = math.log(_LOG_REVIEW_CAP + 1, _LOG_REVIEW_BASE)

    for product in candidates:
        rating       = _safe_float(product.get("rating"),       default=0.0)
        review_count = _safe_int(product.get("review_count"),   default=0)

        # Normalise rating: 0.0 – 1.0
        rating_norm = min(rating, _MAX_RATING) / _MAX_RATING

        # Normalise review_count: 0.0 – 1.0 using log scale
        capped_reviews = min(review_count, _LOG_REVIEW_CAP)
        review_norm    = math.log(capped_reviews + 1, _LOG_REVIEW_BASE) / log_denominator

        score = (rating_norm * _WEIGHT_RATING) + (review_norm * _WEIGHT_REVIEW_COUNT)

        product["score"] = round(score, 4)

        logger.debug(
            "product_id=%s rating=%.1f review_count=%d "
            "rating_norm=%.4f review_norm=%.4f score=%.4f",
            product.get("product_id"),
            rating,
            review_count,
            rating_norm,
            review_norm,
            score,
        )

    return candidates


def _safe_float(value: Any, default: float = 0.0) -> float:
    """
    Safely convert a value to float, returning default on failure.

    Args:
        value:   The value to convert.
        default: Fallback value if conversion fails.

    Returns:
        A float.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    """
    Safely convert a value to int, returning default on failure.

    Args:
        value:   The value to convert.
        default: Fallback value if conversion fails.

    Returns:
        An int.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
