"""
insight_generator.py
--------------------
Converts raw SQL query results into natural-language business insights.

Responsibilities:
  - Format raw QueryResult objects into a readable context string
  - Call the LLM with the insight generator prompt
  - Return a clean natural-language insight string

Does NOT:
  - Execute SQL queries
  - Make planning decisions
  - Generate SQL
"""

import json
import logging
import os

from groq import Groq
from dotenv import load_dotenv

from app.analytics.executor import QueryResult
from app.analytics.prompts import INSIGHT_GENERATOR_SYSTEM_PROMPT, INSIGHT_GENERATOR_USER_TEMPLATE

load_dotenv()
logger = logging.getLogger(__name__)

_client         = Groq()
_model          = os.environ["GROQ_MODEL"]
_MAX_ROWS_SHOWN = 50   # cap rows sent to LLM to stay within token budget


# ── Errors ────────────────────────────────────────────────────────────────────

class InsightGeneratorError(Exception):
    """Raised when insight generation fails."""


# ── Core ──────────────────────────────────────────────────────────────────────

def generate(query: str, results: list[QueryResult]) -> str:
    """
    Convert raw database results into a natural-language business insight.

    Multiple result sets (from multi-step plans) are combined into a
    single coherent insight. If all result sets are empty, the insight
    will clearly state that no data was found.

    Args:
        query:   The original natural-language analytics question.
        results: List of QueryResult objects from executor.execute().

    Returns:
        A natural-language string containing the business insight.

    Raises:
        InsightGeneratorError: if the LLM call fails.
    """
    logger.info("Generating insights for query: %s", query)

    results_text = _format_results(results)
    user_message = INSIGHT_GENERATOR_USER_TEMPLATE.format(
        query=query,
        results=results_text,
    )

    try:
        response = _client.chat.completions.create(
            model=_model,
            temperature=0.3,   # slight creativity for natural prose
            max_tokens=512,
            messages=[
                {"role": "system", "content": INSIGHT_GENERATOR_SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
    except Exception as e:
        logger.error("LLM call failed in insight_generator: %s", e)
        raise InsightGeneratorError(f"LLM call failed: {e}") from e

    insight = response.choices[0].message.content.strip()
    logger.debug("Insight generated: %s", insight[:120])
    return insight


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_results(results: list[QueryResult]) -> str:
    """
    Serialise a list of QueryResult objects into a compact,
    readable string suitable for including in a prompt.

    Caps each result set at _MAX_ROWS_SHOWN rows to stay within
    the LLM's token budget.

    Args:
        results: List of QueryResult objects.

    Returns:
        A formatted string representing all result sets.
    """
    if not results:
        return "No data was returned from the database."

    parts: list[str] = []

    for result in results:
        header = f"--- Result Set (Step {result.step_id}) ---"

        if result.row_count == 0:
            parts.append(f"{header}\nNo rows returned.")
            continue

        # Truncate to avoid token overflow
        rows_to_show = result.rows[:_MAX_ROWS_SHOWN]
        truncation_note = ""
        if result.row_count > _MAX_ROWS_SHOWN:
            truncation_note = (
                f"\n[Showing {_MAX_ROWS_SHOWN} of {result.row_count} rows]"
            )

        rows_json = json.dumps(rows_to_show, indent=2, default=str)
        parts.append(f"{header}{truncation_note}\n{rows_json}")

    return "\n\n".join(parts)
