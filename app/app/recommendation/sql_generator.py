"""
sql_generator.py
----------------
Converts a structured ExecutionPlan into one or more SQLite SELECT queries
that retrieve candidate products for the ranker.

Responsibilities:
  - Call the LLM with the recommendation SQL generator prompt and the execution plan
  - Parse and validate the returned SQL queries
  - Return a list of SQLQuery objects ready for the executor

Does NOT:
  - Execute queries
  - Rank or score products
  - Make planning decisions

Mirrors analytics/sql_generator.py exactly.
Only the prompt changes — all parsing, validation, and safety logic is identical.
"""

import json
import logging
import os
import re
from dataclasses import dataclass

from groq import Groq
from dotenv import load_dotenv

from app.recommendation.planner import ExecutionPlan
from app.recommendation.prompts import SQL_GENERATOR_SYSTEM_PROMPT, SQL_GENERATOR_USER_TEMPLATE

load_dotenv()
logger = logging.getLogger(__name__)

_client = Groq()
_model  = os.environ["GROQ_MODEL"]


# ── Types ─────────────────────────────────────────────────────────────────────

@dataclass
class SQLQuery:
    """
    A single SQL query tied to a plan step.
    Consumed by executor.execute().
    """
    step_id: int
    sql:     str

    def __repr__(self) -> str:
        preview = self.sql[:60].replace("\n", " ")
        return f"SQLQuery(step_id={self.step_id}, sql={preview!r}...)"


# ── Errors ────────────────────────────────────────────────────────────────────

class SQLGeneratorError(Exception):
    """Raised when SQL generation fails or produces unsafe queries."""


# ── Safety guard ──────────────────────────────────────────────────────────────

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE|REPLACE|ATTACH)\b",
    re.IGNORECASE,
)


def _is_safe_select(sql: str) -> bool:
    """
    Return True only if the query is a SELECT and contains no
    data-mutating keywords.

    Args:
        sql: The SQL string to check.

    Returns:
        True if safe, False otherwise.
    """
    stripped = sql.strip()
    if not stripped.upper().startswith("SELECT"):
        return False
    if _FORBIDDEN_KEYWORDS.search(stripped):
        return False
    return True


# ── Core ──────────────────────────────────────────────────────────────────────

def generate(execution_plan: ExecutionPlan) -> list[SQLQuery]:
    """
    Convert an ExecutionPlan into a list of validated SQLite SELECT queries
    that retrieve candidate products for ranking.

    One SQLQuery is produced per plan step, in step_id order.
    Each query is validated to be a safe SELECT before being returned.

    Args:
        execution_plan: The ExecutionPlan produced by planner.plan().

    Returns:
        A list of SQLQuery objects, one per plan step.

    Raises:
        SQLGeneratorError: if the LLM response cannot be parsed,
                           or if any generated query is unsafe.
    """
    logger.info("Generating SQL for recommendation plan: %r", execution_plan)

    plan_dict    = execution_plan.to_dict()
    user_message = SQL_GENERATOR_USER_TEMPLATE.format(
        plan=json.dumps(plan_dict, indent=2)
    )

    try:
        response = _client.chat.completions.create(
            model=_model,
            temperature=0.0,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": SQL_GENERATOR_SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
    except Exception as e:
        logger.error("LLM call failed in sql_generator: %s", e)
        raise SQLGeneratorError(f"LLM call failed: {e}") from e

    raw = response.choices[0].message.content.strip()
    logger.debug("Raw sql_generator response: %s", raw)

    return _parse_queries(raw, execution_plan)


def _parse_queries(raw: str, execution_plan: ExecutionPlan) -> list[SQLQuery]:
    """
    Parse the LLM's JSON response into a list of validated SQLQuery objects.

    Args:
        raw:            Raw string response from the LLM.
        execution_plan: The original plan, used to cross-check step counts.

    Returns:
        A list of SQLQuery objects sorted by step_id.

    Raises:
        SQLGeneratorError: if parsing fails or any query is unsafe.
    """
    cleaned = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error("Failed to parse sql_generator JSON: %s\nRaw: %s", e, raw)
        raise SQLGeneratorError(f"SQL generator returned invalid JSON: {e}") from e

    if "queries" not in data or not isinstance(data["queries"], list):
        raise SQLGeneratorError("SQL generator response missing 'queries' list")

    expected_steps = {s.step_id for s in execution_plan.steps}
    queries: list[SQLQuery] = []

    for item in data["queries"]:
        for field in ("step_id", "sql"):
            if field not in item:
                raise SQLGeneratorError(f"Query item missing required field: '{field}'")

        step_id = int(item["step_id"])
        sql     = str(item["sql"]).strip()

        if step_id not in expected_steps:
            logger.warning(
                "SQL generator returned unexpected step_id %d — skipping", step_id
            )
            continue

        if not _is_safe_select(sql):
            logger.error("Unsafe query rejected for step %d: %s", step_id, sql)
            raise SQLGeneratorError(
                f"Query for step {step_id} is not a safe SELECT statement"
            )

        queries.append(SQLQuery(step_id=step_id, sql=sql))
        logger.debug("SQL for step %d: %s", step_id, sql[:80])

    # Ensure we got a query for every plan step
    returned_steps = {q.step_id for q in queries}
    missing        = expected_steps - returned_steps
    if missing:
        raise SQLGeneratorError(
            f"SQL generator did not produce queries for steps: {sorted(missing)}"
        )

    return sorted(queries, key=lambda q: q.step_id)
