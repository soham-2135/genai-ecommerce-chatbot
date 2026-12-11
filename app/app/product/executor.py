"""
executor.py
-----------
Executes a list of SQLQuery objects against the SQLite database
and returns raw results as a list of QueryResult objects.

Responsibilities:
  - Open a read-only database connection
  - Execute each SQLQuery in step_id order
  - Return structured raw results

Does NOT:
  - Generate SQL
  - Make planning decisions
  - Rank or interpret results

Mirrors analytics/executor.py exactly.
Only the module docstring and db_path resolution differ.
"""

import logging
import sqlite3
from dataclasses import dataclass, field
from app.product.sql_generator import SQLQuery
from app.shared.paths import DATABASE_PATH

logger  = logging.getLogger(__name__)
db_path = DATABASE_PATH


# ── Types ─────────────────────────────────────────────────────────────────────

@dataclass
class QueryResult:
    """
    Raw result from executing one SQL query.
    Consumed by response_formatter.format_results().
    """
    step_id:   int
    sql:       str
    columns:   list[str]
    rows:      list[dict]
    row_count: int = field(init=False)

    def __post_init__(self):
        self.row_count = len(self.rows)

    def __repr__(self) -> str:
        return (
            f"QueryResult(step_id={self.step_id}, "
            f"rows={self.row_count}, columns={self.columns})"
        )


# ── Errors ────────────────────────────────────────────────────────────────────

class ExecutorError(Exception):
    """Raised when a query fails to execute."""


# ── Core ──────────────────────────────────────────────────────────────────────

def execute(sql_queries: list[SQLQuery]) -> list[QueryResult]:
    """
    Execute a list of SQLQuery objects and return raw results.

    Queries are executed in step_id order. Each result set is
    returned as a list of row dicts keyed by column name.

    A single database connection is opened for the entire batch
    and closed when all queries are done.

    Args:
        sql_queries: List of SQLQuery objects from sql_generator.generate().

    Returns:
        A list of QueryResult objects, one per SQLQuery, in step_id order.

    Raises:
        ExecutorError: if the database cannot be opened or a query fails.
    """
    if not sql_queries:
        logger.warning("executor.execute called with an empty query list")
        return []

    logger.info("Executing %d SQL queries", len(sql_queries))

    try:
        # Open in read-only URI mode — prevents any accidental writes
        uri  = f"file:{db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.OperationalError as e:
        logger.error("Failed to open database at %s: %s", db_path, e)
        raise ExecutorError(f"Cannot open database: {e}") from e

    results: list[QueryResult] = []

    try:
        sorted_queries = sorted(sql_queries, key=lambda q: q.step_id)

        for query in sorted_queries:
            logger.debug("Executing step %d: %s", query.step_id, query.sql[:80])
            result = _run_single(conn, query)
            results.append(result)
            logger.info(
                "Step %d returned %d row(s)", query.step_id, result.row_count
            )
    finally:
        conn.close()

    return results


def _run_single(conn: sqlite3.Connection, query: SQLQuery) -> QueryResult:
    """
    Execute a single SQLQuery on an open connection.

    Args:
        conn:  An open sqlite3 connection.
        query: The SQLQuery to execute.

    Returns:
        A QueryResult with columns and rows populated.

    Raises:
        ExecutorError: if the query raises a sqlite3 error.
    """
    try:
        cursor   = conn.execute(query.sql)
        raw_rows = cursor.fetchall()
    except sqlite3.Error as e:
        logger.error(
            "Query failed for step %d: %s\nSQL: %s", query.step_id, e, query.sql
        )
        raise ExecutorError(f"Step {query.step_id} query failed: {e}") from e

    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    rows    = [dict(row) for row in raw_rows]

    return QueryResult(
        step_id = query.step_id,
        sql     = query.sql,
        columns = columns,
        rows    = rows,
    )
