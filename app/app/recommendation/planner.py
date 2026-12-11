"""
planner.py
----------
Receives a natural-language recommendation request and returns a structured
execution plan describing what candidate products need to be fetched.

Responsibilities:
  - Call the LLM with the recommendation planner prompt
  - Parse and validate the JSON plan
  - Return a structured ExecutionPlan with recommendation_count

Does NOT:
  - Generate SQL
  - Execute queries
  - Rank or interpret results

Mirrors analytics/planner.py exactly.
Only the prompt and the addition of recommendation_count differ.
"""

import json
import logging
import os
from typing import Any

from groq import Groq
from dotenv import load_dotenv

from app.recommendation.prompts import PLANNER_SYSTEM_PROMPT, PLANNER_USER_TEMPLATE

load_dotenv()
logger = logging.getLogger(__name__)

_client = Groq()
_model  = os.environ["GROQ_MODEL"]


# ── Types ─────────────────────────────────────────────────────────────────────

class PlanStep:
    """Represents a single step in the execution plan."""

    def __init__(self, step_id: int, description: str, depends_on: list[int]):
        self.step_id     = step_id
        self.description = description
        self.depends_on  = depends_on

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id":     self.step_id,
            "description": self.description,
            "depends_on":  self.depends_on,
        }

    def __repr__(self) -> str:
        return f"PlanStep(step_id={self.step_id}, description={self.description!r})"


class ExecutionPlan:
    """
    Structured execution plan returned by the planner.
    Consumed by sql_generator.generate().

    Extends the analytics ExecutionPlan with recommendation_count —
    the number of products the user wants recommended.
    """

    def __init__(
        self,
        query_type:           str,
        steps:                list[PlanStep],
        final_goal:           str,
        recommendation_count: int = 5,
    ):
        self.query_type           = query_type   # "single" | "multi"
        self.steps                = steps
        self.final_goal           = final_goal
        self.recommendation_count = recommendation_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type":           self.query_type,
            "recommendation_count": self.recommendation_count,
            "steps":                [s.to_dict() for s in self.steps],
            "final_goal":           self.final_goal,
        }

    def __repr__(self) -> str:
        return (
            f"ExecutionPlan(type={self.query_type}, "
            f"steps={len(self.steps)}, "
            f"recommendation_count={self.recommendation_count})"
        )


# ── Errors ────────────────────────────────────────────────────────────────────

class PlannerError(Exception):
    """Raised when the planner cannot produce a valid execution plan."""


# ── Core ──────────────────────────────────────────────────────────────────────

def plan(query: str) -> ExecutionPlan:
    """
    Analyse a natural-language recommendation request and return
    a structured ExecutionPlan.

    The planner decides:
      - Whether the request needs one SQL query or multiple
      - What each query should logically retrieve (in business terms)
      - The dependency order between steps
      - How many products the user wants recommended

    This function never generates SQL — that is sql_generator's job.

    Args:
        query: A natural-language recommendation request, e.g.
               "Show me the top 3 Nike running shoes under Rs. 4000."

    Returns:
        An ExecutionPlan containing ordered PlanStep objects
        and the desired recommendation_count.

    Raises:
        PlannerError: if the LLM response cannot be parsed into a valid plan.
    """
    logger.info("Planning recommendation query: %s", query)

    user_message = PLANNER_USER_TEMPLATE.format(query=query)

    try:
        response = _client.chat.completions.create(
            model=_model,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
    except Exception as e:
        logger.error("LLM call failed in planner: %s", e)
        raise PlannerError(f"LLM call failed: {e}") from e

    raw = response.choices[0].message.content.strip()
    logger.debug("Raw planner response: %s", raw)

    return _parse_plan(raw)


def _parse_plan(raw: str) -> ExecutionPlan:
    """
    Parse the LLM's JSON response into an ExecutionPlan.

    Args:
        raw: Raw string response from the LLM.

    Returns:
        A validated ExecutionPlan.

    Raises:
        PlannerError: if JSON is malformed or required fields are missing.
    """
    # Strip markdown code fences if the model wrapped its output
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
        logger.error("Failed to parse planner JSON: %s\nRaw: %s", e, raw)
        raise PlannerError(f"Planner returned invalid JSON: {e}") from e

    # Validate required top-level keys
    for key in ("query_type", "steps", "final_goal"):
        if key not in data:
            raise PlannerError(f"Planner response missing required key: '{key}'")

    if not isinstance(data["steps"], list) or len(data["steps"]) == 0:
        raise PlannerError("Planner returned an empty steps list")

    # Extract recommendation_count — default to 5 if missing or invalid
    try:
        recommendation_count = int(data.get("recommendation_count", 5))
        if recommendation_count < 1:
            logger.warning(
                "Planner returned recommendation_count=%d; clamping to 1",
                recommendation_count,
            )
            recommendation_count = 5
    except (TypeError, ValueError):
        logger.warning(
            "Planner returned non-integer recommendation_count=%r; defaulting to 5",
            data.get("recommendation_count"),
        )
        recommendation_count = 5

    steps: list[PlanStep] = []
    for raw_step in data["steps"]:
        for field in ("step_id", "description"):
            if field not in raw_step:
                raise PlannerError(f"Plan step missing required field: '{field}'")
        steps.append(
            PlanStep(
                step_id     = int(raw_step["step_id"]),
                description = str(raw_step["description"]),
                depends_on  = [int(d) for d in raw_step.get("depends_on", [])],
            )
        )

    execution_plan = ExecutionPlan(
        query_type           = str(data["query_type"]),
        steps                = steps,
        final_goal           = str(data["final_goal"]),
        recommendation_count = recommendation_count,
    )

    logger.info("Plan created: %r", execution_plan)
    return execution_plan
