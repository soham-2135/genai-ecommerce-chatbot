"""Groq planner that turns one chat turn into bounded backend tasks."""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from groq import Groq
from pydantic import ValidationError

from app.orchestrator.prompts import ORCHESTRATOR_SYSTEM_PROMPT, ORCHESTRATOR_USER_TEMPLATE
from app.orchestrator.schemas import OrchestrationPlan


class OrchestrationPlanningError(Exception):
    """Raised when the LLM cannot produce a valid task plan."""


class OrchestrationPlanner:
    """Creates a validated, maximum-three-task backend plan."""

    MAX_TASKS = 3

    def __init__(self) -> None:
        load_dotenv()
        model = os.getenv("GROQ_MODEL")
        if not model:
            raise OrchestrationPlanningError("GROQ_MODEL is not configured")
        self._model = model
        self._client = Groq()

    def plan(self, query: str, *, history: list[dict], state: str | None, summary: str | None) -> OrchestrationPlan:
        user_message = ORCHESTRATOR_USER_TEMPLATE.format(
            query=query.strip(),
            history=json.dumps(history, ensure_ascii=False),
            state=state or "No saved state.",
            summary=summary or "No conversation summary.",
        )

        print("\n===== MEMORY =====")
        print("STATE:", state)
        print("SUMMARY:", summary)
        print("HISTORY:", history)

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0,
                max_tokens=768,
                messages=[
                    {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            raw = (response.choices[0].message.content or "").strip()

            print("\n" + "=" * 80)
            print("ORCHESTRATOR OUTPUT")
            print("=" * 80)
            print(raw)

            payload = json.loads(self._strip_code_fence(raw))

            print("\n===== GENERATED PLAN =====")
            print(json.dumps(payload, indent=2))

            plan = OrchestrationPlan(**payload)

        except (Exception, ValidationError) as exc:
            raise OrchestrationPlanningError("Unable to create a valid orchestration plan") from exc

        if len(plan.tasks) > self.MAX_TASKS:
            return OrchestrationPlan(
                clarification="I can handle up to three requests at a time. Please send the remaining questions separately."
            )
        if not plan.tasks and not plan.clarification:
            return OrchestrationPlan(clarification="Please tell me what you would like help with.")
        return plan

    @staticmethod
    def _strip_code_fence(raw: str) -> str:
        return raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
