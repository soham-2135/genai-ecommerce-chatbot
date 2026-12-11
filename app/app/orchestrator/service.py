"""Coordinates memory, task planning, backend execution, and response persistence."""

from __future__ import annotations

import json
from typing import Any

from app.analytics.analytics_service import safe_run_analytics
from app.faq.service import FAQService
from app.product.product_service import safe_run_product
from app.recommendation.recommendation_service import safe_run_recommendation
from app.shared import memory
from app.orchestrator.planner import OrchestrationPlanner, OrchestrationPlanningError
from app.orchestrator.schemas import Backend, BackendResult, OrchestratedResponse, Task


class ChatOrchestrator:
    """Runs up to three backend tasks with session memory around each chat turn."""

    def __init__(self, faq_service: FAQService, planner: OrchestrationPlanner | None = None) -> None:
        self._faq_service = faq_service
        self._planner = planner or OrchestrationPlanner()

    def handle(self, session_id: str, query: str) -> OrchestratedResponse:
        """Plan, execute, combine, and persist one user chat turn."""
        normalized_query = query.strip()
        if not normalized_query:
            return OrchestratedResponse(session_id=session_id, answer="Please enter a question.", tasks=[])

        history = memory.get_sliding_window(session_id, limit=10)
        state = memory.get_conversation_state(session_id)
        summary = memory.get_conversation_summary(session_id)

        import json

        print("\n===== MEMORY =====")
        print("STATE:", state)
        print("SUMMARY:", summary)

        print("HISTORY:")
        print(json.dumps(history, indent=2))

        try:
            plan = self._planner.plan(
                normalized_query,
                history=history,
                state=state,
                summary=summary,
            )
        except OrchestrationPlanningError:
            answer = "I couldn't understand that request. Please try again with a little more detail."
            memory.save_chat_history(session_id, normalized_query, answer)
            return OrchestratedResponse(session_id=session_id, answer=answer, tasks=[])

        if not plan.tasks:
            answer = plan.clarification or "Please tell me what you would like help with."
            memory.save_chat_history(session_id, normalized_query, answer)
            return OrchestratedResponse(session_id=session_id, answer=answer, tasks=[])

        results = [self._run_task(task) for task in plan.tasks]
        answer = self._combine_answers(results)
        memory_note = self._build_memory_note(results)
        memory.save_chat_history(session_id, normalized_query, answer, memory_note)
        memory.update_conversation_state(session_id, self._state_for(plan.tasks))
        return OrchestratedResponse(session_id=session_id, answer=answer, tasks=results)

    def _run_task(self, task: Task) -> BackendResult:
        try:
            if task.backend is Backend.FAQ:
                content: Any = self._faq_service.answer(task.query).as_dict()
                # A no-match FAQ fallback is still a successful backend response.
                success = True
            elif task.backend is Backend.PRODUCT:
                pipeline_result = safe_run_product(task.query)
                content = {
                    "response": pipeline_result.get("response"),
                    "error": pipeline_result.get("error", "No product was returned."),
                }
                success = bool(pipeline_result.get("success"))
            elif task.backend is Backend.RECOMMENDATION:
                pipeline_result = safe_run_recommendation(task.query)
                content = {
                    "response": pipeline_result.get("response"),
                    "error": pipeline_result.get("error", "No recommendation result was returned."),
                }
                success = bool(pipeline_result.get("success"))
            else:
                pipeline_result = safe_run_analytics(task.query)
                content = {
                    "insights": pipeline_result.get("insights"),
                    "error": pipeline_result.get("error"),
                }
                success = bool(pipeline_result.get("success"))
            return BackendResult(backend=task.backend, query=task.query, content=content, success=success)
        except Exception as exc:
            return BackendResult(
                backend=task.backend,
                query=task.query,
                content={"error": "The backend could not process this request."},
                success=False,
            )

    @staticmethod
    def _message_from_pipeline(content: dict[str, Any], response_key: str) -> str:
        response = content.get(response_key)

        if not isinstance(response, dict):
            return str(response or content.get("error") or "No result was returned.")

        lines: list[str] = []

        if response.get("message"):
            lines.append(response["message"])

        groups = (
                response.get("recommendation_groups")
                or response.get("groups")
                or []
        )

        for group in groups:
            lines.append(f"\n{group.get('group_name', 'Results')}")

            for product in group.get("products", []):
                lines.append("")

                for key, value in product.items():
                    if value is not None:
                        lines.append(f"{key}: {value}")

        return "\n".join(lines)

    @staticmethod
    def _combine_answers(results: list[BackendResult]) -> str:
        sections: list[str] = []
        labels = {
            Backend.FAQ: "FAQ",
            Backend.PRODUCT: "Product search",
            Backend.RECOMMENDATION: "Recommendations",
            Backend.ANALYTICS: "Analytics",
        }
        for result in results:
            print("\n=== BACKEND RESULT ===")
            print("BACKEND:", result.backend)
            print("SUCCESS:", result.success)
            print("CONTENT:", result.content)

            if result.success:
                content = result.content
                if result.backend is Backend.FAQ:
                    message = str(content["answer"])
                elif result.backend is Backend.ANALYTICS:
                    message = str(content.get("insights", "No analytics result was returned."))
                else:
                    message = ChatOrchestrator._message_from_pipeline(content, "response")
                sections.append(f"{labels[result.backend]}: {message}")
            else:
                sections.append(f"{labels[result.backend]}: I couldn't complete this part of your request.")
        return "\n\n".join(sections)

    @staticmethod
    def _build_memory_note(results: list[BackendResult]) -> str:

        memory_notes = []

        for result in results:

            if not result.success:
                continue

            # ---------------- PRODUCT / RECOMMENDATION ----------------

            if result.backend in (
                    Backend.PRODUCT,
                    Backend.RECOMMENDATION
            ):

                response = result.content.get("response") or {}

                groups = (
                        response.get("groups")
                        or response.get("recommendation_groups")
                        or []
                )

                products = []

                for group in groups:
                    for product in group.get("products", []):
                        products.append({
                            "name": product.get("product_name"),
                            "brand": product.get("brand"),
                            "price": product.get("price")
                        })

                memory_notes.append({
                    "intent": result.backend.value,
                    "query": result.query,
                    "products": products[:5]
                })

            # ---------------- FAQ ----------------

            elif result.backend is Backend.FAQ:

                memory_notes.append({
                    "intent": "faq",
                    "query": result.query,
                    "answer": result.content.get("answer")
                })

            # ---------------- ANALYTICS ----------------

            elif result.backend is Backend.ANALYTICS:

                memory_notes.append({
                    "intent": "analytics",
                    "query": result.query,
                    "answer": result.content.get("insights")
                })

        return json.dumps(memory_notes)

    @staticmethod
    def _state_for(tasks: list[Task]) -> str:
        return json.dumps(
            {
                "active_backends": [task.backend.value for task in tasks],
                "last_backend": tasks[-1].backend.value,
                "last_queries": [task.query for task in tasks],
            }
        )
