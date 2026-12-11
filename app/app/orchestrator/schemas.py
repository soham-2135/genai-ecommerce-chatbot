"""Validated contracts shared by the orchestrator planner and service."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Backend(str, Enum):
    FAQ = "faq"
    PRODUCT = "product"
    RECOMMENDATION = "recommendation"
    ANALYTICS = "analytics"


class Task(BaseModel):
    """One complete request delegated to one backend."""

    backend: Backend
    query: str = Field(min_length=1, max_length=2_000)


class OrchestrationPlan(BaseModel):
    """The structured result produced by the Groq orchestration planner."""

    tasks: list[Task] = Field(default_factory=list)
    clarification: str | None = None


class BackendResult(BaseModel):
    """The result of running one validated task."""

    backend: Backend
    query: str
    content: Any
    success: bool


class OrchestratedResponse(BaseModel):
    """The API-safe response returned for one chat turn."""

    session_id: str
    answer: str
    tasks: list[BackendResult]
