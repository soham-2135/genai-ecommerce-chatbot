"""Groq-backed, grounded answer generation for retrieved FAQ context."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from dotenv import load_dotenv
from groq import Groq

from app.faq.prompts import FAQ_SYSTEM_PROMPT, FAQ_USER_TEMPLATE
from app.faq.retriever import FAQMatch

logger = logging.getLogger(__name__)


class FAQResponseGenerationError(Exception):
    """Raised when Groq cannot generate a grounded FAQ response."""


class FAQResponseGenerator:
    """Formats retrieved FAQs and asks Groq to answer using only that context."""

    def __init__(self, model: str | None = None) -> None:
        load_dotenv()
        self._model = model or os.getenv("GROQ_MODEL")
        if not self._model:
            raise FAQResponseGenerationError("GROQ_MODEL is not configured")
        self._client = Groq()

    def generate(self, query: str, matches: Sequence[FAQMatch]) -> str:
        """Generate a concise response grounded in *matches*."""
        if not matches:
            raise ValueError("At least one FAQ match is required")

        user_message = FAQ_USER_TEMPLATE.format(
            query=query.strip(),
            context=self._format_context(matches),
        )
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.2,
                max_tokens=256,
                messages=[
                    {"role": "system", "content": FAQ_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            answer = (response.choices[0].message.content or "").strip()
        except Exception as exc:
            raise FAQResponseGenerationError("Groq FAQ response generation failed") from exc

        if not answer:
            raise FAQResponseGenerationError("Groq returned an empty FAQ response")
        return answer

    @staticmethod
    def _format_context(matches: Sequence[FAQMatch]) -> str:
        return "\n\n".join(
            f"FAQ {index}\nQuestion: {match.question}\nAnswer: {match.answer}"
            for index, match in enumerate(matches, start=1)
        )
