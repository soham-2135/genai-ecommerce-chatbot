"""Application-facing FAQ service: ingest data, retrieve a match, return an answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from chromadb.api.types import EmbeddingFunction
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.faq.ingest import FAQIngestor, IngestionResult
from app.faq.llm import FAQResponseGenerationError, FAQResponseGenerator
from app.faq.retriever import FAQMatch, FAQRetriever
from app.shared.paths import CHROMA_DB_DIR, RESOURCES_DIR


@dataclass(frozen=True, slots=True)
class FAQAnswer:
    """A grounded FAQ response plus its source question."""

    answer: str
    matched_question: str | None
    confidence_distance: float | None
    found: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "matched_question": self.matched_question,
            "confidence_distance": self.confidence_distance,
            "found": self.found,
        }


class FAQService:
    """Coordinates FAQ ingestion and grounded question answering."""

    NO_ANSWER = (
        "I couldn't find an answer to that in our FAQ. "
        "Please contact customer support for help."
    )

    CSV_PATH = RESOURCES_DIR / "faq_data.csv"
    PERSIST_DIRECTORY = CHROMA_DB_DIR

    EMBEDDING_FUNCTION: EmbeddingFunction[Any] = (
        SentenceTransformerEmbeddingFunction(
            model_name="/opt/embedding-model"
        )
    )

    def __init__(self, collection_name: str = "faqs") -> None:
        self._ingestor = FAQIngestor(
            persist_directory=self.PERSIST_DIRECTORY,
            collection_name=collection_name,
            embedding_function=self.EMBEDDING_FUNCTION,
        )

        self._retriever = FAQRetriever(
            persist_directory=self.PERSIST_DIRECTORY,
            collection_name=collection_name,
            embedding_function=self.EMBEDDING_FUNCTION,
        )
        self._response_generator = FAQResponseGenerator()

    def ingest(self) -> IngestionResult:
        """Add FAQ rows to the collection; repeated calls are idempotent."""
        return self._ingestor.ingest(self.CSV_PATH)

    def answer(self, query: str) -> FAQAnswer:
        """Return the highest-ranked verified FAQ answer for *query*."""
        # Several semantically related FAQ records give the LLM enough context
        # to interpret short or vague user wording without inventing policy.
        matches = self._retriever.retrieve(query, limit=3)

        if not matches:
            return FAQAnswer(
                answer=self.NO_ANSWER,
                matched_question=None,
                confidence_distance=None,
                found=False,
            )

        match: FAQMatch = matches[0]
        try:
            answer = self._response_generator.generate(query, matches)
        except FAQResponseGenerationError:
            # The retrieved answer remains a trustworthy, useful response if
            # the external LLM service is unavailable or returns invalid output.
            answer = match.answer

        return FAQAnswer(
            answer=answer,
            matched_question=match.question,
            confidence_distance=match.distance,
            found=True,
        )
