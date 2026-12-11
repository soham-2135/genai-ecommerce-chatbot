"""Read-only semantic retrieval for the persisted FAQ Chroma collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.api.types import EmbeddingFunction


class FAQRetrievalError(Exception):
    """Raised when an FAQ collection cannot be queried."""


@dataclass(frozen=True, slots=True)
class FAQMatch:
    """One FAQ result returned from semantic search."""

    question: str
    answer: str
    document_id: str
    distance: float | None = None


class FAQRetriever:
    """Retrieves the most relevant FAQ records from a persistent collection."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "faqs",
        *,
        embedding_function: EmbeddingFunction[Any] | None = None,
    ) -> None:
        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._embedding_function = embedding_function

    def retrieve(self, query: str, *, limit: int = 3) -> list[FAQMatch]:
        """Return up to *limit* FAQ matches, ordered by relevance."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("FAQ query must not be empty")
        if limit < 1:
            raise ValueError("limit must be at least 1")

        collection = self._get_collection()
        try:
            collection_size = collection.count()
        except Exception as exc:
            raise FAQRetrievalError("Failed to inspect FAQ collection") from exc
        if collection_size == 0:
            return []
        try:
            result = collection.query(
                query_texts=[normalized_query],
                n_results=min(limit, collection_size),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise FAQRetrievalError("Failed to query FAQ collection") from exc
        return self._to_matches(result)

    def _get_collection(self) -> Collection:
        try:
            client = chromadb.PersistentClient(path=str(self._persist_directory))
            return client.get_collection(
                name=self._collection_name,
                embedding_function=self._embedding_function,
            )
        except Exception as exc:
            raise FAQRetrievalError(
                f"Unable to open FAQ collection '{self._collection_name}'"
            ) from exc

    @staticmethod
    def _to_matches(result: dict[str, Any]) -> list[FAQMatch]:
        ids = (result.get("ids") or [[]])[0] or []
        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []

        matches: list[FAQMatch] = []
        for index, document_id in enumerate(ids):
            metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            document = documents[index] if index < len(documents) else ""
            question = str(metadata.get("question", "")).strip()
            answer = FAQRetriever._answer_from_document(document)
            if question and answer:
                distance = distances[index] if index < len(distances) else None
                matches.append(
                    FAQMatch(question=question, answer=answer, document_id=document_id, distance=distance)
                )
        return matches

    @staticmethod
    def _answer_from_document(document: str) -> str:
        """Extract the answer from the document format created by ``FAQRecord``."""
        marker = "\n\nAnswer:"
        if marker not in document:
            return ""
        return document.split(marker, maxsplit=1)[1].strip()
