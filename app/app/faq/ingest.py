"""Idempotent ingestion of FAQ records into a persistent Chroma collection."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.api.types import EmbeddingFunction

logger = logging.getLogger(__name__)


class FAQIngestionError(Exception):
    """Base exception for FAQ ingestion failures."""


class FAQCSVValidationError(FAQIngestionError):
    """Raised when an FAQ CSV file does not match the expected schema."""


class FAQCollectionError(FAQIngestionError):
    """Raised when the Chroma collection cannot be initialized or written."""


@dataclass(frozen=True, slots=True)
class FAQRecord:
    """A validated FAQ row prepared for vector storage."""

    question: str
    answer: str

    @property
    def document(self) -> str:
        return f"Question: {self.question}\n\nAnswer: {self.answer}"

    @property
    def document_id(self) -> str:
        """Return a stable ID so re-running ingestion never creates duplicates."""
        content = f"{self.question.strip()}\x1f{self.answer.strip()}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """A summary of one ingestion run."""

    source: Path
    rows_read: int
    records_added: int
    records_skipped: int
    collection_name: str


class FAQIngestor:
    """Loads, validates, and idempotently persists FAQ documents in Chroma."""

    REQUIRED_COLUMNS = frozenset({"question", "answer"})

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "faqs",
        *,
        embedding_function: EmbeddingFunction[Any] | None = None,
        batch_size: int = 100,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._embedding_function = embedding_function
        self._batch_size = batch_size

    def ingest(self, csv_path: Path) -> IngestionResult:
        """Ingest valid FAQ records from *csv_path*, skipping existing records."""
        source = Path(csv_path)
        records = self._load_records(source)
        collection = self._get_collection()

        added = 0
        unique_records = self._deduplicate(records)
        skipped = len(records) - len(unique_records)
        for batch in self._batches(unique_records):
            new_records = self._records_missing_from(collection, batch)
            skipped += len(batch) - len(new_records)
            if not new_records:
                continue

            try:
                # Chroma invokes the collection's embedding function for documents.
                collection.add(
                    ids=[record.document_id for record in new_records],
                    documents=[record.document for record in new_records],
                    metadatas=[{"question": record.question} for record in new_records],
                )
            except Exception as exc:  # Chroma exposes several version-specific errors.
                raise FAQCollectionError("Failed to store FAQ documents in Chroma") from exc
            added += len(new_records)

        result = IngestionResult(
            source=source,
            rows_read=len(records),
            records_added=added,
            records_skipped=skipped,
            collection_name=self._collection_name,
        )
        logger.info(
            "FAQ ingestion complete: source=%s collection=%s read=%d added=%d skipped=%d",
            result.source,
            result.collection_name,
            result.rows_read,
            result.records_added,
            result.records_skipped,
        )
        return result

    def _load_records(self, csv_path: Path) -> list[FAQRecord]:
        if not csv_path.is_file():
            raise FAQCSVValidationError(f"FAQ CSV file does not exist: {csv_path}")

        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                self._validate_columns(reader.fieldnames, csv_path)
                records = [self._to_record(row, row_number) for row_number, row in enumerate(reader, start=2)]
        except OSError as exc:
            raise FAQCSVValidationError(f"Unable to read FAQ CSV file: {csv_path}") from exc

        if not records:
            raise FAQCSVValidationError(f"FAQ CSV file contains no FAQ records: {csv_path}")
        return records

    def _get_collection(self) -> Collection:
        try:
            self._persist_directory.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self._persist_directory))
            return client.get_or_create_collection(
                name=self._collection_name,
                embedding_function=self._embedding_function,
                metadata={"description": "Frequently asked questions"},
            )
        except Exception as exc:  # Chroma errors vary by installed version.
            raise FAQCollectionError(
                f"Unable to open FAQ collection '{self._collection_name}'"
            ) from exc

    @classmethod
    def _validate_columns(cls, fieldnames: Sequence[str] | None, csv_path: Path) -> None:
        columns = {name.strip().lower() for name in fieldnames or [] if name}
        missing = cls.REQUIRED_COLUMNS - columns
        if missing:
            raise FAQCSVValidationError(
                f"FAQ CSV file {csv_path} is missing required columns: {', '.join(sorted(missing))}"
            )

    @staticmethod
    def _to_record(row: dict[str, str | None], row_number: int) -> FAQRecord:
        normalized = {(key or "").strip().lower(): (value or "").strip() for key, value in row.items()}
        question = normalized.get("question", "")
        answer = normalized.get("answer", "")
        if not question or not answer:
            raise FAQCSVValidationError(
                f"FAQ CSV row {row_number} requires non-empty question and answer values"
            )
        return FAQRecord(question=question, answer=answer)

    @staticmethod
    def _records_missing_from(collection: Collection, records: Sequence[FAQRecord]) -> list[FAQRecord]:
        ids = [record.document_id for record in records]
        try:
            existing = collection.get(ids=ids, include=[])
        except Exception as exc:
            raise FAQCollectionError("Failed to check existing FAQ documents") from exc
        existing_ids = set(existing["ids"])
        return [record for record in records if record.document_id not in existing_ids]

    def _batches(self, records: Sequence[FAQRecord]) -> Iterable[Sequence[FAQRecord]]:
        for start in range(0, len(records), self._batch_size):
            yield records[start : start + self._batch_size]

    @staticmethod
    def _deduplicate(records: Sequence[FAQRecord]) -> list[FAQRecord]:
        """Preserve source order while removing duplicate question/answer pairs."""
        seen_ids: set[str] = set()
        unique_records: list[FAQRecord] = []
        for record in records:
            if record.document_id in seen_ids:
                continue
            seen_ids.add(record.document_id)
            unique_records.append(record)
        return unique_records
