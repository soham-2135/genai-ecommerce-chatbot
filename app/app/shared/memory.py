import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime
from typing import Optional

from app.shared.paths import DATABASE_PATH

logger = logging.getLogger(__name__)

db_path = DATABASE_PATH


# ── Chat History ──────────────────────────────────────────────────────────────

def save_chat_history(
    session_id: str,
    user_message: str,
    assistant_message: str,
    memory_note: str | None = None
) -> bool:

    sql = """
        INSERT INTO Chat_History (
            session_id,
            user_message,
            assistant_message,
            memory_note,
            timestamp
        )
        VALUES (?, ?, ?, ?, ?)
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                sql,
                (
                    session_id,
                    user_message,
                    assistant_message,
                    memory_note,
                    datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                )
            )
            conn.commit()

        return True

    except sqlite3.Error as e:
        logger.error(
            "save_chat_history failed for session %s: %s",
            session_id,
            e
        )
        return False


def get_sliding_window(
    session_id: str,
    limit: int = 10
) -> list[dict]:

    sql = """
        SELECT user_message, assistant_message, memory_note
        FROM (
            SELECT chat_id, user_message, assistant_message, memory_note
            FROM Chat_History
            WHERE session_id = ?
            ORDER BY chat_id DESC
            LIMIT ?
        )
        ORDER BY chat_id ASC
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute(
                sql,
                (session_id, limit)
            ).fetchall()

        history = []

        for row in rows:

            memory_data = []

            if row["memory_note"]:
                try:
                    memory_data = json.loads(row["memory_note"])
                except Exception:
                    memory_data = row["memory_note"]

            turn = {"user": row["user_message"], "memory": memory_data}
            if not memory_data:
                turn["assistant"] = row["assistant_message"][:1500]
            history.append(turn)

        return history

    except sqlite3.Error as e:
        logger.error(
            "get_sliding_window failed for session %s: %s",
            session_id,
            e
        )
        return []


# ── Conversation State ────────────────────────────────────────────────────────

def get_conversation_state(session_id: str) -> Optional[str]:

    sql = """
        SELECT conversation_state
        FROM Conversation_State
        WHERE session_id = ?
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(sql, (session_id,)).fetchone()

        return row[0] if row else None

    except sqlite3.Error as e:
        logger.error(
            "get_conversation_state failed for session %s: %s",
            session_id,
            e
        )
        return None


def update_conversation_state(
    session_id: str,
    conversation_state: str
) -> bool:

    sql = """
        INSERT INTO Conversation_State (
            session_id,
            conversation_state,
            updated_at
        )
        VALUES (?, ?, ?)
        ON CONFLICT(session_id)
        DO UPDATE SET
            conversation_state = excluded.conversation_state,
            updated_at = excluded.updated_at
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                sql,
                (
                    session_id,
                    conversation_state,
                    datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                )
            )
            conn.commit()

        return True

    except sqlite3.Error as e:
        logger.error(
            "update_conversation_state failed for session %s: %s",
            session_id,
            e
        )
        return False


# ── Conversation Summary ──────────────────────────────────────────────────────

def get_conversation_summary(session_id: str) -> Optional[str]:

    sql = """
        SELECT conversation_summary
        FROM Conversation_Summary
        WHERE session_id = ?
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute(sql, (session_id,)).fetchone()

        return row[0] if row else None

    except sqlite3.Error as e:
        logger.error(
            "get_conversation_summary failed for session %s: %s",
            session_id,
            e
        )
        return None


def update_conversation_summary(
    session_id: str,
    conversation_summary: str
) -> bool:

    sql = """
        INSERT INTO Conversation_Summary (
            session_id,
            conversation_summary,
            updated_at
        )
        VALUES (?, ?, ?)
        ON CONFLICT(session_id)
        DO UPDATE SET
            conversation_summary = excluded.conversation_summary,
            updated_at = excluded.updated_at
    """

    try:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.execute(
                sql,
                (
                    session_id,
                    conversation_summary,
                    datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                )
            )
            conn.commit()

        return True

    except sqlite3.Error as e:
        logger.error(
            "update_conversation_summary failed for session %s: %s",
            session_id,
            e
        )
        return False
