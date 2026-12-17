"""Example SQL database: saves each story and the reader's 👍/👎 on replies.

One code path for two databases, through SQLAlchemy:

- **SQLite** (default): a file at `data/pal.db` next to the app. Nothing leaves your computer.
- **Postgres** (or any SQL database SQLAlchemy supports): set `DATABASE_URL`, for example a free
  Neon or Supabase database, so stories survive restarts of the Hugging Face Space.
  `DATABASE_URL=postgresql+psycopg://user:password@host/dbname`

Set `DATABASE_URL=off` to save nothing.

The 👍/👎 votes are what the train-test-improve loop needs: export them with
`python db.py export feedback.jsonl` and use the liked replies as extra training examples.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (Column, DateTime, ForeignKey, Integer, MetaData, String, Table, Text, create_engine,
                        func, insert, select, update)

import config

metadata = MetaData()

stories = Table(
    "stories", metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("format", String(32), nullable=False),
    Column("main_character", String(120), nullable=False, default=""),
    Column("tone", String(64), nullable=False, default=""),
    Column("rating", String(32), nullable=False, default=""),
    Column("parts", Integer, nullable=False, default=0),
    Column("data", Text, nullable=False),  # the whole Story as JSON
)

feedback = Table(
    "feedback", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("story_id", String(36), ForeignKey("stories.id"), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("kind", String(16), nullable=False),  # "story" or "text"
    Column("reply", Text, nullable=False),  # the reply that was rated
    Column("vote", Integer, nullable=False),  # +1 or -1
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def new_story_id() -> str:
    return str(uuid.uuid4())


class StoryDB:
    def __init__(self, url: str | None = None):
        url = url if url is not None else config.DATABASE_URL
        self.enabled = url.lower() not in ("off", "none", "0", "false", "no")
        self.url = url
        self.engine = None
        if self.enabled:
            if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
                Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(url, pool_pre_ping=True, future=True)
            metadata.create_all(self.engine)

    @property
    def label(self) -> str:
        """Where stories are kept, without any password from the URL."""
        if not self.enabled:
            return "off"
        return self.engine.url.render_as_string(hide_password=True)

    def save_story(self, story_id: str, story, tone: str = "", rating: str = "") -> None:
        if not self.enabled:
            return
        data = json.dumps(dataclasses.asdict(story), ensure_ascii=False)
        parts = len(story.passages) + sum(len(turns) for turns in story.chats.values())
        values = dict(updated_at=_now(), format=story.format, main_character=story.main_character or "",
                      tone=tone, rating=rating, parts=parts, data=data)
        with self.engine.begin() as conn:
            done = conn.execute(update(stories).where(stories.c.id == story_id).values(**values))
            if done.rowcount == 0:
                conn.execute(insert(stories).values(id=story_id, created_at=_now(), **values))

    def add_feedback(self, story_id: str, kind: str, reply: str, vote: int) -> None:
        if not self.enabled:
            return
        with self.engine.begin() as conn:
            conn.execute(insert(feedback).values(story_id=story_id, created_at=_now(), kind=kind,
                                                 reply=reply, vote=1 if vote > 0 else -1))

    def recent_stories(self, limit: int = 10) -> list[dict]:
        if not self.enabled:
            return []
        with self.engine.connect() as conn:
            rows = conn.execute(select(stories.c.id, stories.c.updated_at, stories.c.format,
                                       stories.c.main_character, stories.c.parts)
                                .order_by(stories.c.updated_at.desc()).limit(limit))
            return [dict(r._mapping) for r in rows]

    def feedback_counts(self) -> dict[str, int]:
        if not self.enabled:
            return {"up": 0, "down": 0}
        with self.engine.connect() as conn:
            rows = dict(conn.execute(select(feedback.c.vote, func.count()).group_by(feedback.c.vote)).all())
        return {"up": rows.get(1, 0), "down": rows.get(-1, 0)}

    def export_feedback(self, path: str) -> int:
        """Write every rated reply as one JSON line: kind, vote, reply, and the story's setup fields."""
        if not self.enabled:
            return 0
        query = (select(feedback.c.kind, feedback.c.vote, feedback.c.reply, feedback.c.created_at,
                        stories.c.format, stories.c.tone, stories.c.rating)
                 .join(stories, stories.c.id == feedback.c.story_id).order_by(feedback.c.id))
        n = 0
        with self.engine.connect() as conn, open(path, "w", encoding="utf-8") as out:
            for row in conn.execute(query):
                item = dict(row._mapping)
                item["created_at"] = item["created_at"].isoformat()
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
        return n


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        db = StoryDB()
        print(f"Wrote {db.export_feedback(sys.argv[2])} rated replies from {db.label} to {sys.argv[2]}")
    else:
        print("Usage: python db.py export feedback.jsonl")
