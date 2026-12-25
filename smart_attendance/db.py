"""SQLite storage for people, face templates and attendance.

Schema version 2 keeps several templates per person and records which model made each
one, because embeddings from different models are not comparable even when they have
the same length. A version 1 database (one dlib encoding per person) is backed up and
migrated in place on first open.
"""
from __future__ import annotations

import csv
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

SCHEMA_VERSION = 2
MAX_NAME_LENGTH = 100

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        created_at TEXT NOT NULL,
        consent_at TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS templates (
        id INTEGER PRIMARY KEY,
        person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        embedding BLOB NOT NULL,
        quality REAL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY,
        person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
        attended_at TEXT NOT NULL,
        attendance_date TEXT NOT NULL,
        score REAL,
        liveness REAL,
        source TEXT NOT NULL DEFAULT 'camera',
        UNIQUE(person_id, attendance_date)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date)",
    "CREATE INDEX IF NOT EXISTS idx_templates_model ON templates(model, person_id)",
)


def normalize_name(name: str) -> str:
    """Collapse whitespace and reject empty, over-long or control-character names."""
    cleaned = " ".join(unicodedata.normalize("NFC", name).split())
    if not cleaned:
        raise ValueError("Name cannot be empty.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise ValueError(f"Name is longer than {MAX_NAME_LENGTH} characters.")
    if any(unicodedata.category(ch).startswith("C") for ch in cleaned):
        raise ValueError("Name contains control or invisible characters.")
    return cleaned


def csv_safe(value: object) -> object:
    """Stop spreadsheet programs from evaluating a cell that starts like a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@dataclass(frozen=True)
class GalleryEntry:
    person_id: int
    name: str
    embedding: np.ndarray


class Database:
    def __init__(self, path: Path, read_only: bool = False):
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            if not self.path.exists():
                raise RuntimeError(f"No attendance database at {self.path}. Enroll someone first.")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._prepare()

    # ---------------------------------------------------------------- connection
    def _open(self) -> sqlite3.Connection:
        if self.read_only:
            conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._open()
        try:
            with conn:  # commits on success, rolls back on error
                yield conn
        finally:
            conn.close()

    # ---------------------------------------------------------------- schema
    def _prepare(self) -> None:
        conn = sqlite3.connect(self.path)
        conn.isolation_level = None  # explicit transactions so DDL is atomic
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Database was created by a newer version of this app.")
            columns = [row[1] for row in conn.execute("PRAGMA table_info(people)")]
            if version < SCHEMA_VERSION and "encoding" in columns:
                self._backup_v1(conn)
                self._migrate_v1(conn)
            else:
                conn.execute("BEGIN IMMEDIATE")
                for statement in _SCHEMA:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                conn.execute("COMMIT")
            conn.execute("PRAGMA journal_mode = WAL")
        finally:
            conn.close()

    @property
    def v1_backup_path(self) -> Path:
        return self.path.with_name(self.path.name + ".v1.bak")

    def _backup_v1(self, conn: sqlite3.Connection) -> None:
        if self.v1_backup_path.exists():
            return
        backup = sqlite3.connect(self.v1_backup_path)
        try:
            conn.backup(backup)
        finally:
            backup.close()

    def _migrate_v1(self, conn: sqlite3.Connection) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("ALTER TABLE attendance RENAME TO attendance_v1")
            conn.execute("ALTER TABLE people RENAME TO people_v1")
            for statement in _SCHEMA:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO people(id, name, created_at) "
                "SELECT id, name, created_at FROM people_v1"
            )
            for person_id, blob, created in conn.execute(
                "SELECT id, encoding, created_at FROM people_v1"
            ).fetchall():
                vector = np.frombuffer(blob, dtype=np.float64)
                if vector.shape != (128,):
                    continue
                conn.execute(
                    "INSERT INTO templates(person_id, model, embedding, created_at)"
                    " VALUES (?, 'dlib', ?, ?)",
                    (person_id, vector.astype(np.float32).tobytes(), created),
                )
            conn.execute(
                "INSERT INTO attendance(id, person_id, attended_at, attendance_date)"
                " SELECT id, person_id, attended_at, attendance_date FROM attendance_v1"
            )
            conn.execute("DROP TABLE attendance_v1")
            conn.execute("DROP TABLE people_v1")
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    # ---------------------------------------------------------------- people
    def person_id(self, name: str) -> int | None:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
        return row[0] if row else None

    def enroll(
        self,
        name: str,
        model: str,
        samples: Sequence[tuple[np.ndarray, float | None]],
        consent: bool = False,
    ) -> int:
        """Create a person and their templates in one transaction.

        An existing person with no template for ``model`` gets one added (re-enrolling
        after switching models); otherwise a duplicate name is an error.
        """
        name = normalize_name(name)
        if not samples:
            raise ValueError("At least one face sample is required.")
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
            if row:
                has_model = conn.execute(
                    "SELECT 1 FROM templates WHERE person_id = ? AND model = ?", (row[0], model)
                ).fetchone()
                if has_model:
                    raise ValueError(f"{name!r} is already enrolled.")
                person_id = row[0]
                if consent:
                    conn.execute(
                        "UPDATE people SET consent_at = ? WHERE id = ?", (now, person_id)
                    )
            else:
                person_id = conn.execute(
                    "INSERT INTO people(name, created_at, consent_at) VALUES (?, ?, ?)",
                    (name, now, now if consent else None),
                ).lastrowid
            conn.executemany(
                "INSERT INTO templates(person_id, model, embedding, quality, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (person_id, model, np.asarray(vec, dtype=np.float32).tobytes(), quality, now)
                    for vec, quality in samples
                ],
            )
        return int(person_id)

    def people(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT p.id, p.name, p.created_at, p.consent_at,
                          GROUP_CONCAT(DISTINCT t.model)
                   FROM people p LEFT JOIN templates t ON t.person_id = p.id
                   GROUP BY p.id ORDER BY p.name"""
            ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "created_at": r[2],
                "consent_at": r[3],
                "models": sorted(r[4].split(",")) if r[4] else [],
            }
            for r in rows
        ]

    def gallery(self, model: str) -> list[GalleryEntry]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT p.id, p.name, t.embedding FROM templates t
                   JOIN people p ON p.id = t.person_id
                   WHERE t.model = ? ORDER BY p.id, t.id""",
                (model,),
            ).fetchall()
        return [GalleryEntry(r[0], r[1], np.frombuffer(r[2], dtype=np.float32)) for r in rows]

    def delete_person(self, name: str) -> bool:
        """Erase a person, their templates and attendance, including from the v1 backup."""
        candidates = [name]
        try:
            candidates.append(normalize_name(name))  # "Jane   Doe" finds "Jane Doe"
        except ValueError:
            pass
        for name in candidates:
            with self.connect() as conn:
                if conn.execute("DELETE FROM people WHERE name = ?", (name,)).rowcount:
                    break
        else:
            return False
        conn = self._open()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
        if self.v1_backup_path.exists():
            backup = sqlite3.connect(self.v1_backup_path)
            try:
                backup.execute("PRAGMA secure_delete = ON")
                with backup:
                    backup.execute(
                        "DELETE FROM attendance WHERE person_id IN"
                        " (SELECT id FROM people WHERE name = ?)",
                        (name,),
                    )
                    backup.execute("DELETE FROM people WHERE name = ?", (name,))
            finally:
                backup.close()
        return True

    # ---------------------------------------------------------------- attendance
    def mark_attendance(
        self,
        person_id: int,
        score: float | None = None,
        liveness: float | None = None,
        source: str = "camera",
        when: datetime | None = None,
    ) -> bool:
        """Record attendance once per person per day. Returns True if this call added it."""
        when = when or datetime.now()
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT OR IGNORE INTO attendance
                   (person_id, attended_at, attendance_date, score, liveness, source)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    person_id,
                    when.isoformat(timespec="seconds"),
                    when.date().isoformat(),
                    score,
                    liveness,
                    source,
                ),
            )
            return cursor.rowcount > 0

    def attendance(
        self,
        start: date | str | None = None,
        end: date | str | None = None,
        name: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        clauses, params = [], []
        if start:
            clauses.append("a.attendance_date >= ?")
            params.append(str(start))
        if end:
            clauses.append("a.attendance_date <= ?")
            params.append(str(end))
        if name:
            clauses.append("p.name = ?")
            params.append(name)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order, tail = "a.attended_at", ""
        if limit is not None:  # keep the newest records, not the oldest
            order, tail = "a.attended_at DESC", "LIMIT ?"
            params.append(int(limit))
        with self.connect() as conn:
            rows = conn.execute(
                f"""SELECT p.name, a.attended_at, a.attendance_date, a.score, a.liveness, a.source
                    FROM attendance a JOIN people p ON p.id = a.person_id
                    {where} ORDER BY {order} {tail}""",
                params,
            ).fetchall()
        keys = ("name", "attended_at", "attendance_date", "score", "liveness", "source")
        records = [dict(zip(keys, row)) for row in rows]
        return records if limit is None else records[::-1]  # always oldest first

    def export_csv(self, destination: Path) -> int:
        rows = self.attendance()
        destination = Path(destination).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "attended_at", "attendance_date"])
            for row in rows:
                writer.writerow(
                    [csv_safe(row["name"]), row["attended_at"], row["attendance_date"]]
                )
        return len(rows)
