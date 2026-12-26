"""SQLite storage for people, face templates and attendance.

Several templates per person are kept, each tagged with the model that made it, because
embeddings from different models are not comparable even when they have the same length.

Schema 3 never reuses a person's id (so a program still holding an old id can never record
it against somebody new), keeps an audit log without names, and counts changes to the face
gallery so a running camera notices them. Older databases are migrated on first open; a
version 1 database (one dlib encoding per person) is copied aside first.
"""
from __future__ import annotations

import csv
import logging
import os
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

log = logging.getLogger(__name__)

SCHEMA_VERSION = 3
MAX_NAME_LENGTH = 100
MAX_REASON_LENGTH = 200

_PEOPLE = """CREATE TABLE IF NOT EXISTS {table} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    consent_at TEXT
)"""


def _bumps_revision(trigger: str, event: str) -> str:
    return (f"CREATE TRIGGER IF NOT EXISTS {trigger} AFTER {event} BEGIN"
            " UPDATE meta SET value = value + 1 WHERE key = 'gallery_revision'; END")


_SCHEMA = (
    _PEOPLE.format(table="people"),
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
    # No foreign key: an entry outlives the person it is about. No names are stored.
    """CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        at TEXT NOT NULL,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        person_id INTEGER,
        detail TEXT
    )""",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL)",
    "INSERT OR IGNORE INTO meta VALUES ('gallery_revision', 0)",
    _bumps_revision("template_added", "INSERT ON templates"),
    _bumps_revision("template_removed", "DELETE ON templates"),
    _bumps_revision("person_removed", "DELETE ON people"),
    _bumps_revision("person_renamed", "UPDATE OF name ON people"),
)


class UnknownPerson(LookupError):
    """The person is not (or is no longer) in the database."""


def _owner_only(path: Path) -> None:
    """Face templates: nobody else on this machine."""
    try:
        os.chmod(path, 0o600)
    except OSError as exc:  # a mounted folder owned by someone else, say
        log.warning("Could not restrict %s to its owner: %s", path, exc)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _log(conn: sqlite3.Connection, actor: str, action: str, person_id: int | None = None,
         detail: str | None = None) -> None:
    conn.execute(
        "INSERT INTO audit_log(at, actor, action, person_id, detail) VALUES (?, ?, ?, ?, ?)",
        (_now(), actor, action, person_id, detail),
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
            conn.execute("PRAGMA foreign_keys = OFF")  # a table rebuild must not cascade
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Database was created by a newer version of this app.")
            columns = [row[1] for row in conn.execute("PRAGMA table_info(people)")]
            if version < SCHEMA_VERSION and "encoding" in columns:
                self._backup_v1(conn)
                self._migrate_v1(conn)
            else:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    # Read again under the lock: another process may have just migrated.
                    if conn.execute("PRAGMA user_version").fetchone()[0] == 2:
                        self._migrate_v2(conn)
                    for statement in _SCHEMA:
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
            conn.execute("PRAGMA journal_mode = WAL")
        finally:
            conn.close()
        _owner_only(self.path)

    def _migrate_v2(self, conn: sqlite3.Connection) -> None:
        """Rebuild ``people`` so that ids are never reused."""
        conn.execute(_PEOPLE.format(table="people_v3"))
        conn.execute("INSERT INTO people_v3(id, name, created_at, consent_at)"
                     " SELECT id, name, created_at, consent_at FROM people")
        conn.execute("DROP TABLE people")
        conn.execute("ALTER TABLE people_v3 RENAME TO people")
        if conn.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("The database has records that belong to nobody; not migrated.")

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
    def revision(self) -> int:
        """Goes up whenever stored faces or names change."""
        with self.connect() as conn:
            return conn.execute(
                "SELECT value FROM meta WHERE key = 'gallery_revision'").fetchone()[0]

    @staticmethod
    def _find(conn: sqlite3.Connection, name: str) -> tuple[int, str] | None:
        """(id, stored name). Exact first; otherwise the one name that differs only in case
        or spacing."""
        row = conn.execute("SELECT id, name FROM people WHERE name = ?", (name,)).fetchone()
        if row:
            return row
        wanted = " ".join(unicodedata.normalize("NFC", name).split()).casefold()
        close = [r for r in conn.execute("SELECT id, name FROM people")
                 if r[1].casefold() == wanted]
        return close[0] if len(close) == 1 else None

    def person_id(self, name: str) -> int | None:
        with self.connect() as conn:
            found = self._find(conn, name)
        return found[0] if found else None

    def _create(self, conn: sqlite3.Connection, name: str, consent: bool) -> int:
        clash = next((r[0] for r in conn.execute("SELECT name FROM people")
                      if r[0].casefold() == name.casefold()), None)
        if clash is not None:
            raise ValueError(f"{clash!r} is already enrolled.")
        now = _now()
        return conn.execute(
            "INSERT INTO people(name, created_at, consent_at) VALUES (?, ?, ?)",
            (name, now, now if consent else None),
        ).lastrowid

    def add_person(self, name: str, actor: str = "app") -> int:
        """Register someone without any face data; their attendance is marked by hand."""
        name = normalize_name(name)
        with self.connect() as conn:
            person_id = self._create(conn, name, consent=False)
            _log(conn, actor, "add", person_id)
        return int(person_id)

    def enroll(
        self,
        name: str,
        model: str,
        samples: Sequence[tuple[np.ndarray, float | None]],
        consent: bool = False,
        actor: str = "app",
    ) -> int:
        """Store face templates, creating the person if needed, in one transaction.

        A person who already has a template for ``model`` is an error; one without (added
        by hand, or enrolled with another model) gets these added.
        """
        name = normalize_name(name)
        if not samples:
            raise ValueError("At least one face sample is required.")
        now = _now()
        with self.connect() as conn:
            row = self._find(conn, name)  # "asha" adds a face to the record for "Asha"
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
                person_id = self._create(conn, name, consent)
            conn.executemany(
                "INSERT INTO templates(person_id, model, embedding, quality, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (person_id, model, np.asarray(vec, dtype=np.float32).tobytes(), quality, now)
                    for vec, quality in samples
                ],
            )
            _log(conn, actor, "enroll", person_id, f"{len(samples)} sample(s), {model}")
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

    def remove_face(self, name: str, actor: str = "app") -> bool:
        """Erase someone's face templates but keep their record, for marking by hand."""
        with self.connect() as conn:
            found = self._find(conn, name)
            if not found:
                return False
            conn.execute("DELETE FROM templates WHERE person_id = ?", (found[0],))
            conn.execute("UPDATE people SET consent_at = NULL WHERE id = ?", (found[0],))
            _log(conn, actor, "remove-face", found[0])
        self._scrub(found[1], face_only=True)
        return True

    def delete_person(self, name: str, actor: str = "app") -> bool:
        """Erase a person, their templates and attendance, including from the local copies."""
        with self.connect() as conn:
            found = self._find(conn, name)
            if not found:
                return False
            person_id, stored = found
            created = conn.execute(
                "SELECT created_at FROM people WHERE id = ?", (person_id,)).fetchone()[0]
            conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
            # Reasons typed by hand may say something personal. The time of creation is kept
            # so that restoring an older backup can erase this person again.
            conn.execute("UPDATE audit_log SET detail = NULL WHERE person_id = ?", (person_id,))
            _log(conn, actor, "delete", person_id, created)
        self._scrub(stored)
        return True

    def _scrub(self, name: str, face_only: bool = False) -> None:
        """Take someone out of the write-ahead log and the copies this app keeps."""
        conn = self._open()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
        for path in (self.v1_backup_path, self.before_restore_path):
            if not path.exists():
                continue
            copy = sqlite3.connect(path)
            try:
                copy.execute("PRAGMA secure_delete = ON")
                copy.execute("PRAGMA foreign_keys = ON")
                with copy:
                    # A version 1 copy keeps the face on the person's own row.
                    if face_only and path != self.v1_backup_path:
                        copy.execute("DELETE FROM templates WHERE person_id IN"
                                     " (SELECT id FROM people WHERE name = ?)", (name,))
                    else:
                        copy.execute("DELETE FROM attendance WHERE person_id IN"
                                     " (SELECT id FROM people WHERE name = ?)", (name,))
                        copy.execute("DELETE FROM people WHERE name = ?", (name,))
            finally:
                copy.close()

    # ---------------------------------------------------------------- attendance
    def mark_attendance(
        self,
        person_id: int,
        score: float | None = None,
        liveness: float | None = None,
        source: str = "camera",
        when: datetime | None = None,
    ) -> bool:
        """Record attendance once per person per day. Returns True if this call added it,
        and raises ``UnknownPerson`` if that person has been erased."""
        when = when or datetime.now()
        with self.connect() as conn:
            added = conn.execute(
                """INSERT OR IGNORE INTO attendance
                   (person_id, attended_at, attendance_date, score, liveness, source)
                   SELECT id, ?, ?, ?, ?, ? FROM people WHERE id = ?""",
                (when.isoformat(timespec="seconds"), when.date().isoformat(), score, liveness,
                 source, person_id),
            ).rowcount > 0
            if not added and not conn.execute(
                    "SELECT 1 FROM people WHERE id = ?", (person_id,)).fetchone():
                raise UnknownPerson(f"No person with id {person_id}.")
        return added

    def mark_by_hand(self, name: str, when: datetime | None = None, reason: str = "",
                     actor: str = "app") -> bool:
        """An operator says someone was there. Returns False if already recorded that day."""
        when = when or datetime.now()
        if when.date() > date.today():
            raise ValueError("Attendance cannot be marked for a day that has not come.")
        reason = self._reason(reason)
        with self.connect() as conn:
            found = self._find(conn, name)
            if not found:
                raise UnknownPerson(f"No person named {name!r}.")
            day = when.date().isoformat()
            added = conn.execute(
                "INSERT OR IGNORE INTO attendance"
                " (person_id, attended_at, attendance_date, source) VALUES (?, ?, ?, 'manual')",
                (found[0], when.isoformat(timespec="seconds"), day),
            ).rowcount > 0
            if added:
                _log(conn, actor, "mark", found[0], f"{day} {reason}".strip())
        return added

    def unmark(self, name: str, day: date, reason: str = "", actor: str = "app") -> bool:
        """Remove a wrong record. Returns False if there was none."""
        reason = self._reason(reason)
        with self.connect() as conn:
            found = self._find(conn, name)
            if not found:
                raise UnknownPerson(f"No person named {name!r}.")
            removed = conn.execute(
                "DELETE FROM attendance WHERE person_id = ? AND attendance_date = ?",
                (found[0], day.isoformat()),
            ).rowcount > 0
            if removed:
                _log(conn, actor, "unmark", found[0], f"{day.isoformat()} {reason}".strip())
        return removed

    @staticmethod
    def _reason(reason: str) -> str:
        reason = " ".join(reason.split())
        if len(reason) > MAX_REASON_LENGTH:
            raise ValueError(f"A reason is at most {MAX_REASON_LENGTH} characters.")
        return reason

    def purge_attendance(self, before: date, actor: str = "app") -> int:
        """Delete attendance older than ``before``, for a retention limit."""
        with self.connect() as conn:
            count = conn.execute("DELETE FROM attendance WHERE attendance_date < ?",
                                 (before.isoformat(),)).rowcount
            _log(conn, actor, "purge", detail=f"{count} record(s) before {before.isoformat()}")
        return count

    def log(self, actor: str, action: str, detail: str | None = None,
            person_id: int | None = None) -> None:
        with self.connect() as conn:
            _log(conn, actor, action, person_id, detail)

    def log_entries(self, limit: int = 100) -> list[dict]:
        """Newest first. ``name`` is None for someone since erased."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT l.at, l.actor, l.action, l.person_id, p.name, l.detail
                   FROM audit_log l LEFT JOIN people p ON p.id = l.person_id
                   ORDER BY l.id DESC LIMIT ?""", (int(limit),)).fetchall()
        keys = ("at", "actor", "action", "person_id", "name", "detail")
        entries = [dict(zip(keys, row)) for row in rows]
        for entry in entries:
            if entry["action"] == "delete":
                entry["detail"] = None  # kept for restoring, of no interest to a reader
        return entries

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

    def export_csv(self, destination: Path, actor: str = "app") -> int:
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
        self.log(actor, "export", f"{len(rows)} record(s)")
        return len(rows)

    # ---------------------------------------------------------------- backups
    @property
    def before_restore_path(self) -> Path:
        return self.path.with_name(self.path.name + ".before-restore")

    def _copy_to(self, destination: Path) -> None:
        """A consistent copy, even while another program is writing."""
        source, target = self._open(), sqlite3.connect(destination)
        try:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError(f"The copy at {destination} is damaged.")
        finally:
            target.close()
            source.close()
        _owner_only(destination)

    def backup(self, destination: Path, actor: str = "app") -> Path:
        destination = Path(destination).expanduser().resolve()
        if destination.exists():
            raise ValueError(f"{destination} already exists.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.log(actor, "backup")
        self._copy_to(destination)
        return destination

    def restore(self, source: Path, actor: str = "app") -> dict:
        """Replace the database with a backup. People erased or whose face was removed
        since the backup was made stay that way."""
        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"No backup at {source}.")
        incoming = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        try:
            try:
                sound = incoming.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                version = incoming.execute("PRAGMA user_version").fetchone()[0]
            except sqlite3.DatabaseError:
                sound, version = False, 0
            if not sound or not 2 <= version <= SCHEMA_VERSION:
                raise ValueError(f"{source} is not a usable backup of this app.")
            with self.connect() as conn:
                log = conn.execute("SELECT at, actor, action, person_id, detail FROM audit_log"
                                   " ORDER BY id").fetchall()
                last_id = conn.execute(
                    "SELECT seq FROM sqlite_sequence WHERE name = 'people'").fetchone()
                revision = conn.execute(
                    "SELECT value FROM meta WHERE key = 'gallery_revision'").fetchone()[0]
                faceless = conn.execute(
                    "SELECT id, created_at FROM people p WHERE NOT EXISTS"
                    " (SELECT 1 FROM templates WHERE person_id = p.id)").fetchall()
            self._copy_to(self.before_restore_path)
            target = self._open()
            try:
                incoming.backup(target)
            finally:
                target.close()
        finally:
            incoming.close()
        self._prepare()  # an older backup gets the current schema

        removed_faces = {r[3] for r in log if r[2] == "remove-face"}
        erased = 0
        with self.connect() as conn:
            for _, _, action, person_id, created in log:
                if action == "delete":  # matching the creation time too, in case the backup
                    erased += conn.execute(  # came from another installation
                        "DELETE FROM people WHERE id = ? AND created_at = ?",
                        (person_id, created)).rowcount
            for person_id, created in faceless:
                if person_id in removed_faces:
                    conn.execute("DELETE FROM templates WHERE person_id IN (SELECT id FROM"
                                 " people WHERE id = ? AND created_at = ?)", (person_id, created))
            conn.execute("DELETE FROM audit_log")
            conn.executemany("INSERT INTO audit_log(at, actor, action, person_id, detail)"
                             " VALUES (?, ?, ?, ?, ?)", log)
            if last_id:  # ids handed out since the backup stay used
                if not conn.execute("UPDATE sqlite_sequence SET seq = MAX(seq, ?)"
                                    " WHERE name = 'people'", last_id).rowcount:
                    conn.execute("INSERT INTO sqlite_sequence VALUES ('people', ?)", last_id)
            conn.execute("UPDATE meta SET value = MAX(value, ?) + 1"
                         " WHERE key = 'gallery_revision'", (revision,))
            _log(conn, actor, "restore", detail=source.name)
        return {"erased_again": erased, "previous": self.before_restore_path}
