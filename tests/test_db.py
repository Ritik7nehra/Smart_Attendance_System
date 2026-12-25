import csv
import sqlite3
from datetime import datetime

import numpy as np
import pytest

from smart_attendance.db import Database, csv_safe, normalize_name

from .conftest import enroll


def make_v1(path):
    """The exact schema of the original single-file app."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                                encoding BLOB NOT NULL, created_at TEXT NOT NULL);
           CREATE TABLE attendance (id INTEGER PRIMARY KEY,
                person_id INTEGER NOT NULL REFERENCES people(id), attended_at TEXT NOT NULL,
                attendance_date TEXT NOT NULL, UNIQUE(person_id, attendance_date));"""
    )
    vector = np.linspace(-0.2, 0.2, 128)
    conn.execute("INSERT INTO people VALUES (1, 'Jane Doe', ?, '2026-01-05T08:00:00')",
                 (vector.astype(np.float64).tobytes(),))
    conn.execute("INSERT INTO attendance VALUES (1, 1, '2026-01-06T08:55:00', '2026-01-06')")
    conn.commit()
    conn.close()
    return vector


def test_migrates_the_original_database_without_losing_anything(settings):
    vector = make_v1(settings.db_path)
    db = Database(settings.db_path)
    assert [p["name"] for p in db.people()] == ["Jane Doe"]
    assert db.people()[0]["models"] == ["dlib"]
    (entry,) = db.gallery("dlib")
    np.testing.assert_allclose(entry.embedding, vector, atol=1e-6)
    assert db.attendance()[0]["attended_at"] == "2026-01-06T08:55:00"
    assert db.v1_backup_path.exists()
    assert db.gallery("sface") == []  # old vectors are never compared with a new model
    Database(settings.db_path)  # opening again is a no-op
    assert len(db.attendance()) == 1


def test_migrated_person_can_add_a_new_model(settings):
    make_v1(settings.db_path)
    db = Database(settings.db_path)
    db.enroll("Jane Doe", "sface", [(np.ones(128), 1.0)])
    assert db.people()[0]["models"] == ["dlib", "sface"]


def test_attendance_is_once_per_day(db):
    person = enroll(db, "asha")
    morning, evening = datetime(2026, 3, 2, 8, 0), datetime(2026, 3, 2, 17, 0)
    assert db.mark_attendance(person, when=morning)
    assert not db.mark_attendance(person, when=evening)
    assert db.mark_attendance(person, when=datetime(2026, 3, 3, 8, 0))
    assert [r["attendance_date"] for r in db.attendance()] == ["2026-03-02", "2026-03-03"]


def test_duplicate_enrollment_is_rejected(db):
    enroll(db, "asha")
    with pytest.raises(ValueError, match="already enrolled"):
        enroll(db, "asha")


def test_delete_erases_everything_including_the_backup(settings):
    make_v1(settings.db_path)
    db = Database(settings.db_path)
    assert db.delete_person("Jane Doe")
    assert not db.delete_person("Jane Doe")
    assert db.people() == [] and db.attendance() == [] and db.gallery("dlib") == []
    backup = sqlite3.connect(db.v1_backup_path)
    assert backup.execute("SELECT COUNT(*) FROM people").fetchone()[0] == 0
    backup.close()


def test_delete_tolerates_extra_spaces(db):
    enroll(db, "asha", name="Asha Rao")
    assert db.delete_person("  Asha   Rao ")
    assert db.people() == []


def test_read_only_connection_cannot_write(db):
    enroll(db, "asha")
    reader = Database(db.path, read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        reader.mark_attendance(1)


@pytest.mark.parametrize("bad", ["", "   ", "a" * 101, "bad\x00name", "zero\u200bwidth"])
def test_rejects_bad_names(bad):
    with pytest.raises(ValueError):
        normalize_name(bad)


def test_name_whitespace_is_collapsed():
    assert normalize_name("  Jane \t  Doe ") == "Jane Doe"


def test_export_neutralises_spreadsheet_formulas(db, tmp_path):
    person = enroll(db, "asha", name="=HYPERLINK(1)")
    db.mark_attendance(person)
    assert db.export_csv(tmp_path / "out" / "a.csv") == 1
    rows = list(csv.reader((tmp_path / "out" / "a.csv").open()))
    assert rows[0] == ["name", "attended_at", "attendance_date"]
    assert rows[1][0] == "'=HYPERLINK(1)"
    assert csv_safe("Jane") == "Jane"


def test_a_limit_keeps_the_newest_records(db):
    person = db.enroll("Asha", "test", [(np.ones(4, np.float32), 1.0)], consent=True)
    for day in (1, 2, 3):
        db.mark_attendance(person, when=datetime(2026, 3, day, 9, 0))
    assert [r["attendance_date"] for r in db.attendance(limit=2)] == ["2026-03-02", "2026-03-03"]
