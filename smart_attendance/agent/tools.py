"""The questions an assistant may ask about attendance. Nothing here can change the data.

The database is opened read-only, and face templates are never returned.
A "school day" is any date on which at least one person was recorded. Someone counts
as absent on a school day only from the date they were enrolled.
"""
from __future__ import annotations

import json
from datetime import date

from ..config import Settings
from ..db import Database

MAX_ROWS = 500


def _day(value: str | None, default: date) -> date:
    if value in (None, ""):
        return default
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise ValueError(f"Dates use YYYY-MM-DD, got {value!r}") from None


class AttendanceTools:
    def __init__(self, settings: Settings, today: date | None = None):
        self.settings = settings
        self._today = today

    @property
    def today(self) -> date:
        return self._today or date.today()

    def _db(self) -> Database:
        return Database(self.settings.db_path, read_only=True)

    def _enrolled(self, db: Database) -> dict[str, str]:
        """name -> enrollment date."""
        return {p["name"]: p["created_at"][:10] for p in db.people()}

    def _range(self, db: Database, start: str | None, end: str | None):
        last = _day(end, self.today)
        first = _day(start, date.fromordinal(last.toordinal() - 29))
        if first > last:
            raise ValueError("start must not be after end")
        rows = db.attendance(first, last)
        return first, last, rows, sorted({r["attendance_date"] for r in rows})

    # ---------------------------------------------------------------- tools
    def list_people(self) -> dict:
        names = sorted(self._enrolled(self._db()))
        return {"count": len(names), "names": names[:MAX_ROWS]}

    def attendance_on(self, day: str | None = None) -> dict:
        db, when = self._db(), _day(day, self.today)
        rows = db.attendance(when, when)
        present = {r["name"]: r["attended_at"][11:16] for r in rows}
        expected = [n for n, since in self._enrolled(db).items() if since <= when.isoformat()]
        absent = sorted(set(expected) - set(present))
        return {
            "date": when.isoformat(),
            "school_day": bool(rows),
            "present_count": len(present),
            "present": [{"name": n, "time": t} for n, t in list(present.items())[:MAX_ROWS]],
            "absent_count": len(absent) if rows else 0,
            "absent": absent[:MAX_ROWS] if rows else [],
        }

    def attendance_summary(self, start: str | None = None, end: str | None = None) -> dict:
        db = self._db()
        first, last, rows, days = self._range(db, start, end)
        attended: dict[str, set[str]] = {}
        for row in rows:
            attended.setdefault(row["name"], set()).add(row["attendance_date"])
        people = []
        for name, since in self._enrolled(db).items():
            eligible = [d for d in days if d >= since]
            count = len(attended.get(name, set()) & set(eligible))
            if eligible:
                people.append({"name": name, "days_present": count, "school_days": len(eligible),
                               "rate": round(count / len(eligible), 3)})
        people.sort(key=lambda p: (p["rate"], p["name"]))  # lowest attendance first
        return {"start": first.isoformat(), "end": last.isoformat(), "school_days": len(days),
                "people_count": len(people), "people": people[:MAX_ROWS]}

    def person_history(self, name: str, start: str | None = None, end: str | None = None) -> dict:
        db = self._db()
        enrolled = self._enrolled(db)
        match = next((n for n in enrolled if n.casefold() == name.strip().casefold()), None)
        if match is None:
            raise ValueError(f"Nobody enrolled is called {name!r}. Use list_people.")
        first, last, rows, days = self._range(db, start, end)
        mine = {r["attendance_date"]: r["attended_at"][11:16] for r in rows if r["name"] == match}
        missed = [d for d in days if d >= enrolled[match] and d not in mine]
        return {"name": match, "start": first.isoformat(), "end": last.isoformat(),
                "present": [{"date": d, "time": t} for d, t in sorted(mine.items())][-MAX_ROWS:],
                "absent_dates": missed[-MAX_ROWS:]}

    def late_arrivals(self, after: str = "09:00", start: str | None = None,
                      end: str | None = None) -> dict:
        if len(after) != 5 or after[2] != ":" or not (after[:2] + after[3:]).isdigit():
            raise ValueError("after uses 24-hour HH:MM")
        first, last, rows, _ = self._range(self._db(), start, end)
        # A record typed by hand may carry the time it was typed, not the time of arrival.
        late = [{"name": r["name"], "date": r["attendance_date"], "time": r["attended_at"][11:16],
                 **({"by_hand": True} if r["source"] == "manual" else {})}
                for r in rows if r["attended_at"][11:16] > after]
        return {"after": after, "start": first.isoformat(), "end": last.isoformat(),
                "count": len(late), "arrivals": late[-MAX_ROWS:]}

    def enrolment_audit(self) -> dict:
        from ..insights.service import run_audit

        report = run_audit(self.settings, database=self._db())
        for key in ("duplicates", "suspect_samples", "unclear_samples"):
            report[key] = report[key][:MAX_ROWS]
        report["caution"] = "These are leads to check with the people concerned, not proof."
        return report

    def absence_risk(self, day: str | None = None) -> dict:
        from ..insights.service import run_forecast

        report = run_forecast(self.settings, day, database=self._db())
        report["people"] = report["people"][:MAX_ROWS]
        report["caution"] = "An estimate to prompt a check-in, never evidence about anyone."
        return report

    # ---------------------------------------------------------------- dispatch
    def call(self, name: str, arguments: dict) -> str:
        """Run a tool by name and return JSON. Raises ValueError on bad input."""
        definition = next((d for d in TOOL_DEFINITIONS if d["name"] == name), None)
        if definition is None:
            raise ValueError(f"Unknown tool {name!r}")
        schema = definition["input_schema"]
        unknown = set(arguments) - set(schema["properties"])
        missing = set(schema.get("required", [])) - set(arguments)
        if unknown or missing:
            raise ValueError(f"Bad arguments: unknown {sorted(unknown)}, missing {sorted(missing)}")
        if not all(isinstance(v, str) for v in arguments.values()):
            raise ValueError("All arguments are strings.")
        return json.dumps(getattr(self, name)(**arguments))


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


_RANGE = {
    "start": _string("First date, YYYY-MM-DD. Default: 30 days ending at `end`."),
    "end": _string("Last date, YYYY-MM-DD. Default: today."),
}


def _tool(name: str, description: str, properties: dict, required: tuple = ()) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties,
                         "required": list(required), "additionalProperties": False},
    }


# Guesses about individuals. An outside model gets these only if the operator says so.
INSIGHT_TOOLS = frozenset({"enrolment_audit", "absence_risk"})


def exposed_tools(settings: Settings) -> list[dict]:
    """The tools to offer to a model that is not part of this program."""
    if settings.assistant_insights:
        return TOOL_DEFINITIONS
    return [d for d in TOOL_DEFINITIONS if d["name"] not in INSIGHT_TOOLS]


TOOL_DEFINITIONS = [
    _tool("list_people", "Names of everyone enrolled.", {}),
    _tool("attendance_on", "Who was present and absent on one date.",
          {"day": _string("YYYY-MM-DD. Default: today.")}),
    _tool("attendance_summary",
          "Days present and attendance rate per person over a date range, lowest first.", _RANGE),
    _tool("person_history", "One person's present and absent dates over a range.",
          {"name": _string("The enrolled person's full name."), **_RANGE}, ("name",)),
    _tool("late_arrivals", "Arrivals later than a time of day over a range.",
          {"after": _string("24-hour HH:MM. Default 09:00."), **_RANGE}),
    _tool("enrolment_audit",
          "Check stored enrollments for one face under two names, or another person's face "
          "among someone's samples. Results are leads, not proof.", {}),
    _tool("absence_risk",
          "Estimate who is likely to be absent on a coming school day, highest first.",
          {"day": _string("YYYY-MM-DD. Default: the next weekday.")}),
]
