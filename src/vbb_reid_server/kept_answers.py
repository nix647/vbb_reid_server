"""The answers people gave in the app about one facility's pictures, kept on this machine so they outlive the 60 days
the backend is asked for: when people answer rarely, the sorter would otherwise forget who is who.

One file per facility in the verify root, ``kept_answers_<facility>.json``, the version before it beside it (``.prev``).
It holds names and days only; the faces stay in the face cache. No network: the caller pulls.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping

from . import verify
from .data import Export
from .vetting import Trusted

SCHEMA = 1
NIGHTS = 7  # the night itself and the six before it are read again every run: people answer a picture within 6 days
#             (all 8,906 answers of both sites up to 2026-12-25), and the app's own list reaches back 7 days
CATCH_UP = 10  # nights never read, newest first, that one run may read on top


@dataclass(frozen=True)
class Answer:
    day: str
    person: str | None  # None = not on the list
    at: int  # when it was given, ms; 0 for "not on the list" (the pull carries no time)


@dataclass(frozen=True)
class Kept:
    answers: dict[str, Answer]
    nights: frozenset[str]  # nights whose "not on the list" marks were read


def _path(verify_root, facility) -> Path:
    return Path(verify_root) / f"kept_answers_{facility}.json"


def _iso_day(x) -> bool:
    try:
        return date.fromisoformat(x).isoformat() == x
    except (TypeError, ValueError):
        return False


def _read(f: Path, facility: str) -> Kept | None:
    """The file's content, None when there is no file, ``ValueError`` when it is damaged. A row that is not an answer is
    skipped: one bad row must not cost the others."""
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as e:
        raise ValueError(f"{f.name} is not readable ({e.__class__.__name__})") from None
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != SCHEMA \
            or data.get("facility_id") != facility or not isinstance(data.get("answers"), dict):
        raise ValueError(f"{f.name} is damaged: not the kept answers of facility {facility}")
    answers = {}
    for sid, row in data["answers"].items():
        if not isinstance(row, dict) or "person_id" not in row:
            continue
        day, person, at = row.get("day"), row["person_id"], row.get("at")
        if _iso_day(day) and (person is None or isinstance(person, str)) and type(at) is int:
            answers[sid] = Answer(day, person, at)
    nights = data.get("nights")
    return Kept(answers, frozenset(d for d in nights if _iso_day(d)) if isinstance(nights, list) else frozenset())


def load(verify_root, facility) -> Kept:
    """What is kept for the facility; empty when neither file is there. A missing or damaged file is covered by the
    version before it; ``ValueError`` naming the file when that cannot be used either."""
    live = _path(verify_root, facility)
    damaged = None
    try:
        got = _read(live, str(facility))
    except ValueError as e:
        got, damaged = None, e
    if got is None:
        got = _read(live.with_name(live.name + ".prev"), str(facility))  # damaged too: its error goes to the caller
    if got is None:
        if damaged is not None:
            raise damaged
        return Kept({}, frozenset())
    return got


def save(verify_root, facility, kept: Kept) -> None:
    """Whole or not at all, the file on disk to ``.prev`` first. A damaged file is not copied: ``.prev`` is then the
    only good version."""
    live = _path(verify_root, facility)
    live.parent.mkdir(parents=True, exist_ok=True)  # a new site has no check-page folder yet
    prev = live.with_name(live.name + ".prev")
    try:
        good = _read(live, str(facility)) is not None
    except ValueError:
        good = False
    if good:
        tmp = live.with_name(prev.name + ".tmp")
        try:
            shutil.copyfile(live, tmp)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, prev)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    verify._atomic_json(live, {
        "schema": SCHEMA, "facility_id": str(facility), "nights": sorted(kept.nights),
        "answers": {sid: {"day": a.day, "person_id": a.person, "at": a.at} for sid, a in sorted(kept.answers.items())}})


def nights_to_read(kept: Kept, day: str, window_days: int) -> list[str]:
    """The nights whose marks this run reads, newest first: the ``NIGHTS - 1`` before ``day`` again, then up to
    ``CATCH_UP`` never read ones further back, inside the window."""
    d0 = date.fromisoformat(day)

    def before(k: int) -> str:
        return (d0 - timedelta(days=k)).isoformat()

    older = [before(k) for k in range(NIGHTS, window_days + 1) if before(k) not in kept.nights]
    return [before(k) for k in range(1, NIGHTS)] + older[:CATCH_UP]


def marked_unlisted(rows: list[dict]) -> list[str]:
    """The pulled pictures a human looked at and said show nobody on the list."""
    return [str(r["sighting_id"]) for r in rows
            if r.get("human_labeled") and r.get("human_state") == "stranger" and r.get("human_reviewed")]


def updated(kept: Kept, ex: Export, facility: str, day: str, window_days: int,
            marks: Mapping[str, list[str]]) -> Kept:
    """``kept`` brought up to date with tonight's export and the marks of the earlier nights just read (``marks``:
    night -> sids)."""
    start = (date.fromisoformat(day) - timedelta(days=window_days)).isoformat()
    human = [s for s in ex.sightings if s.facility_id == facility and s.human_state is not None]
    covered = {s.sighting_id for s in human}
    # an old answer stays only when nothing read now speaks of its picture. Inside the window the backend returns every
    # name, so a name that is gone was taken off
    answers = {sid: a for sid, a in kept.answers.items()
               if sid not in covered and a.day != day and a.day not in marks and (a.person is None or a.day < start)}
    for s in human:
        if not s.human_reviewed:  # an answer nobody looked at is no answer
            continue
        if s.human_state == "known" and s.human_person_id is not None and s.corrected_ts is not None:
            answers[s.sighting_id] = Answer(s.day, s.human_person_id, s.corrected_ts)
        elif s.human_state == "stranger":
            answers[s.sighting_id] = Answer(s.day, None, 0)
    for night, sids in marks.items():  # pulled last, so they win
        for sid in sids:
            answers[sid] = Answer(night, None, 0)
    return Kept(answers, frozenset(d for d in (*kept.nights, day, *marks) if d >= start))


def as_trusted(kept: Kept, facility: str) -> Trusted:
    """The kept answers in the shape the sorter reads answers in (``vetting.Trusted``)."""
    return Trusted({sid: a.person for sid, a in kept.answers.items()},
                   info={sid: (facility, a.day, a.at) for sid, a in kept.answers.items()})
