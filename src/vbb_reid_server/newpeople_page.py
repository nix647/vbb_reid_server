"""Possible unregistered people: a PREVIEW page (owner 2026-12-16, plan decision 42, #149).

The nightly labeler names a picture only when it clearly fits a listed person, and most pictures stay unnamed.
``newpeople.discover`` groups the clear unnamed faces that look like no listed person; this module only shows those
groups to a reviewer. The preview changes no label and is not sent to the backend; the nightly step for people a
reviewer confirmed is ``strangers.py``, which reads its window through ``window_faces`` below.

- ``window_faces``: reads the last ``nights`` nights of one facility (run records, label files, the face cache, the
  backend's sightings and references) into ``Face`` rows; the preview and the nightly confirmed-strangers step
  (``strangers.py``) both read a window through it.
- ``build_preview`` (``newpeople-build``, by hand): reads that window, runs ``discover`` and returns the preview as
  plain JSON types. ``write_preview`` puts it in ``<verify root>/newpeople/preview.json``; an earlier preview and its answers are moved
  aside under the old ``built_at`` first, so an answer never points at other groups.
- ``NewPeople`` and the routes: what ``verify-serve`` serves under ``/new``. The reviewer's browser receives only counts,
  dates and each picture's place in its group: never a sighting id or a link. Pictures come through ``/new/img/<g>/<j>``
  from the links in ``preview.json`` only. Answers (one person? who? the same as another group? which pictures are wrong)
  save to ``newpeople/marks.json`` per field under a lock, plus a line in ``marks.log``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import threading
import time
from dataclasses import fields
from datetime import date, timedelta
from pathlib import Path

from . import verify
from .api import BackendError, day_start_ms
from .data import BOARD_STATES
from .embed import StaleCache, load_face
from .newpeople import Face, Params, Result, discover
from .pipeline import RefPolicy
from .regroup_inputs import _label_rows, night_run, usable_faces
from .vetting import VetPolicy

MAX_SHOWN = 60  # pictures of one group the page can show: the shown seeds first, then the shown grown ones
SHOWN_SEEDS = 40  # of them, up to this many seeds (the rest of the room is for the ones that joined afterwards)
DIR_NAME = "newpeople"
PREVIEW_FILE, MARKS_FILE, LOG_FILE = "preview.json", "marks.json", "marks.log"
FIELDS = ("one", "who", "same_as", "wrong")  # the answers a group can hold, in the order they are logged
ONE = ("yes", "no", "cant")
_LOCK = threading.Lock()  # the page server is threaded: two answers must not save over each other
_NUM = re.compile(r"[0-9]{1,9}")


# ------------------------------------------------------------------------------------------- the build --
def _f(x):
    """A float for the JSON file, None when it is missing or not a finite number."""
    if x is None or isinstance(x, bool):
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _policy(rec: dict) -> RefPolicy:
    """The run's reference policy from its record: the known fields only (a key this version lacks is ignored)."""
    given = rec.get("ref_policy")
    if not isinstance(given, dict):
        return RefPolicy()
    known = {f.name for f in fields(RefPolicy)}
    return RefPolicy(**{k: v for k, v in given.items() if k in known})


def _night_inputs(facility: str, d: str, *, runs_dir, emb_root, test_runs: bool) -> tuple:
    """What one night's files give: (None, run record, label rows, usable faces), or (why the night gives no faces, the
    record or None, the label rows or None, {}). ``strangers.confirm`` reads the seeds' vectors through this too."""
    found = night_run(runs_dir, facility, d, namers=("regroup",), test_runs=test_runs)
    if found is None:
        return "no_run", None, None, {}
    rec, labels = found
    rows = _label_rows(labels)
    if rows is None:
        return "no_labels", rec, None, {}
    model = rec.get("face_model_id")
    if not isinstance(model, str) or not model:
        return "no_faces", rec, rows, {}
    try:
        table = load_face(Path(emb_root), model, facility, d)
        usable = usable_faces(table, _policy(rec), VetPolicy()) if len(table) else {}
    except (FileNotFoundError, OSError, KeyError, ValueError, TypeError, StaleCache):
        return "no_faces", rec, rows, {}
    if not usable:
        return "no_faces", rec, rows, {}
    return None, rec, rows, usable


def _one_night(client, facility: str, d: str, *, runs_dir, emb_root, test_runs: bool, fold, confirmed: dict,
               human_person: dict, urls: dict, days_of: dict, info: dict, models: dict,
               pulled: dict | None) -> tuple[str | None, list[Face]]:
    """-> (None, the night's faces), or (why the night gives no faces, [])."""
    why, rec, rows, usable = _night_inputs(facility, d, runs_dir=runs_dir, emb_root=emb_root, test_runs=test_runs)
    if rec is not None and isinstance(rec.get("face_model_id"), str) and rec["face_model_id"]:
        models[d] = rec["face_model_id"]
    if why:
        return why, []
    named: dict[str, tuple[str, str]] = {}  # sid -> (the person it was named, how)
    labelled: set[str] = set()  # every picture the night's labels file has a row for, whatever the row says
    for row in rows:
        sid, pid = (row.get("sighting_id") or "").strip(), (row.get("person_id") or "").strip()
        if sid:
            labelled.add(sid)
        if row.get("state") == "known" and sid and pid:
            named[sid] = (fold(pid), (row.get("via") or "").strip())
    given = (pulled or {}).get(d)
    if isinstance(given, list):  # the caller pulled this night already
        pulled_rows = given
    else:
        try:
            pulled_rows = client.pull_sightings(int(facility), d)[0]
        except (BackendError, OSError, ValueError):
            return "no_pull", []
    faces: list[Face] = []
    for row in pulled_rows:
        if not isinstance(row, dict) or row.get("sighting_id") is None:
            continue
        sid = str(row["sighting_id"])
        if sid not in info:  # every pulled picture, with or without a usable face: the card counts need them all
            state = row.get("board_state") or "uncertain"
            prov = row.get("provisional_person_id")
            info[sid] = {"board_state": state if state in BOARD_STATES else "uncertain",
                         "provisional": prov if isinstance(prov, str) and prov else None,
                         "did": str(row.get("did") or ""), "labelled": sid in labelled,
                         "human": bool(row.get("human_labeled")), "day": d}
        if sid not in usable or sid in days_of:  # no usable face, or a picture seen on an earlier night already
            continue
        try:
            ts = int(row["capture_ts"])
        except (KeyError, TypeError, ValueError):
            continue
        vec, norm = usable[sid]
        name = named.get(sid)
        track = row.get("track_id")
        faces.append(Face(sid=sid, day=d, vec=vec, quality=norm,
                          listed=name[0] if name and name[1] == "face" else None, named=name is not None,
                          human=bool(row.get("human_labeled")), confirmed=confirmed.get(sid),
                          did=str(row.get("did") or ""),
                          track=track if isinstance(track, int) and not isinstance(track, bool) else None, ts=ts,
                          human_person=human_person.get(sid)))
        urls[sid] = row.get("image_url")
        days_of[sid] = d
    return None, faces


def window_faces(client, facility: str, day: str, *, nights: int, runs_dir, emb_root, tz_name: str = "Asia/Shanghai",
                 test_runs: bool = False, pulled: dict | None = None, log=print) -> dict:
    """The faces of the ``nights`` calendar days ending at ``day``, oldest first, and what the callers need to know
    about them: ``{"days", "faces", "failed": {day: why}, "urls": {sid: link}, "days_of": {sid: day}, "info": {sid:
    {"board_state", "provisional", "did", "labelled", "human", "day"}}, "models": {day: the face model of that night's
    run record}}``. ``info`` covers EVERY pulled picture of a night that could be read (with or without a usable face);
    ``faces``, ``urls`` and ``days_of`` only those with one. ``pulled`` is ``{day: sightings}`` the caller pulled already (a day given as a list is not pulled
    again). ``Face.human_person`` is the person any human ``known`` label names (looked at or not), ``Face.confirmed``
    only those somebody looked at. Raises when the backend's references cannot be read (``BackendError``): without the
    roster merged ids cannot be folded. A night that fails a step is reported in ``failed`` and gives no faces. ``log``
    gets counts only."""
    facility = str(facility)
    if type(nights) is not int or nights < 1:
        raise ValueError("nights must be a whole number, at least 1")
    last = date.fromisoformat(day)
    days = [(last - timedelta(days=k)).isoformat() for k in range(nights - 1, -1, -1)]
    refs, roster, _ = client.pull_references(int(facility), day_start_ms(days[0], tz_name))
    merged = {str(p["person_id"]): str(p["merged_into"]) for p in roster
              if isinstance(p, dict) and p.get("merged_into") and p.get("person_id") is not None}

    def fold(pid):
        return verify.fold_person(pid, merged)

    confirmed = {str(r["sighting_id"]): fold(str(r["person_id"])) for r in refs
                 if isinstance(r, dict) and r.get("reviewed") and r.get("sighting_id") is not None
                 and r.get("person_id") is not None}
    human_person = {str(r["sighting_id"]): fold(str(r["person_id"])) for r in refs
                    if isinstance(r, dict) and r.get("sighting_id") is not None and r.get("person_id") is not None}
    faces: list[Face] = []
    failed: dict[str, str] = {}
    urls: dict[str, object] = {}
    days_of: dict[str, str] = {}
    info: dict[str, dict] = {}
    models: dict[str, str] = {}
    for d in days:
        why, got = _one_night(client, facility, d, runs_dir=runs_dir, emb_root=emb_root, test_runs=test_runs,
                              fold=fold, confirmed=confirmed, human_person=human_person, urls=urls, days_of=days_of,
                              info=info, models=models, pulled=pulled)
        if why:
            failed[d] = why
        faces.extend(got)
        log(f"[newpeople] {d}: {why or 'read'}, {len(got)} face(s)")
    return {"days": days, "faces": faces, "failed": failed, "urls": urls, "days_of": days_of, "info": info,
            "models": models}


def build_preview(client, facility: str, day: str, *, nights: int, runs_dir, emb_root, tz_name: str = "Asia/Shanghai",
                  test_runs: bool = False, params: Params = Params(), now=time.time, log=print) -> dict:
    """The preview of the ``nights`` calendar days ending at ``day``, oldest first (see the module's docstring).
    Raises when the backend's references cannot be read (``BackendError``): without the roster merged ids cannot be
    folded. A night that fails a step is reported with its status and gives no faces. ``log`` gets counts only."""
    facility = str(facility)
    win = window_faces(client, facility, day, nights=nights, runs_dir=runs_dir, emb_root=emb_root, tz_name=tz_name,
                       test_runs=test_runs, log=log)
    days, faces, failed, urls, days_of = win["days"], win["faces"], win["failed"], win["urls"], win["days_of"]
    result: Result = discover(faces, params)

    seen = {n.day: n for n in result.nights}
    reports = []
    for d in days:
        n = seen.get(d)
        if d in failed or n is None:
            reports.append({"day": d, "status": failed.get(d, "no_faces"), "faces": 0, "clear": 0, "listed_people": 0,
                            "candidates": 0, "gate": None, "pair": None, "join": None})
        else:
            reports.append({"day": d, "status": n.status, "faces": int(n.faces), "clear": int(n.clear),
                            "listed_people": int(n.listed_people), "candidates": int(n.candidates), "gate": _f(n.gate),
                            "pair": _f(n.pair), "join": _f(n.join)})
        log(f"[newpeople] {d}: {reports[-1]['status']}, {reports[-1]['candidates']} candidate(s)")

    def uploaded(sid) -> bool:
        url = urls.get(sid)
        return isinstance(url, str) and url.startswith(verify.IMAGE_PREFIX)

    groups = []
    for g in result.groups:
        seeds, grown = [s for s in g.seeds if uploaded(s)], [s for s in g.grown if uploaded(s)]
        n_seeds = min(len(seeds), SHOWN_SEEDS)  # 40 seeds and 20 grown; a kind that falls short leaves its room to the other
        n_grown = min(len(grown), MAX_SHOWN - n_seeds)
        n_seeds = min(len(seeds), MAX_SHOWN - n_grown)
        shown = [{"sighting_id": sid, "day": days_of.get(sid, ""), "url": urls[sid], "seed": seed}
                 for sid, seed in [(s, True) for s in seeds[:n_seeds]] + [(s, False) for s in grown[:n_grown]]]
        groups.append({"pictures": shown, "n_seeds": len(g.seeds), "n_grown": len(g.grown), "days": list(g.days),
                       "cameras": len(g.cameras), "clashes": int(g.clashes), "pieces": int(g.pieces),
                       "listed_like": [[str(pid), _f(s)] for pid, s in g.listed_like],
                       "near": [[int(i), _f(s)] for i, s in g.near]})
    in_groups = sum(x["n_seeds"] + x["n_grown"] for x in groups)
    log(f"[newpeople] {len(groups)} group(s) holding {in_groups} picture(s) over {len(days)} night(s); "
        f"{result.candidates} candidate(s), {result.dropped} left out; leak {result.leak[1]} of {result.leak[0]}")
    return {"facility_id": facility, "day": day, "nights": nights, "built_at": int(now()),
            "bars": {"pair": _f(result.pair_bar), "join": _f(result.join_bar), "merge": _f(result.merge_bar)},
            "candidates": int(result.candidates), "dropped": int(result.dropped),
            "leak": [int(result.leak[0]), int(result.leak[1])], "night_reports": reports, "groups": groups}


def _old_stamp(live: Path) -> int:
    """The ``built_at`` of the preview about to be replaced, else its file's modification time (whole seconds)."""
    try:
        built = json.loads(live.read_text(encoding="utf-8")).get("built_at")
        if type(built) is int:
            return built
    except (OSError, ValueError, AttributeError):
        pass
    return int(live.stat().st_mtime)


def write_preview(verify_root, preview: dict) -> Path:
    """``<verify_root>/newpeople/preview.json``, whole or not at all (a temporary file, synced, then a swap). An earlier
    preview and its answers (``marks.json``, ``marks.log``) are first moved to ``preview_<old built_at>.json``,
    ``marks_<old built_at>.json`` and ``marks_<old built_at>.log``, so an answer never points at other groups. The
    preview goes first, so a save arriving meanwhile finds none and is refused. When a step fails, what was moved is
    moved back (as far as it can be) and the new file is removed."""
    folder = Path(verify_root) / DIR_NAME
    folder.mkdir(parents=True, exist_ok=True)
    live, tmp = folder / PREVIEW_FILE, folder / (PREVIEW_FILE + ".tmp")
    moved: list[tuple[Path, Path]] = []
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(preview, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        if live.exists():
            stamp, k = str(_old_stamp(live)), 0
            names = lambda s: (f"preview_{s}.json", f"marks_{s}.json", f"marks_{s}.log")  # noqa: E731
            while any((folder / n).exists() for n in names(stamp)):  # never over an earlier one that has the same date
                k += 1
                stamp = f"{_old_stamp(live)}_{k}"
            aside = dict(zip((PREVIEW_FILE, MARKS_FILE, LOG_FILE), names(stamp)))
            for name in (PREVIEW_FILE, MARKS_FILE, LOG_FILE):
                if (folder / name).exists():
                    os.replace(folder / name, folder / aside[name])
                    moved.append((folder / name, folder / aside[name]))
        os.replace(tmp, live)
    except BaseException:
        for src, dst in reversed(moved):
            try:
                os.replace(dst, src)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise
    return live


# ------------------------------------------------------------------------------------------- the store --
def _count(x) -> int:
    return x if type(x) is int and x >= 0 else 0


class NewPeople:
    """The preview and its answers, in ``<store root>/newpeople``; pictures and the people on the list come from the
    verify ``Store`` it is made with (``store.fetch``, ``fix_people``, ``names``, ``removed``)."""

    def __init__(self, store):
        self.store = store
        self.dir = Path(store.root) / DIR_NAME

    def preview(self) -> dict | None:
        """The preview; None when the file is missing, is not JSON, or is not an object with a list of groups. Never raises."""
        try:
            data = json.loads((self.dir / PREVIEW_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("groups"), list) \
                or not all(isinstance(g, dict) for g in data["groups"]):
            return None
        return data

    def index_line(self) -> str:
        """The card the list page shows in its to-do row when there is a preview ('' otherwise): the number of groups
        over its name, Chinese first because the reviewer of that page is Chinese."""
        pv = self.preview()
        return f"<a class=card href='/new'><b class=num>{len(pv['groups'])}</b> 可能未登记的人 · possible unregistered people (groups)</a>" \
            if pv else ""

    @staticmethod
    def _pictures(group: dict) -> list:
        pics = group.get("pictures")
        return pics if isinstance(pics, list) else []

    def marks(self) -> dict:
        """``{"built_at": int | None, "groups": {"<g>": {...}}}``; a missing file gives ``{None, {}}``. A file that is
        not JSON, not an object, or whose ``groups`` is not an object raises ``ValueError`` naming it."""
        f = self.dir / MARKS_FILE
        if not f.exists():
            return {"built_at": None, "groups": {}}
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            raise ValueError(f"{DIR_NAME}/{MARKS_FILE} (answers on the groups) is not readable: {e}") from None
        if not isinstance(data, dict) or not isinstance(data.get("groups"), dict):
            raise ValueError(f"{DIR_NAME}/{MARKS_FILE} is damaged (it is not an object with its groups in an object)")
        built = data.get("built_at")
        return {"built_at": built if type(built) is int else None, "groups": data["groups"]}

    def marks_view(self) -> dict:
        """What ``GET /new/marks`` answers: the saved marks, or none with an ``error`` when the file is damaged or
        belongs to another build of the groups (its numbers would point at other groups)."""
        try:
            m = self.marks()
        except ValueError as e:
            return {"built_at": None, "groups": {}, "error": str(e)}
        pv = self.preview()
        if (self.dir / MARKS_FILE).exists() and pv is not None and m["built_at"] != pv.get("built_at"):
            return {"built_at": None, "groups": {}, "error": f"{DIR_NAME}/{MARKS_FILE} belongs to another build of the "
                    "groups: move it aside"}
        return m

    def _offered(self) -> list[dict]:
        """The listed people with reference pictures, as ``fix_page_data`` offers them."""
        people, removed, names = self.store.fix_people(), self.store.removed(), self.store.names()
        return [{"key": p["key"], "name": verify._name_of(p, names), "label": verify.person_label(
                    p["key"], verify._name_of(p, names)), "photos": len(p["photos"]), "ref": i,
                 "unconf": verify.unconfirmed_photos(p), "removed": verify.removed_photos(p, removed),
                 "days": [str(ph.get("day") or "") for ph in p["photos"]]}
                for i, p in enumerate(people) if isinstance(p, dict) and p.get("photos") and isinstance(p.get("key"), str)]

    def _listed(self) -> list[dict]:
        """Every listed person (``refs.json``'s people, with or without reference pictures): ``key``, ``label``,
        ``photos``. A registered person without a single picture is exactly who may turn up here."""
        names = self.store.names()
        return [{"key": p["key"], "label": verify.person_label(p["key"], verify._name_of(p, names)),
                 "photos": len(p["photos"]) if isinstance(p.get("photos"), list) else 0}
                for p in self.store.fix_people() if isinstance(p, dict) and isinstance(p.get("key"), str)]

    def _listed_keys(self) -> set[str]:
        """The keys of the listed people: the only ones ``who`` may name besides new and cant."""
        return {p["key"] for p in self._listed()}

    def _labels(self) -> dict[str, str]:
        """person_id -> how the pages show that person (never the id itself)."""
        names = self.store.names()
        return {str(p["person_id"]): verify.person_label(p["key"], verify._name_of(p, names))
                for p in self.store.fix_people()
                if isinstance(p, dict) and isinstance(p.get("key"), str) and p.get("person_id") is not None}

    def save(self, body) -> dict:
        """One group's answers (see the module docstring), merged field by field into the saved ones under a lock:
        ``body``: ``built_at`` (the preview's), ``group``, ``reviewer`` and any of ``one`` (yes / no / cant), ``who`` (new /
        cant / a listed person's key, with or without reference pictures), ``same_as`` (another group's number) and ``wrong`` (the
        group's shown pictures that are not the person; replaces the saved list); a field sent as None is cleared, a
        field left out stays. Refused (``ValueError``, nothing written) for anything else, when the groups were rebuilt
        since the page loaded, and when the saved file is damaged or belongs to another build. -> the whole saved marks."""
        if not isinstance(body, dict):
            raise ValueError("the answers must come as an object")
        with _LOCK:
            pv = self.preview()
            if pv is None:
                raise ValueError("there is no preview yet: build one first")
            built = pv.get("built_at")
            if type(built) is not int:
                raise ValueError("the preview has no build time: build it again")
            if type(body.get("built_at")) is not int or body["built_at"] != built:
                raise ValueError("the groups were rebuilt since this page loaded: reload it")
            groups = pv["groups"]
            g = body.get("group")
            if type(g) is not int or not 0 <= g < len(groups):
                raise ValueError(f"group must be a group number from 0 to {len(groups) - 1}")
            present = [k for k in FIELDS if k in body]
            if not present:
                raise ValueError("nothing to save: say one, who, same_as or wrong")
            new: dict = {}
            for k in present:
                v = body[k]
                if k == "one":
                    if v is not None and v not in ONE:
                        raise ValueError("one must be yes, no, cant or null")
                elif k == "who":
                    if v is not None and v not in ("new", "cant") and not (isinstance(v, str) and v in self._listed_keys()):
                        raise ValueError("who must be new, cant, null or a listed person")
                elif k == "same_as":
                    if v is not None and (type(v) is not int or not 0 <= v < len(groups) or v == g):
                        raise ValueError("same_as must be the number of another group, or null")
                else:
                    shown = len(self._pictures(groups[g]))
                    if not isinstance(v, list) or any(type(x) is not int or not 0 <= x < shown for x in v):
                        raise ValueError(f"wrong must be a list of picture numbers of this group (0 to {shown - 1})")
                    v = sorted(set(v)) or None  # an empty list clears it
                new[k] = v
            reviewer = str(body.get("reviewer") or "")[:40]
            f = self.dir / MARKS_FILE
            saved = self.marks()  # a damaged file raises, and is never written over
            if f.exists() and saved["built_at"] != built:
                raise ValueError(f"{DIR_NAME}/{MARKS_FILE} belongs to another build of the groups: not saved over "
                                 "(move it aside)")
            out_groups = dict(saved["groups"])
            cur = out_groups.get(str(g), {})
            if not isinstance(cur, dict):
                raise ValueError(f"{DIR_NAME}/{MARKS_FILE} is damaged (group {g} is not an object): not saved over")
            row = dict(cur)
            for k, v in new.items():
                if v is None:
                    row.pop(k, None)
                else:
                    row[k] = v
            at = int(time.time())
            if any(k in row for k in FIELDS):
                row["at"], row["reviewer"] = at, reviewer
                out_groups[str(g)] = row
            else:
                out_groups.pop(str(g), None)
            out = {"built_at": built, "groups": out_groups}
            self.dir.mkdir(parents=True, exist_ok=True)
            verify._atomic_json(f, out)
            with (self.dir / LOG_FILE).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": at, "group": g, "fields": present, "reviewer": reviewer}) + "\n")
        return out

    def image(self, g: int, j: int) -> bytes | None:
        """Shown picture ``j`` of group ``g``; None when out of range, when its link is not an uploaded picture's, or
        when there is no preview."""
        pv = self.preview()
        if pv is None or not 0 <= g < len(pv["groups"]):
            return None
        pics = self._pictures(pv["groups"][g])
        if not 0 <= j < len(pics) or not isinstance(pics[j], dict):
            return None
        url = pics[j].get("url")
        if not isinstance(url, str) or not url.startswith(verify.IMAGE_PREFIX):
            return None
        return self.store.fetch(url)

    def page_data(self) -> dict | None:
        """What the page's script receives (None without a preview): counts, dates and places, never a link or a sighting id."""
        pv = self.preview()
        if pv is None:
            return None
        groups = []
        labels = self._labels()
        for g in pv["groups"]:
            pics = self._pictures(g)
            near = [[n[0], n[1]] for n in (g.get("near") if isinstance(g.get("near"), list) else [])
                    if isinstance(n, list) and len(n) == 2 and type(n[0]) is int and 0 <= n[0] < len(pv["groups"])
                    and _f(n[1]) is not None]
            groups.append({
                "n": len(pics), "seeds": sum(1 for p in pics if isinstance(p, dict) and p.get("seed") is True),
                "days": [str(p.get("day") or "") if isinstance(p, dict) else "" for p in pics],
                "n_seeds": _count(g.get("n_seeds")), "n_grown": _count(g.get("n_grown")),
                "nights": len(g["days"]) if isinstance(g.get("days"), list) else 0,
                "cameras": _count(g.get("cameras")), "clashes": _count(g.get("clashes")), "near": near,
                "pieces": g["pieces"] if type(g.get("pieces")) is int and g["pieces"] >= 0 else 1,
                "listed_like": [[labels.get(n[0], "a listed person"), round(_f(n[1]), 2)]
                                for n in (g.get("listed_like") if isinstance(g.get("listed_like"), list) else [])
                                if isinstance(n, list) and len(n) == 2 and isinstance(n[0], str) and _f(n[1]) is not None]})
        bars = pv.get("bars") if isinstance(pv.get("bars"), dict) else {}
        leak = pv.get("leak") if isinstance(pv.get("leak"), list) and len(pv["leak"]) == 2 else [0, 0]
        reports = [{"day": str(r.get("day") or ""), "status": str(r.get("status") or ""),
                    "candidates": _count(r.get("candidates"))}
                   for r in (pv.get("night_reports") if isinstance(pv.get("night_reports"), list) else [])
                   if isinstance(r, dict)]
        marks = self.marks_view()
        return {"built_at": pv.get("built_at"), "day": str(pv.get("day") or ""), "nights": _count(pv.get("nights")),
                "bars": {k: None if _f(bars.get(k)) is None else round(_f(bars.get(k)), 2) for k in ("pair", "join", "merge")},
                "leak": [_count(x) for x in leak], "night_reports": reports, "groups": groups,
                "people": self._offered(), "listed": self._listed(), "marks": marks["groups"]}


# ------------------------------------------------------------------------------------------- the routes --
def new_html(data: dict) -> str:
    return (_NEW.replace("__ZOOMTXT__", verify._js(ZOOM_TXT)).replace("__TXT__", verify._js(TEXT))
            .replace("__DATA__", verify._js(data)))  # the page's own data last: nothing in it is read as a placeholder


def handle_get(h, N: NewPeople, parts: list[str]) -> None:
    if parts == ["new", "marks"]:
        return h._json(200, N.marks_view())
    if len(parts) == 4 and parts[:2] == ["new", "img"] and _NUM.fullmatch(parts[2]) and _NUM.fullmatch(parts[3]):
        try:
            data = N.image(int(parts[2]), int(parts[3]))
        except Exception:
            return h._send(502, b"picture could not be fetched", "text/plain")
        if data is None:
            return h._send(404, b"no such picture", "text/plain")
        return h._send(200, data, "image/jpeg", "private, max-age=3600")
    if parts == ["new"]:
        try:
            data = N.page_data()
        except (OSError, ValueError) as e:  # a damaged refs.json or removals file: say so rather than drop the connection
            return h._send(500, str(e).encode(), "text/plain")
        if data is None:
            return h._send(404, b"no preview yet", "text/plain")
        return h._send(200, new_html(data).encode(), "text/html; charset=utf-8")
    return h._send(404, b"not found", "text/plain")


def handle_post(h, N: NewPeople, parts: list[str]) -> None:
    """``POST /new/marks``. The caller has checked the host name, the review header and the content type."""
    if parts != ["new", "marks"]:
        return h._send(404, b"not found", "text/plain")
    return h._change(N.save)


# ------------------------------------------------------------------------------------------- the texts --
# One dictionary per language (owner 2026-12-16: Chinese by default, a switch to English). The page script reads them with
# t(key, args): "{name}" is replaced from args; in an English text "{name|word}" is the number and then the word, plural
# when the number is not 1. A key missing from a language falls back to English, then to the key itself.
TEXT = {
    "zh": {
        "title": "可能未登记的人", "back": "← 返回", "name": "你的名字", "refs": "名单上的人（参考照片）",
        "nights_h": "各晚情况", "saved": "已保存", "not_saved": "未保存：{msg}",
        "stale": "分组已经重新生成，请重新加载本页。", "load_failed": "无法读取已保存的答案，请重新加载本页。",
        "marks_error": "已保存的答案无法使用：{msg}",
        "intro": "机器把过去 {nights} 晚（截至 {day}）里拍得清楚、但不像名单上任何人的人脸分成了几组。请逐组判断：这一组是不是同一个人？这个人在不在名单上？本页的任何操作都不会改动任何标签。",
        "bars": "相似度门槛：两张照片 {pair}，加入一组 {join}{merge}。员工确认过的名单上人员照片共 {tested} 张，其中 {joined} 张会被分进这些组。",
        "bars_merge": "，合并碎片 {merge}", "no_refs": "还没有参考照片。", "ref_cap": "{label} · 参考照片 {j}/{n}",
        "taken": " · 拍摄于 {day}",
        "summary": "已判断 {judged}/{total} 组：{isNew} 组是同一个新的人 · {listed} 组是名单上的人 · {no} 组混了多人 · {cant} 组无法判断",
        "summary_open": " · {open} 组是同一个人但还没选是谁", "put_back": "放回去", "not_this": "不是这个人",
        "pic_cap": "第 {g} 组 · 第 {j}/{n} 张", "joined_after": " · 后来加入的", "marked_wrong": " · 已标记：不是这个人",
        "card_h": "第 {g} 组 · {pictures} 张照片 · {nights} 晚 · {cameras} 个摄像头", "card_pieces": " · 由 {pieces} 块合并而成",
        "clash": "含 {n} 对在同一摄像头、同一时刻拍到的照片：很可能不止一个人。",
        "near": "可能和第 {g} 组是同一个人（{s}）。",
        "listed_like": "很像名单上的 {label}（{s}）：很可能就是这个人，只是夜间标注程序没有认出来。",
        "showing": "显示 {shown}/{total} 张照片：最清楚的 {seeds} 张，以及后来加入的 {grown} 张。",
        "alt": "照片 {j}", "title_joined": "后来加入的", "title_wrong": "已标记：不是这个人", "one_q": "是同一个人吗？",
        "yes": "是", "no": "不是，混了多人", "cant": "无法判断", "who_q": "是谁？", "choose": "— 请选择 —",
        "new_person": "不在名单上（新的人）", "no_ref_pics": "{label}（没有参考照片）", "same_q": "和第几组是同一个人",
        "none": "—", "no_groups": "没有找到任何分组。", "th_night": "晚上", "th_status": "状态", "th_cand": "候选照片",
        "st_used": "已使用", "st_no_listed": "当晚名单上的人太少", "st_no_pairs": "可比较的照片太少",
        "st_no_run": "没有夜间运行", "st_no_labels": "没有标注文件", "st_no_faces": "没有可用的人脸",
        "st_no_pull": "无法从后台读取", "lang_zh": "中文", "lang_en": "English",
    },
    "en": {
        "title": "Possible unregistered people", "back": "← all nights", "name": "Your name",
        "refs": "People on the list (reference pictures)", "nights_h": "The nights", "saved": "Saved",
        "not_saved": "Not saved: {msg}", "stale": "The groups were rebuilt since this page loaded: reload it.",
        "load_failed": "Could not load saved answers; reload the page", "marks_error": "{msg}",
        "intro": "The machine grouped clear faces that do not look like anyone on the list, over the last {nights|night} up to {day}. For each group, say whether it is one person, and whether that person is on the list. Nothing on this page changes any label.",
        "bars": "Likeness bars used: pairs {pair}, joining {join}{merge}. Of {tested} pictures staff confirmed as listed people, {joined} would have joined a group.",
        "bars_merge": ", pieces joined at {merge}", "no_refs": "No reference pictures yet.",
        "ref_cap": "{label} · reference {j} of {n}", "taken": " · taken {day}",
        "summary": "Judged {judged} of {total} groups: {isNew} one person and new · {listed} one person but on the list · {no} mixed · {cant} can't tell",
        "summary_open": " · {open} one person, not yet said who", "put_back": "Put it back", "not_this": "Not this person",
        "pic_cap": "Group {g} · picture {j} of {n}", "joined_after": " · joined afterwards",
        "marked_wrong": " · marked: not this person",
        "card_h": "Group {g} · {pictures|picture} · {nights|night} · {cameras|camera}",
        "card_pieces": " · joined from {pieces} pieces",
        "clash": "Holds {n} pair(s) of pictures taken at the same moment on one camera: probably more than one person.",
        "near": "May be the same person as group {g} ({s}).",
        "listed_like": "Looks like {label} ({s}), who is on the list: probably that person, whom the nightly labeler is not naming.",
        "showing": "Showing {shown} of {total} pictures: the {seeds} clearest and {grown} that joined afterwards.",
        "alt": "picture {j}", "title_joined": "joined afterwards", "title_wrong": "marked: not this person",
        "one_q": "One person?", "yes": "Yes", "no": "No, mixed", "cant": "Can't tell", "who_q": "Who?",
        "choose": "— choose —", "new_person": "Not on the list (a new person)", "no_ref_pics": "{label} (no reference pictures)",
        "same_q": "Same person as group", "none": "—", "no_groups": "No groups were found.", "th_night": "night",
        "th_status": "status", "th_cand": "candidates", "st_used": "used", "st_no_listed": "no listed",
        "st_no_pairs": "no pairs", "st_no_run": "no run", "st_no_labels": "no labels", "st_no_faces": "no faces",
        "st_no_pull": "no pull", "lang_zh": "中文", "lang_en": "English",
    },
}
# What verify._ZOOM draws (the enlarged view and the reference rows), per language.
ZOOM_TXT = {"en": verify.ZOOM_TEXT_EN,
            "zh": {"note": "板端给的名字，未经确认", "removed": "已移除：不是这个人", "none_left": "没有剩下的参考照片",
                   "hide": "隐藏已移除的", "show": "已移除 {n} 张 · 显示", "close": "关闭（Esc）",
                   "failed": " · 照片加载失败"}}


# ------------------------------------------------------------------------------------------- the page --
# The script must not declare again what verify._ZOOM declares (NOTE, Z, ZT, zoom, unzoom, refRow, zoomRef, nameBox,
# nameButton) nor what the small script before it declares (ZOOM_TXT, LANG).
_NEW = """<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>""" + TEXT["zh"]["title"] + """</title>""" + verify._STYLE + """
<style>
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px;margin:12px 0}
.card h3{margin:6px 0}.card p{margin:4px 0}
.pics{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.pics img{height:96px;border-radius:4px;background:#888;cursor:zoom-in}
.pics img.grown:not(.removed){outline:2px dashed var(--muted);outline-offset:1px}
.warn{color:var(--warn)}
.ctl{display:flex;gap:8px 18px;flex-wrap:wrap;align-items:center;margin:8px 0}
.ctl button{padding:5px 12px;font-size:14px;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;cursor:pointer}
.ctl button.on{outline:3px solid var(--accent)}
.ctl select{font-size:14px;padding:4px}
.ref{display:flex;gap:6px;align-items:center;overflow-x:auto;margin:6px 0}.ref b{min-width:9em}.ref img{height:84px;border-radius:4px}
#langs button{font-size:14px}
#status.bad{color:var(--bad)}
</style></head><body><main>
<script>
const ZOOM_TXT = __ZOOMTXT__;
const LANG = (() => { try { return localStorage.getItem("lang") === "en" ? "en" : "zh"; } catch (e) { return "zh"; } })();
window.ZOOM_TEXT = ZOOM_TXT[LANG];
</script>""" + verify._ZOOM + """
<p><a href="/" id="back"></a> <span id="langs"></span></p>
<h2 id="heading"></h2>
<p class="muted" id="intro"></p>
<p class="muted" id="bars"></p>
<div class="bar"><label class="muted"><span id="lname"></span> <input id="reviewer" maxlength="40" style="width:9em"></label><span id="status" class="muted"></span></div>
<p id="summary"></p>
<details><summary id="refs_h"></summary><div id="refs"></div></details>
<div id="groups"></div>
<h3 id="nights_h"></h3>
<table id="nights"></table>
<script>
const D = __DATA__;
const TXT = __TXT__;
const $ = id => document.getElementById(id);
// A text of the page's language: "{name}" from args; "{name|word}" (English only) is the number and the word, plural unless 1.
const tx = key => { const own = TXT[LANG] || {}; return key in own ? own[key] : (key in TXT.en ? TXT.en[key] : undefined); };
const t = (key, args) => { const s = tx(key); if (s === undefined) return key; const a = args || {};
  return s.replace(/[{]([A-Za-z_]+)(?:[|]([a-z]+))?[}]/g, (m, name, word) => { if (!(name in a)) return m;
    return word ? a[name] + " " + word + (a[name] === 1 ? "" : "s") : a[name]; }); };
let marks = D.marks || {};
let chain = Promise.resolve();  // saves go one after another
const shownRemoved = new Set();  // people whose removed reference pictures are shown
function say(msg, bad){ $("status").textContent = msg; $("status").className = bad ? "bad" : "muted"; }
// A refused save: the server's own text, except that "reload" (the groups were rebuilt) gets the page's sentence.
const notSaved = e => e.message.indexOf("reload") >= 0 ? t("stale") : t("not_saved", {msg: e.message});
document.documentElement.lang = LANG === "en" ? "en" : "zh-Hans";
document.title = t("title");
$("back").textContent = t("back"); $("heading").textContent = t("title"); $("lname").textContent = t("name");
$("refs_h").textContent = t("refs"); $("nights_h").textContent = t("nights_h");
[["zh", "lang_zh"], ["en", "lang_en"]].forEach(([code, key], k) => { if (k) $("langs").append(" · ");
  if (code === LANG) { const b = document.createElement("b"); b.textContent = t(key); $("langs").appendChild(b); return; }
  const btn = document.createElement("button"); btn.className = "linkish"; btn.textContent = t(key);
  btn.onclick = () => { try { localStorage.setItem("lang", code); } catch (e) {} location.reload(); };
  $("langs").appendChild(btn); });
$("intro").textContent = t("intro", {nights: D.nights, day: D.day});
if (D.bars.pair !== null && D.bars.join !== null) $("bars").textContent = t("bars", {pair: D.bars.pair, join: D.bars.join,
  merge: D.bars.merge !== null ? t("bars_merge", {merge: D.bars.merge}) : "", tested: D.leak[0], joined: D.leak[1]});
const refSrc = p => j => "/fixref/" + p.ref + "/" + j;
function drawRefs(){ $("refs").replaceChildren();
  if (!D.people.length) { const m = document.createElement("span"); m.className = "muted"; m.textContent = t("no_refs"); $("refs").appendChild(m); }
  D.people.forEach((p, i) => { const row = document.createElement("div"); row.className = "ref";
    const b = document.createElement("b"); b.textContent = p.label; row.appendChild(b);
    refRow(row, p, refSrc(p), shownRemoved.has(i), on => { if (on) shownRemoved.add(i); else shownRemoved.delete(i); drawRefs(); },
      j => zoom(refSrc(p)(j), t("ref_cap", {label: p.label, j: j + 1, n: p.photos}) + ((p.days || [])[j] ? t("taken", {day: p.days[j]}) : "")));
    $("refs").appendChild(row); }); }
drawRefs();
function summary(){ let judged = 0, yes = 0, isNew = 0, listed = 0, no = 0, cant = 0;
  D.groups.forEach((G, i) => { const m = marks[String(i)] || {}; if (!m.one) return; judged++;
    if (m.one === "yes") { yes++; if (m.who === "new") isNew++; else if (m.who && m.who !== "cant") listed++; }
    else if (m.one === "no") no++; else if (m.one === "cant") cant++; });
  const open = yes - isNew - listed;
  $("summary").textContent = t("summary", {judged: judged, total: D.groups.length, isNew: isNew, listed: listed, no: no, cant: cant})
    + (open ? t("summary_open", {open: open}) : ""); }
// One group's change goes to the server at once; the answer is the whole saved marks, which replaces ours.
function save(i, change){
  const run = async () => {
    const r = await fetch("/new/marks", {method: "POST", headers: {"Content-Type": "application/json", "X-Review": "1"},
      body: JSON.stringify(Object.assign({built_at: D.built_at, group: i, reviewer: $("reviewer").value}, change))});
    if (!r.ok) { let why = ""; try { why = (await r.json()).error; } catch (e) {} throw new Error(why || r.status); }
    const out = await r.json(); marks = out.groups || {}; redrawCard(i); summary(); say(t("saved")); return out; };
  const p = chain.then(run); chain = p.catch(() => {}); return p; }
function openPic(i, j){ const G = D.groups[i], wrong = (marks[String(i)] || {}).wrong || [], out = wrong.includes(j);
  const box = document.createElement("span"), b = document.createElement("button"), msg = document.createElement("span");
  msg.className = "zerr"; b.textContent = out ? t("put_back") : t("not_this");
  b.onclick = async () => { b.disabled = true;
    try { await save(i, {wrong: out ? wrong.filter(x => x !== j) : wrong.concat([j])}); openPic(i, j); }
    catch (e) { b.disabled = false; msg.textContent = notSaved(e); } };
  box.append(b, " ", msg);
  zoom("/new/img/" + i + "/" + j, t("pic_cap", {g: i + 1, j: j + 1, n: G.n}) + ((G.days || [])[j] ? t("taken", {day: G.days[j]}) : "")
    + (j >= G.seeds ? t("joined_after") : "") + (out ? t("marked_wrong") : ""), box); }
function card(i){ const G = D.groups[i], m = marks[String(i)] || {}, wrong = m.wrong || [], total = G.n_seeds + G.n_grown;
  const sec = document.createElement("section"); sec.className = "card"; sec.id = "g" + i;
  const h = document.createElement("h3");
  h.textContent = t("card_h", {g: i + 1, pictures: total, nights: G.nights, cameras: G.cameras})
    + (G.pieces > 1 ? t("card_pieces", {pieces: G.pieces}) : "");
  sec.appendChild(h);
  const line = (cls, text) => { const p = document.createElement("p"); p.className = cls; p.textContent = text; sec.appendChild(p); };
  if (G.clashes > 0) line("warn", t("clash", {n: G.clashes}));
  (G.listed_like || []).forEach(n => line("warn", t("listed_like", {label: n[0], s: Number(n[1]).toFixed(2)})));
  (G.near || []).forEach(n => line("muted", t("near", {g: n[0] + 1, s: Number(n[1]).toFixed(2)})));
  if (G.n < total) line("muted", t("showing", {shown: G.n, total: total, seeds: G.seeds, grown: G.n - G.seeds}));
  const pics = document.createElement("div"); pics.className = "pics";
  for (let j = 0; j < G.n; j++) { const im = document.createElement("img"); im.loading = "lazy"; im.alt = t("alt", {j: j + 1});
    im.src = "/new/img/" + i + "/" + j;
    if (j >= G.seeds) { im.classList.add("grown"); im.title = t("title_joined"); }
    if (wrong.includes(j)) { im.classList.add("removed"); im.title = t("title_wrong"); }
    im.onclick = () => openPic(i, j);
    const fig = document.createElement("span"); fig.className = "rp"; fig.appendChild(im);  // the date it was taken, under it
    const d = (G.days || [])[j];
    if (d) { const sm = document.createElement("small"); sm.textContent = /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(d) ? d.slice(5) : d; sm.title = d;
      fig.appendChild(sm); }
    pics.appendChild(fig); }
  sec.appendChild(pics);
  const ctl = document.createElement("div"); ctl.className = "ctl";
  const fail = e => { say(notSaved(e), true); redrawCard(i); };
  const label = txt => { const s = document.createElement("span"); s.textContent = txt; ctl.appendChild(s); };
  label(t("one_q"));
  ["yes", "no", "cant"].forEach(v => { const b = document.createElement("button");
    b.textContent = t(v); b.classList.toggle("on", m.one === v);
    b.onclick = () => { b.blur(); save(i, {one: m.one === v ? null : v}).catch(fail); }; ctl.appendChild(b); });
  const choose = (opts, value, onChange) => { const s = document.createElement("select");
    opts.forEach(o => { const op = document.createElement("option"); op.value = o[0]; op.textContent = o[1]; s.appendChild(op); });
    s.value = value; s.onchange = () => onChange(s.value); ctl.appendChild(s); };
  label(t("who_q"));
  choose([["", t("choose")], ["new", t("new_person")]].concat(D.listed.map(p => [p.key, p.photos ? p.label : t("no_ref_pics", {label: p.label})])).concat([["cant", t("cant")]]),
    m.who || "", v => save(i, {who: v === "" ? null : v}).catch(fail));
  label(t("same_q"));
  choose([["", t("none")]].concat(D.groups.map((x, k) => [String(k), String(k + 1)]).filter(o => o[0] !== String(i))),
    m.same_as === undefined || m.same_as === null ? "" : String(m.same_as), v => save(i, {same_as: v === "" ? null : Number(v)}).catch(fail));
  sec.appendChild(ctl);
  return sec; }
function redrawCard(i){ const old = $("g" + i); if (old) old.replaceWith(card(i)); }
function drawGroups(){ $("groups").replaceChildren();
  if (!D.groups.length) { const m = document.createElement("p"); m.className = "muted"; m.textContent = t("no_groups"); $("groups").appendChild(m); }
  D.groups.forEach((G, i) => $("groups").appendChild(card(i))); }
// A night's status in words; one the dictionary lacks shows as it is, with the underscore a space.
const statusText = s => { const own = tx("st_" + s); return own !== undefined ? own : s.replace("_", " "); };
function drawNights(){ const tbl = $("nights"); tbl.replaceChildren();
  const row = (tag, cells) => { const tr = document.createElement("tr");
    cells.forEach(c => { const td = document.createElement(tag); td.textContent = c; tr.appendChild(td); }); tbl.appendChild(tr); };
  row("th", [t("th_night"), t("th_status"), t("th_cand")]);
  D.night_reports.forEach(r => row("td", [r.day, statusText(r.status), r.candidates])); }
drawGroups(); summary(); drawNights();
$("reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("reviewer").value); } catch (e) {} };
try { $("reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
fetch("/new/marks").then(r => r.json()).then(m => {
  if (m.error) { say(t("marks_error", {msg: m.error}), true); return; }
  if (JSON.stringify(m.groups || {}) !== JSON.stringify(marks)) { marks = m.groups || {}; drawGroups(); summary(); } })
  .catch(() => say(t("load_failed"), true));
</script></main></body></html>"""
