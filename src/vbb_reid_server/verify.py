"""Nightly verification page (owner 2026-11-06): a blind sample of each night's machine decisions, judged one
picture at a time against reference pictures of each person, with a running tally.

Three steps, each its own command:

- ``verify-refs`` (once, or when the roster changes): reference pictures per person. Only pictures the
  owner named one at a time, blind (the adjudication answer files), never the bulk labels: on facility 3
  most human labels were whole board groups named in one click, and at least one shows the wrong person.
  A picture must show one face (``n_faces == 1`` on the uploaded picture), must agree with its human
  label when it has one, and must not be on the exclude list.
- ``verify-build`` (nightly, after the run): draws ``n`` of the night's decisions (:data:`KIND_QUOTA` of each
  kind, the rest new names; seeded by the run id) into ``<root>/<facility>_<day>/frozen.json``, read-only.
  It never draws twice: if the night exists, it does nothing.
- ``verify-serve``: a loopback-only page reached by an ssh tunnel, for as long as the ssh session
  lasts; or, with ``--bind <the box's office address>`` (owner 2026-11-23), a page anyone on the office network opens
  at that address, with no login. The reviewer's page never receives the machine's name, the via, any score, the board's
  state or picture links: pictures come through ``/img`` from links in ``frozen.json`` only. Answers
  save to ``marks.json`` (atomic) plus a line in ``marks.log``. Results are shown only for nights
  marked done, so judging the next picture never follows feedback on the last.

The same server shows the correction list's batch review under ``/fix`` (``corrections.py``, plan decision 37).
Unlike the nightly page it says whom the machine named, by design: a batch asks "are these all this person?".

Every picture on the pages opens enlarged on a click (a batch's tiles through their corner button: a tap on a tile
still marks it). A reference picture that does not show its person can be removed from the enlarged view, on a
night's page or a batch (owner 2026-11-22, plan decision 39). The removal is kept by sighting id and person in
``refs_removed.json`` (plus a line in ``refs_removed.log``), written only by the page server, and can be put back. A
removed picture is hidden on every page, a rebuild of ``refs.json`` never picks it again, and the nightly job stops
learning it as that person (``vetting.load_trusted``).

Owner 2026-12-09 (plan decision 40): DHW's ``refs.json`` is rebuilt every night before the draw
(``scripts/nightly_run.sh`` with ``VBB_RUN_REFS_REBUILD=1``), so a removed picture is refilled and new staff
confirmations come in; each day gives its clearest face (``pick_references``' ``quality``), and a rebuild that would
leave far fewer people with pictures keeps the old file (:func:`write_refs`). The backend sends no names, so a reviewer
types a person's name once on a night's page or a batch: kept on the box only in ``names.json`` (plus ``names.log``),
written only by the page server, one name per person and no two people with the same one, shown on every page.

Owner 2026-12-16 (plan decision 41): results follow merges. ``verify-refs`` writes ``refs.json``'s ``merged`` (an id the
backend merged into another -> the person it ended up as, from the roster it just read) and the list page reads it when
it scores, so a night drawn before a merge counts the two ids as one person (:func:`fold_person`). A save carries only
the answers it changed, and they are merged into the saved ones per picture under a lock (:meth:`Store.save_marks`): two
reviewers on one night add up, and a night marked done stays done. Each reference picture shows the date it was taken.

Owner 2026-12-18 (#205): the sample asks about every kind of machine decision, not only new names. ``fill`` (a name on
a picture the board left unnamed), ``correction`` (a name against the board's), ``agree`` (the board's name, kept),
``stranger`` (a confirmed unregistered person, ``strangers.py``) and ``unknown`` ("nobody we know", ``newpeople.py``);
the last two come from the night's ``newpeople_*.json``. The reviewer still sees only the picture: confirmed strangers
are extra choices with their own pictures, and "someone else" is the right answer to an ``unknown`` item. The list
page scores each kind apart (:func:`score_night`'s ``per_kind``).
"""

from __future__ import annotations

import csv
import html
import json
import os
import random
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from .metrics import cp_lower

IMAGE_PREFIX = "https://upvbbv.yuexingren.cn/"  # the uploaded pictures; nothing else is fetched
OTHER, CANT = "other", "cant_tell"
MAX_POST = 1 << 20
NIGHT_RE = re.compile(r"^\d+_\d{4}-\d{2}-\d{2}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")  # a sighting or person id in a /fix path
_REMOVE_LOCK = threading.Lock()  # the page server is threaded: two removals must not save over each other
_NAMES_LOCK = threading.Lock()  # likewise two names typed at once
_MARKS_LOCK = threading.Lock()  # and two pages saving a night's answers: read, merge and write as one step
NAME_MAX = 40
KIND_QUOTA = {"correction": 3, "agree": 3, "unknown": 3, "stranger": 3}  # drawn of each kind; new names fill the rest of n
NAMED_KINDS = ("fill", "correction", "agree", "name")  # kinds whose right answer is a person ("name": before kinds existed)
STRANGER_PHOTOS = 8  # reference pictures a confirmed stranger shows on the page


# ------------------------------------------------------------------------ references --
def read_any_answers(path: Path) -> dict[str, str]:
    """An adjudication CSV (``read_answers``: a two-people note turns into ``mixed``) or a review page's
    ``marks.json`` (``{"answers": {sid: answer}}``)."""
    if path.suffix == ".json":
        return {str(k): str(v) for k, v in (json.loads(path.read_text(encoding="utf-8")).get("answers") or {}).items()}
    from .adjudicate import read_answers
    return read_answers(path)


def reviewed_staff_answers(ex, facility: str) -> dict[str, str]:
    """sid -> the key of the person a staff ``known`` label names, for the labels someone looked at (the reviewed
    mark). The backend export has no one-at-a-time answer files; these stand in for them (DHW, W7)."""
    return {s.sighting_id: ex.key(s.human_person_id) for s in ex.sightings
            if s.facility_id == facility and s.human_state == "known" and s.human_reviewed
            and ex.key(s.human_person_id) is not None}


def pick_references(ex, facility: str, answer_files: list[Path], *, one_face, exclude: set[str],
                    per_person: int = 6, seed: int = 1, answers: dict[str, str] | None = None,
                    quality=None) -> dict:
    """``one_face(sighting) -> bool``: the uploaded picture shows exactly one face. Answers are identity
    keys (the alias file's H1..); a picture with two different answers across files is dropped. ``answers``:
    more answers (sid -> key) given directly, counted like a file's. ``quality(sid, day)``: the cached face's raw norm
    (None ranks last); with it, each day gives its clearest face and the days with the clearest faces go first (owner
    2026-12-09: a blurry reference is no use to a reviewer), as the board's pictures already do. ``merged`` in the
    result (owner 2026-12-16, #158): this facility's ids the backend merged into another person -> the person they
    ended up as (a chain followed to its end), so the page can score the two as one."""
    roster = ex.roster(facility)  # key -> this facility's person_id
    answers_of: dict[str, set[str]] = defaultdict(set)
    for f in answer_files:
        for sid, a in read_any_answers(Path(f)).items():
            answers_of[sid].add(a)
    for sid, a in (answers or {}).items():
        answers_of[sid].add(a)
    by_id = {s.sighting_id: s for s in ex.sightings}
    pool: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    dropped: dict[str, int] = defaultdict(int)
    for sid, given in sorted(answers_of.items()):
        s = by_id.get(sid)
        why = None
        if len(given) != 1:
            why = "answers disagree"
        elif sid in exclude:
            why = "excluded"
        elif (a := next(iter(given))) not in roster:
            why = "not a roster person"
        elif s is None or not (s.image_url or "").startswith(IMAGE_PREFIX):
            why = "no uploaded picture"
        elif s.human_state == "stranger" or (s.human_state == "known" and ex.key(s.human_person_id) != a):
            why = "disagrees with its human label"
        elif not one_face(s):
            why = "not exactly one face"
        if why:
            dropped[why] += 1
            continue
        pool[a][s.day].append(s)
    rng = random.Random(seed)
    people = []
    for key in sorted(roster):
        days = sorted(pool.get(key, {}))
        for d in days:
            rng.shuffle(pool[key][d])
        if quality is not None:  # ascending, so pop() takes the clearest; the sort is stable: equals keep the shuffle
            rank = {s.sighting_id: _rank(quality(s.sighting_id, s.day)) for d in days for s in pool[key][d]}
            for d in days:
                pool[key][d].sort(key=lambda s: rank[s.sighting_id])
            days.sort(key=lambda d: (-rank[pool[key][d][-1].sighting_id], d))
        photos = []
        while len(photos) < per_person and any(pool[key][d] for d in days):
            for d in days:  # one per day in turn, so a reviewer doesn't learn one outfit
                if pool[key][d] and len(photos) < per_person:
                    s = pool[key][d].pop()
                    photos.append({"sighting_id": s.sighting_id, "day": s.day, "url": s.image_url, "confirmed": True})
        people.append({"person_id": roster[key], "key": key, "name": ex.names.get(key, ""), "photos": photos})
    merged = {pid: ex.fold(pid) for pid, p in sorted(ex.people.items())
              if p.merged_into and p.facility_id == facility and ex.fold(pid) != pid}
    return {"facility_id": facility, "built_at": int(time.time()), "per_person": per_person,
            "dropped": dict(sorted(dropped.items())), "merged": merged, "people": people}


def _rank(q) -> float:
    """A face quality for sorting: None or nan (unknown) ranks below every number."""
    return float("-inf") if q is None or q != q else float(q)


def _with_pictures(refs) -> int:
    return sum(1 for p in (refs.get("people") or []) if isinstance(p, dict) and p.get("photos")) \
        if isinstance(refs, dict) else 0


def write_refs(path: str | Path, refs: dict) -> None:
    """Write ``refs.json`` whole or not at all: a temporary file, then a swap (the page and the nightly job read it).
    A rebuild that would leave fewer than half as many people with pictures as the file it replaces is refused
    (``ValueError``) and the old file is kept: a backend that answers with nobody's pictures must not empty the page
    (owner 2026-12-09: rebuilt every night, unattended). Move the old file aside to replace it anyway."""
    path = Path(path)
    try:
        old = _with_pictures(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else 0
    except (OSError, ValueError):  # unreadable: nothing worth keeping
        old = 0
    new = _with_pictures(refs)
    if old and new < (old + 1) // 2:
        raise ValueError(f"only {new} people would have reference pictures, against {old} now: {path} kept as it was "
                         "(move it aside to replace it anyway)")
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(refs, indent=1, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def unconfirmed_photos(person: dict) -> list[int]:
    """Indexes of a person's reference photos that are the board's name and not confirmed (a photo without the flag
    is confirmed, as in every file written before the flag existed)."""
    return [j for j, ph in enumerate(person.get("photos") or []) if not ph.get("confirmed", True)]


def removed_path(verify_root: str | Path) -> Path:
    return Path(verify_root) / "refs_removed.json"


def _removed_file(f: Path) -> dict:
    """The removal file as written ({} when absent or not an object). One that isn't JSON raises ``ValueError`` naming
    it: the nightly job must fail rather than learn removed pictures, and the page must not save over it."""
    try:
        data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"{f} (reference pictures a reviewer removed) is not readable: {e}") from None
    return data if isinstance(data, dict) else {}


def load_removed(verify_root: str | Path) -> dict[str, dict[str, dict]]:
    """sid -> person_id -> the removal of that picture from that person's reference pictures (a reviewer saw it is
    not them): ``key``, ``facility_id``, ``day``, ``confirmed`` (it was a confirmed reference), ``at`` (seconds),
    ``reviewer``. Written only by :meth:`Store.set_removed`; anything that isn't such a row is skipped, and a file that
    isn't JSON raises (:func:`_removed_file`)."""
    rows = _removed_file(removed_path(verify_root)).get("removed")
    out: dict[str, dict[str, dict]] = {}
    for sid, per in (rows.items() if isinstance(rows, dict) else ()):
        clean = {str(pid): {"key": str(r.get("key") or ""), "facility_id": str(r.get("facility_id") or ""),
                            "day": str(r.get("day") or ""), "confirmed": r.get("confirmed") is not False,
                            "at": r["at"] if type(r.get("at")) is int else 0, "reviewer": str(r.get("reviewer") or "")}
                 for pid, r in (per.items() if isinstance(per, dict) else ()) if isinstance(r, dict)}
        if clean:
            out[str(sid)] = clean
    return out


def removed_photos(person: dict, removed: dict) -> list[int]:
    """Indexes of a person's reference photos a reviewer removed from that person (``removed``: :func:`load_removed`)."""
    pid = str(person.get("person_id"))
    return [j for j, ph in enumerate(person.get("photos") or []) if pid in removed.get(str(ph.get("sighting_id")), {})]


# ------------------------------------------------------------------------ names typed on the page --
def names_path(verify_root: str | Path) -> Path:
    return Path(verify_root) / "names.json"


def _names_file(f: Path) -> dict:
    """The names file as written ({} when absent or not an object). One that isn't JSON raises ``ValueError`` naming it,
    so the page never saves over it."""
    try:
        data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"{f.name} (names typed on the page) is not readable: {e}") from None
    return data if isinstance(data, dict) else {}


def load_names(verify_root: str | Path) -> dict[str, str]:
    """person_id -> the name a reviewer typed on the page (owner 2026-12-09, plan decision 40). Written only by
    :meth:`Store.set_name`; a row that isn't a name is skipped, and a file that isn't JSON raises (:func:`_names_file`)."""
    rows = _names_file(names_path(verify_root)).get("names")
    return {str(pid): r["name"] for pid, r in (rows.items() if isinstance(rows, dict) else ())
            if isinstance(r, dict) and isinstance(r.get("name"), str) and r["name"].strip()}


def clean_name(name) -> str:
    """One line of at most ``NAME_MAX`` characters, runs of spaces made one ('' clears the name); ``ValueError`` for
    anything else, control and invisible characters included."""
    if not isinstance(name, str):
        raise ValueError("the name must be text")
    name = " ".join(name.split())
    if len(name) > NAME_MAX:
        raise ValueError(f"a name has at most {NAME_MAX} characters")
    if any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("the name has a character that can't be shown")
    return name


def person_label(key: str, name: str = "") -> str:
    """How the pages show a person: the name beside a short form of the key (a long id shows only its last four
    characters), or the key alone."""
    return f"{name} · {key if len(key) <= 8 else '…' + key[-4:]}" if name else key


def add_board_references(refs: dict, ex, facility: str, pulled: dict[str, list[dict]], *, one_face, quality,
                         per_person: int = 6, exclude: set[str] = frozenset()) -> dict:
    """A roster person with no confirmed reference picture gets up to ``per_person`` pictures under the BOARD's name
    (W8): sightings the board named that person, with no human overlay of any kind, an uploaded picture and exactly
    one face, best face quality first, one per day in turn. Each carries ``confirmed: false``. ``pulled``: day ->
    that day's sighting rows from the backend (a day whose pull failed is simply absent). ``quality(sid, day)`` is
    the cached face's raw norm (None ranks last). The sorter's names are never used. ``exclude``: sighting ids never
    to pick (a picture a reviewer removed)."""
    roster = ex.roster(facility)
    pool: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    dropped: dict[str, int] = defaultdict(int)
    for day, rows in sorted(pulled.items()):
        for r in rows:
            sid = str(r.get("sighting_id"))
            if r.get("board_state") != "known" or not r.get("board_person_id"):
                continue
            key = ex.key(str(r["board_person_id"]))
            if key not in roster:
                dropped["not a roster person"] += 1
            elif sid in exclude:
                dropped["excluded"] += 1
            elif r.get("human_labeled") or r.get("human_state"):
                dropped["has a human overlay"] += 1
            elif not str(r.get("image_url") or "").startswith(IMAGE_PREFIX):
                dropped["no uploaded picture"] += 1
            elif not one_face(SimpleNamespace(facility_id=facility, day=day, sighting_id=sid)):
                dropped["not exactly one face"] += 1
            else:
                q = quality(sid, day)
                pool[key][day].append((float("-inf") if q is None or q != q else q, sid, r["image_url"]))
    for p in refs["people"]:
        if p["photos"]:  # someone confirmed this person: the board's pictures are not needed
            continue
        days = sorted(pool.get(p["key"], {}))
        for d in days:
            pool[p["key"]][d].sort(key=lambda t: (-t[0], t[1]))  # best face first
        days.sort(key=lambda d: (-pool[p["key"]][d][0][0], d))  # the day of the best picture first
        while len(p["photos"]) < per_person and any(pool[p["key"]][d] for d in days):
            for d in days:
                if pool[p["key"]][d] and len(p["photos"]) < per_person:
                    _, sid, url = pool[p["key"]][d].pop(0)
                    p["photos"].append({"sighting_id": sid, "day": d, "url": url, "confirmed": False})
    refs["board"] = {"days": sorted(pulled), "dropped": dict(sorted(dropped.items()))}
    return refs


# ------------------------------------------------------------------------ nightly draw --
def _night_run(runs_dir: Path, facility: str, day: str, run_id: str | None, test_runs: bool = False):
    """The labels CSV and run JSON of the newest finished, non-dry run of the night (or ``run_id``); with
    ``test_runs`` the newest DRY run instead (DHW's nightly test line)."""
    best = None
    for rj in runs_dir.glob(f"run_{facility}_{day}_*.json"):
        meta = json.loads(rj.read_text(encoding="utf-8"))
        if run_id is not None and meta.get("run_id") != run_id:
            continue
        if run_id is None and meta.get("dry_run") is not (True if test_runs else False):  # older files: skipped
            continue
        if best is None or meta.get("finished_at", 0) > best[1].get("finished_at", 0):
            best = (rj, meta)
    if best is None:
        return None
    rj, meta = best
    return rj.with_name(rj.name.replace("run_", "labels_", 1).replace(".json", ".csv")), meta


def _night_file(runs_dir: Path, facility: str, day: str, run_id: str, log) -> dict:
    """The night's ``newpeople_<facility>_<day>_<run>.json`` (the run's stranger rows and "nobody we know" calls); {}
    with one log line saying why when it is missing, unreadable, not an object or marks a failed step (status
    ``error``). A file written before the calls existed simply has no ``unknown``."""
    f = Path(runs_dir) / f"newpeople_{facility}_{day}_{run_id[:8]}.json"
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except FileNotFoundError:
        log("[verify] the night has no newpeople file: no stranger or nobody-we-know items")
        return {}
    except (OSError, ValueError, RecursionError):
        log("[verify] the night's newpeople file cannot be read: no stranger or nobody-we-know items")
        return {}
    if not isinstance(data, dict):
        log("[verify] the night's newpeople file is not an object: no stranger or nobody-we-know items")
        return {}
    if data.get("status") == "error":
        log("[verify] the night's newpeople file has status error: no stranger or nobody-we-know items")
        return {}
    return data


def _preview_pictures(out_root: Path) -> dict[str, dict]:
    """sid -> ``{"sighting_id", "url", "day"}`` of every picture in ``newpeople/preview.json`` and each
    ``newpeople/preview_*.json`` (the current preview first, so its link wins); a file that cannot be read is
    skipped."""
    folder = Path(out_root) / "newpeople"
    out: dict[str, dict] = {}
    for f in [folder / "preview.json", *sorted(folder.glob("preview_*.json"))]:
        try:
            groups = json.loads(f.read_text(encoding="utf-8")).get("groups")
        except (OSError, ValueError, RecursionError, AttributeError):
            continue
        for g in (groups if isinstance(groups, list) else []):
            for pic in (g.get("pictures") if isinstance(g, dict) and isinstance(g.get("pictures"), list) else []):
                sid, url = (pic.get("sighting_id"), pic.get("url")) if isinstance(pic, dict) else (None, None)
                if isinstance(sid, str) and isinstance(url, str) and url.startswith(IMAGE_PREFIX) and sid not in out:
                    out[sid] = {"sighting_id": sid, "url": url, "day": str(pic.get("day") or "")}
    return out


def _offered_strangers(out_root: Path, facility: str, log) -> list[dict]:
    """The active confirmed strangers of ``facility`` the page offers as choices: ``{"key": "stranger-N", "stranger_id",
    "photos": [{"sighting_id", "url", "day"}]}``, by stranger id. Pictures are the stranger's seeds (registry order)
    found in the new-people previews, at most ``STRANGER_PHOTOS`` on the picture site; one without a picture is not
    offered. No registry, another facility's, or a damaged one (one log line) offers nobody."""
    from .strangers import load  # lazy: strangers -> newpeople_page -> verify
    try:
        reg = load(out_root)
    except ValueError:
        log("[verify] the stranger registry cannot be read: no confirmed strangers on this night")
        return []
    if reg is None or reg["facility_id"] != facility:
        return []
    pictures = _preview_pictures(out_root)
    out = []
    for st in sorted((x for x in reg["strangers"] if x["status"] == "active"), key=lambda x: x["id"]):
        seeds = dict.fromkeys(x["sighting_id"] for src in st["sources"] for x in src["seeds"])
        photos = [pictures[sid] for sid in seeds if sid in pictures][:STRANGER_PHOTOS]
        if photos:
            out.append({"key": f"stranger-{len(out) + 1}", "stranger_id": st["id"], "photos": photos})
    return out


def build_night(runs_dir: Path, refs_path: Path, out_root: Path, facility: str, day: str, *, n: int = 20,
                run_id: str | None = None, test_runs: bool = False, log=print) -> Path | None:
    """``n`` sample items over every kind of machine decision (owner 2026-12-18, #205): up to ``KIND_QUOTA`` of each of
    ``correction`` / ``agree`` (the labels file's relabels and agreements), ``unknown`` and ``stranger`` (the night's
    newpeople file), then ``fill`` (new names: pushed ``known`` promotions) for the rest of ``n``. Each kind is drawn
    uniformly from its pool sorted by sighting id, seeded by the run id, and the lot is shuffled so the order says
    nothing about the kind. A picture a human labelled is never drawn. The page only measures: pictures where the
    machine disagrees with a name nobody confirmed go to the correction list (owner 2026-11-13, corrections.py)."""
    night = out_root / f"{facility}_{day}"
    frozen = night / "frozen.json"
    if frozen.exists():
        log(f"[verify] {night.name}: already drawn, nothing changed")
        return frozen
    found = _night_run(Path(runs_dir), facility, day, run_id, test_runs)
    if found is None:
        log(f"[verify] {facility} {day}: no finished {'dry' if test_runs else 'non-dry'} run in {runs_dir}")
        return None
    labels_csv, meta = found
    with labels_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "image_url" not in rows[0]:
        raise SystemExit(f"{labels_csv} has no image_url column (written before 0.2.3); draw a later night")
    kind_of = {"promote": "fill", "relabel": "correction", "agree": "agree"}
    label_pools: dict[str, list] = {"fill": [], "correction": [], "agree": []}
    for r in sorted(rows, key=lambda r: r["sighting_id"]):
        if (r["state"] == "known" and r["relation"] in kind_of and r["human_labeled"] in ("0", "")
                and r["image_url"].startswith(IMAGE_PREFIX)):
            label_pools[kind_of[r["relation"]]].append(r)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["human_labeled"] in ("0", ""):
            counts[f"{r['state']}/{r['relation']}/{r['via']}"] += 1
    strangers = _offered_strangers(out_root, facility, log)
    key_of = {s["stranger_id"]: s["key"] for s in strangers}
    nf = _night_file(runs_dir, facility, day, meta["run_id"], log)
    got_unknown = nf.get("unknown") if isinstance(nf.get("unknown"), list) else []
    got_rows = nf.get("rows") if isinstance(nf.get("rows"), list) else []

    def usable(x) -> bool:
        return isinstance(x, dict) and isinstance(x.get("sighting_id"), str) and isinstance(x.get("url"), str) \
            and x["url"].startswith(IMAGE_PREFIX)

    unknown_pool = list({x["sighting_id"]: x for x in sorted((x for x in got_unknown if usable(x)),
                                                            key=lambda x: x["sighting_id"])}.values())
    stranger_pool = list({x["sighting_id"]: x for x in sorted(
        (x for x in got_rows if usable(x) and isinstance(x.get("person_id"), str) and x["person_id"] in key_of),
        key=lambda x: x["sighting_id"])}.values())
    pools = {**label_pools, "unknown": unknown_pool, "stranger": stranger_pool}
    rng = random.Random(f"verify:{facility}:{day}:{meta['run_id']}")
    drawn: list[tuple[str, object]] = []
    for kind in ("correction", "agree", "unknown", "stranger"):
        take = min(KIND_QUOTA[kind], len(pools[kind]), max(n - len(drawn), 0))
        drawn += [(kind, x) for x in rng.sample(pools[kind], take)]
    drawn += [("fill", x) for x in rng.sample(pools["fill"], min(max(n - len(drawn), 0), len(pools["fill"])))]
    rng.shuffle(drawn)
    items = []
    for kind, r in drawn:
        if kind == "unknown":
            items.append({"sighting_id": r["sighting_id"], "url": r["url"], "kind": kind, "person_id": None,
                          "via": "face", "face_sim": None, "body_sim": None, "best": r.get("best"),
                          "gate": r.get("gate"), "board_state": r.get("board_state")})
        elif kind == "stranger":
            items.append({"sighting_id": r["sighting_id"], "url": r["url"], "kind": kind, "person_id": r["person_id"],
                          "via": "face", "face_sim": r.get("score"), "body_sim": None,
                          "stranger_key": key_of[r["person_id"]]})
        else:
            items.append({"sighting_id": r["sighting_id"], "url": r["image_url"], "kind": kind,
                          "person_id": r["person_id"], "via": r["via"], "face_sim": r["face_sim"],
                          "body_sim": r["body_sim"], "relation": r["relation"]})
    refs = json.loads(Path(refs_path).read_text(encoding="utf-8"))
    data = {
        "facility_id": facility, "day": day, "run_id": meta["run_id"], "model": meta.get("model", ""),
        "drawn_at": int(time.time()), "n": n, "pool": sum(len(v) for v in pools.values()),
        "pool_by_kind": {k: len(v) for k, v in pools.items()},
        "quota": {**KIND_QUOTA, "fill": max(n - sum(KIND_QUOTA.values()), 0)},
        "pool_by_via": _by(label_pools["fill"], "via"),
        "counts": dict(sorted(counts.items())), "refs_built_at": refs.get("built_at"), "people": refs["people"],
        "strangers": strangers, "items": items,
    }
    night.mkdir(parents=True, exist_ok=True)
    tmp = night / "frozen.json.tmp"
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, frozen)
    os.chmod(frozen, 0o444)
    by_kind = ", ".join(f"{k} {sum(1 for kk, _ in drawn if kk == k)}" for k in pools)
    log(f"[verify] {night.name}: drew {len(drawn)} of {data['pool']} decisions ({by_kind}) (run {meta['run_id'][:8]})")
    return frozen


def _by(rows, field) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        out[r[field]] += 1
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------ scoring --
def fold_person(pid, merged: dict[str, str]):
    """``pid`` followed through ``merged`` (an id -> the person it was merged into) to the end of the chain; a cycle
    stops where it closes. Anything that isn't a text id comes back as it was."""
    if not isinstance(pid, str):
        return pid
    seen = {pid}
    while pid in merged and merged[pid] not in seen:
        pid = merged[pid]
        seen.add(pid)
    return pid


def score_night(frozen: dict, marks: dict, merged: dict[str, str] | None = None) -> dict:
    """Right = the answer fits the item's kind; can't tell is left out of precision. A named kind (``fill``,
    ``correction``, ``agree``, and ``name`` for an item of a night drawn before kinds): the answer is the machine's
    person, or wrong when it is another person, a confirmed stranger or "someone else". ``stranger``: the answer is the
    item's confirmed stranger. ``unknown`` ("nobody we know", owner 2026-12-18): the answer is "someone else"; a person
    or a confirmed stranger is wrong. ``merged`` (:meth:`Store.merged`): merges are followed for the answer and for the
    machine's name, so a person the backend merged into another after the night was drawn counts as that other person
    (owner 2026-12-16, #158). ``per_kind`` counts every kind; ``per_via`` and ``per_person`` only the named kinds
    (``per_person`` is keyed by the survivor); ``wrong_items`` keep what the machine said (a person id, a stranger id,
    or None for ``unknown``) and the item's ``kind``."""
    m = merged or {}
    by_key = {p["key"]: p["person_id"] for p in frozen["people"]}
    t = {"right": 0, "wrong": 0, "cant_tell": 0, "unanswered": 0}
    per_via: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_person: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    wrong = []
    answers = marks.get("answers") or {}
    for i, it in enumerate(frozen["items"]):
        if it.get("kind") == "check":  # a disagreement an older worker could add (0.2.4-0.2.5 --n-check): not the sample
            continue
        kind = it.get("kind") or "name"
        a = answers.get(str(i))
        if a is None:
            t["unanswered"] += 1
            continue
        if a == CANT:
            t["cant_tell"] += 1
            continue
        if kind == "unknown":
            ok = a == OTHER
        elif kind == "stranger":
            ok = a == it.get("stranger_key")
        else:
            pa = by_key.get(a)
            ok = pa is not None and fold_person(pa, m) == fold_person(it["person_id"], m)
        t["right" if ok else "wrong"] += 1
        per_kind[kind][0 if ok else 1] += 1
        if kind in NAMED_KINDS:
            per_via[it["via"]][0 if ok else 1] += 1
            per_person[fold_person(it["person_id"], m)][0 if ok else 1] += 1
        if not ok:
            wrong.append({"i": i, "answer": a, "kind": kind, "machine": it.get("person_id"), "via": it.get("via"),
                          "face_sim": it.get("face_sim"), "body_sim": it.get("body_sim")})
    return {**t, "per_via": dict(per_via), "per_person": dict(per_person), "per_kind": dict(per_kind),
            "wrong_items": wrong}


# ------------------------------------------------------------------------ server --
def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _direct_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never a login shell's proxy


class Store:
    def __init__(self, root: Path, fetch=None, open_video=None, follow_dir=None):
        from .act import ActStore  # imported late: act.py imports this module
        from .newpeople_page import NewPeople  # likewise
        self.root = Path(root)
        self.fetch = fetch or (lambda url: _direct_opener().open(url, timeout=15).read())
        self.act = ActStore(self.root, open_video)  # the activity check's nights, under <root>/act
        self.new = NewPeople(self)  # the possible-unregistered-people preview, under <root>/newpeople
        self.follow = None  # the gap check (follow_check.py): only with a private folder named, outside the root
        if follow_dir is not None:
            from .follow_check import FollowStore
            self.follow = FollowStore(follow_dir, self.root, open_video)

    def nights(self) -> list[str]:
        return sorted((p.name for p in self.root.iterdir() if NIGHT_RE.match(p.name) and (p / "frozen.json").exists()),
                      reverse=True) if self.root.exists() else []

    def frozen(self, night: str) -> dict | None:
        if not NIGHT_RE.match(night):
            return None
        f = self.root / night / "frozen.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def marks(self, night: str) -> dict:
        f = self.root / night / "marks.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        return {"answers": {}, "seen": [], "failed": [], "submitted": False, "reviewer": "", "updated_at": None}

    def save_marks(self, night: str, frozen: dict, body: dict) -> dict:
        """Validates against the frozen night: item indexes in range, answers among the page's choices. The body's
        answers are CHANGES (owner 2026-12-16, #150): each replaces the saved answer for its picture and every other
        saved answer stays, so two pages open on one night add up instead of wiping each other. ``seen`` and
        ``failed`` are joined with the saved ones (``failed`` minus ``seen``), and a night marked done stays done. The
        read, merge and write are one step under ``_MARKS_LOCK``. A saved file that isn't JSON raises ``ValueError``
        and one whose answers aren't an object does too: neither is written over. -> the whole merged marks."""
        if not isinstance(body, dict):
            raise ValueError("the answers must come as an object")
        n = len(frozen["items"])
        allowed = ({p["key"] for p in frozen["people"]} | {s["key"] for s in frozen.get("strangers") or []}
                   | {OTHER, CANT})
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise ValueError("answers must be an object")
        clean = {}
        for k, v in answers.items():
            if not (isinstance(k, str) and k.isdigit() and int(k) < n) or v not in allowed:
                raise ValueError(f"bad answer {k!r}: {v!r}")
            clean[k] = v
        idx = lambda xs: sorted({int(x) for x in xs if isinstance(x, int) and 0 <= x < n}) if isinstance(xs, list) else []  # noqa: E731
        reviewer = str(body.get("reviewer") or "")[:40]
        with _MARKS_LOCK:
            old = self.marks(night)
            saved = old.get("answers", {}) if isinstance(old, dict) else None
            if not isinstance(saved, dict):
                raise ValueError(f"{night}/marks.json is damaged (its answers are not an object): not saved over")
            seen = sorted(set(idx(old.get("seen") or [])) | set(idx(body.get("seen") or [])))
            failed = [i for i in sorted(set(idx(old.get("failed") or [])) | set(idx(body.get("failed") or [])))
                      if i not in seen]
            out = {"answers": {**saved, **clean}, "seen": seen, "failed": failed,
                   "submitted": bool(old.get("submitted")) or bool(body.get("submitted")),
                   "reviewer": reviewer, "updated_at": int(time.time())}
            _atomic_json(self.root / night / "marks.json", out)
            with (self.root / night / "marks.log").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": out["updated_at"], "answered": len(out["answers"]), "changed": len(clean),
                                     "seen": len(seen), "submitted": out["submitted"], "reviewer": reviewer}) + "\n")
        return out

    def image(self, night: str, kind: str, a: int, b: int = 0) -> bytes | None:
        fz = self.frozen(night)
        if fz is None:
            return None
        try:
            if kind == "item":
                url = fz["items"][a]["url"]
            elif kind == "sref":  # a confirmed stranger's picture: stranger a, photo b
                url = fz["strangers"][a]["photos"][b]["url"]
            else:
                url = fz["people"][a]["photos"][b]["url"]
        except (IndexError, KeyError):
            return None
        if not url.startswith(IMAGE_PREFIX):
            return None
        return self.fetch(url)

    def removed(self) -> dict[str, dict[str, dict]]:
        return load_removed(self.root)

    def set_removed(self, people: list, facility: str, body) -> list[int]:
        """Remove reference picture ``j`` of ``people[ref]`` from that person's references, or put it back
        (``body``: ``ref``, ``j``, ``removed``, ``reviewer``). Refused (``ValueError``) unless it names a picture on
        the page. A second removal keeps the first one's time. -> that person's removed picture indexes."""
        if not isinstance(body, dict):
            raise ValueError("the change must be an object")
        ref, j, out = body.get("ref"), body.get("j"), body.get("removed")
        if type(ref) is not int or type(j) is not int or type(out) is not bool or ref < 0 or j < 0:
            raise ValueError("ref and j must be picture numbers, removed true or false")
        try:
            p = people[ref]
            ph = p["photos"][j]
            sid, pid = str(ph["sighting_id"]), str(p["person_id"])
        except (IndexError, KeyError, TypeError):
            raise ValueError("no such reference picture") from None
        if not facility:
            raise ValueError("these reference pictures name no facility: rebuild refs.json")
        reviewer = str(body.get("reviewer") or "")[:40]
        stamp = int(time.time())
        with _REMOVE_LOCK:
            f = removed_path(self.root)
            data = _removed_file(f)
            rows = data["removed"] = data["removed"] if isinstance(data.get("removed"), dict) else {}
            mine = rows[sid] if isinstance(rows.get(sid), dict) else {}
            if out and pid not in mine:
                mine[pid] = {"key": str(p.get("key") or ""), "facility_id": facility, "day": str(ph.get("day") or ""),
                             "confirmed": ph.get("confirmed", True) is not False, "at": stamp, "reviewer": reviewer}
            elif not out:
                mine.pop(pid, None)
            if mine:
                rows[sid] = mine
            else:
                rows.pop(sid, None)
            _atomic_json(f, data)
            with f.with_name("refs_removed.log").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": stamp, "sighting_id": sid, "person_id": pid, "removed": out,
                                     "reviewer": reviewer}) + "\n")
        return removed_photos(p, load_removed(self.root))

    def merged(self) -> dict[str, str]:
        """The merges as the last rebuild of ``refs.json`` saw them (id -> the person it was merged into; owner
        2026-12-16, #158). Current, not frozen, so a merge made after a night was drawn counts on that night too. {} when
        the file or its ``merged`` is missing or unreadable, and only ``str -> str`` entries are kept: never raises, so
        the list page still opens."""
        try:
            m = json.loads((self.root / "refs.json").read_text(encoding="utf-8")).get("merged")
        except (OSError, ValueError, AttributeError):
            return {}
        return {k: v for k, v in m.items() if isinstance(k, str) and isinstance(v, str) and k != v} \
            if isinstance(m, dict) else {}

    def refs_built_at(self):
        f = self.root / "refs.json"
        return json.loads(f.read_text(encoding="utf-8")).get("built_at") if f.exists() else None

    def fix_set_removed(self, body) -> list[int]:
        """A removal on a batch page, whose reference pictures are ``refs.json``'s: refused when a rebuild changed
        them since the page loaded (``built_at``), so a number never points at another picture."""
        f = self.root / "refs.json"
        rj = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if not isinstance(body, dict) or body.get("built_at") != rj.get("built_at"):
            raise ValueError("the reference pictures changed since this page loaded: reload it")
        return self.set_removed(rj.get("people") or [], str(rj.get("facility_id") or ""), body)

    def names(self) -> dict[str, str]:
        """The typed names, for showing: {} when the file is unreadable, so the pages still open (the list page says
        why, :meth:`names_error`)."""
        try:
            return load_names(self.root)
        except ValueError:
            return {}

    def names_error(self) -> str:
        try:
            load_names(self.root)
        except ValueError as e:
            return str(e)
        return ""

    def set_name(self, people: list, body) -> dict:
        """Name ``people[ref]`` (``body``: ``ref``, ``name``, ``reviewer``; an empty name clears it). Refused
        (``ValueError``, nothing saved) unless it names a person on the page, and when the name is already another
        person's, typed or from the alias file (case and spacing aside). -> the saved name and the person's label."""
        if not isinstance(body, dict):
            raise ValueError("the change must be an object")
        ref = body.get("ref")
        if type(ref) is not int or ref < 0:
            raise ValueError("ref must be a person number")
        try:
            p = people[ref]
            pid, key = str(p["person_id"]), str(p["key"])
        except (IndexError, KeyError, TypeError):
            raise ValueError("no such person on this page") from None
        name = clean_name(body.get("name"))
        reviewer = str(body.get("reviewer") or "")[:40]
        stamp = int(time.time())
        with _NAMES_LOCK:
            f = names_path(self.root)
            data = _names_file(f)
            rows = data["names"] = data["names"] if isinstance(data.get("names"), dict) else {}
            fold = lambda s: " ".join(str(s or "").split()).casefold()  # noqa: E731
            others = [r.get("name") for q, r in rows.items() if q != pid and isinstance(r, dict)]
            others += [o.get("name") for o in people if isinstance(o, dict) and str(o.get("person_id")) != pid]
            if name and fold(name) in {fold(o) for o in others if o}:
                raise ValueError(f"{name!r} is already another person's name: give this one a different name")
            if name:
                rows[pid] = {"name": name, "at": stamp, "reviewer": reviewer}
            else:
                rows.pop(pid, None)
            _atomic_json(f, data)
            with f.with_name("names.log").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"at": stamp, "person_id": pid, "name": name, "reviewer": reviewer},
                                    ensure_ascii=False) + "\n")
        return {"name": name, "label": person_label(key, name or str(p.get("name") or ""))}

    def fix_set_name(self, body) -> dict:
        """A name typed on a batch page, by ``refs.json``'s numbering: refused when a rebuild changed it since the page
        loaded (``built_at``), so a number never points at another person."""
        f = self.root / "refs.json"
        rj = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if not isinstance(body, dict) or body.get("built_at") != rj.get("built_at"):
            raise ValueError("the reference pictures changed since this page loaded: reload it")
        return self.set_name(rj.get("people") or [], body)

    # the correction list's batch review (corrections.py reads and writes; imported late: it imports this module)
    def fix_people(self) -> list[dict]:
        from .corrections import review_people
        return review_people(self.root)

    def fix_todo(self) -> dict[str, list[dict]]:
        from .corrections import to_review
        return to_review(self.root)

    def fix_save(self, machine: str, body) -> dict:
        from .corrections import save_review
        return save_review(self.root, machine, body)

    def fix_image(self, sid: str) -> bytes | None:
        """An open list item's picture; never a held one (it waits, unseen, for its check page)."""
        from .corrections import open_items
        url = next((i.get("url") or "" for i in open_items(self.root) if i["sighting_id"] == sid), "")
        return self.fetch(url) if isinstance(url, str) and url.startswith(IMAGE_PREFIX) else None

    def fix_ref_image(self, ref: int, j: int) -> bytes | None:
        try:
            url = self.fix_people()[ref]["photos"][j]["url"]
        except (IndexError, KeyError, TypeError):
            return None
        return self.fetch(url) if isinstance(url, str) and url.startswith(IMAGE_PREFIX) else None


def _name_of(p: dict, names: dict | None) -> str:
    """A person's name: the one typed on the page (:func:`load_names`), else the alias file's, else ''."""
    return (names or {}).get(str(p.get("person_id"))) or str(p.get("name") or "")


def page_data(fz: dict, removed: dict | None = None, names: dict | None = None) -> dict:
    """What the reviewer's page receives: labels, names, picture counts and the date each reference picture was taken
    (``days``, in picture order; owner 2026-12-16, #150). No machine output, no links.
    Only people with reference pictures are offered: one nobody can recognise is no use as a choice, and a
    person without a single labeled picture has no references, so the machine cannot name them either.
    ``ref`` keeps the person's place in ``frozen.json`` for ``/ref/<night>/<ref>/<j>``. ``removed``
    (:func:`load_removed`) hides pictures, never a person: the choices and their keys stay as the night was drawn.
    ``names`` (:func:`load_names`) are today's, also on a night drawn before they were typed. ``strangers`` (owner
    2026-12-18, #205): the night's confirmed strangers as extra choices, by their page key, a label ("Confirmed stranger
    N"), the picture count and dates, and ``sref`` for ``/sref/<night>/<sref>/<j>``: never the stranger's id."""
    people = [{"key": p["key"], "name": _name_of(p, names), "label": person_label(p["key"], _name_of(p, names)),
               "photos": len(p["photos"]), "ref": i, "unconf": unconfirmed_photos(p),
               "removed": removed_photos(p, removed or {}), "days": [str(ph.get("day") or "") for ph in p["photos"]]}
              for i, p in enumerate(fz["people"]) if p["photos"]]
    strangers = [{"key": s["key"], "label": stranger_label(s["key"]), "photos": len(s["photos"]), "sref": i,
                  "days": [str(ph.get("day") or "") for ph in s["photos"]]}
                 for i, s in enumerate(fz.get("strangers") or [])]
    return {"day": fz["day"], "n": len(fz["items"]), "people": people, "strangers": strangers}


def stranger_label(key: str) -> str:
    """"Confirmed stranger N" for the page key ``stranger-N``."""
    return "Confirmed stranger " + key.rsplit("-", 1)[-1]


def _label(people: list[dict], pid: str, names: dict | None = None) -> str:
    p = next((p for p in people if str(p.get("person_id")) == pid), None)
    return person_label(p["key"], _name_of(p, names)) if p else "person …" + pid[-6:]


def fix_page_data(store: Store, machine: str) -> dict:
    """What a batch page receives: whom the machine named (its label and reference pictures), the other people
    one can answer with, and up to ``BATCH`` of its open pictures by id. No links, scores or board names."""
    from .corrections import BATCH
    people, removed, names = store.fix_people(), store.removed(), store.names()
    offered = [{"key": p["key"], "name": _name_of(p, names), "label": person_label(p["key"], _name_of(p, names)),
                "photos": len(p["photos"]), "ref": i, "unconf": unconfirmed_photos(p),
                "removed": removed_photos(p, removed), "days": [str(ph.get("day") or "") for ph in p["photos"]]}
               for i, p in enumerate(people) if p.get("photos")]
    me = next((o for o in offered if str(people[o["ref"]]["person_id"]) == machine), None)
    todo = store.fix_todo().get(machine, [])
    return {"machine": machine, "label": _label(people, machine, names), "me": me,
            "people": [o for o in offered if o is not me], "items": [i["sighting_id"] for i in todo[:BATCH]],
            "left": len(todo), "batch": BATCH, "built_at": store.refs_built_at()}


LOOPBACK = "127.0.0.1"


def make_handler(store: Store, bind: str = LOOPBACK):
    """``bind``: the address the server listens on. Requests must name it, or a loopback name, as their Host: a page
    of another site that points its own name at this address (DNS rebinding) is refused."""
    if bind in ("", "0.0.0.0", "::"):  # every address: the box's VPN and VM links would see it too
        raise ValueError(f"listen on one address of this box, not {bind!r}")
    hosts = {"127.0.0.1", "localhost", "[::1]", f"[{bind}]" if ":" in bind else bind}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the ssh session quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def _change(self, apply):
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_POST:
                return self._send(413, b"too large", "text/plain")
            try:
                out = apply(json.loads(self.rfile.read(size) or b"{}"))
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})
            return self._json(200, out)

        def _loopback(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in hosts

        def do_GET(self):
            if not self._loopback():
                return self._send(403, b"loopback only", "text/plain")
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if not parts:
                wrong = urllib.parse.parse_qs(self.path.partition("?")[2]).get("wrong", [""])[0]
                return self._send(200, index_html(store, _wrong_page_number(wrong)).encode(), "text/html; charset=utf-8")
            if parts[0] == "act":  # the activity check (act.py)
                from .act import handle_get
                return handle_get(self, store.act, parts)
            if parts[0] == "follow":  # the gap check (follow_check.py), when the server was given its folder
                if store.follow is None:
                    return self._send(404, b"not found", "text/plain")
                from .follow_check import handle_get as follow_get
                return follow_get(self, store.follow, parts)
            if parts[0] == "new":  # the possible-unregistered-people preview (newpeople_page.py)
                from .newpeople_page import handle_get as new_get
                return new_get(self, store.new, parts)
            if parts[0] == "n" and len(parts) in (2, 3):
                fz = store.frozen(parts[1])
                if fz is None:
                    return self._send(404, b"no such night", "text/plain")
                if len(parts) == 3 and parts[2] == "marks":
                    return self._json(200, store.marks(parts[1]))
                if len(parts) == 2:
                    return self._send(200, night_html(parts[1], page_data(fz, store.removed(), store.names())).encode(),
                                      "text/html; charset=utf-8")
            if parts[0] == "fix" and len(parts) == 1:
                return self._send(200, fix_index_html(store).encode(), "text/html; charset=utf-8")
            if parts[0] == "fix" and len(parts) == 3 and parts[1] == "p" and _ID_RE.match(parts[2]):
                return self._send(200, fix_batch_html(fix_page_data(store, parts[2])).encode(), "text/html; charset=utf-8")
            if (parts[0] == "fiximg" and len(parts) == 2 and _ID_RE.match(parts[1])) or (
                    parts[0] == "fixref" and len(parts) == 3 and all(p.isdigit() for p in parts[1:])):
                try:
                    data = (store.fix_image(parts[1]) if parts[0] == "fiximg"
                            else store.fix_ref_image(int(parts[1]), int(parts[2])))
                except Exception:
                    return self._send(502, b"picture could not be fetched", "text/plain")
                if data is None:
                    return self._send(404, b"no such picture", "text/plain")
                return self._send(200, data, "image/jpeg", "private, max-age=3600")
            if parts[0] in ("img", "ref", "sref") and len(parts) in (3, 4) and all(p.isdigit() for p in parts[2:]):
                nums = [int(p) for p in parts[2:]]
                try:
                    data = store.image(parts[1], {"img": "item", "ref": "ref", "sref": "sref"}[parts[0]], *nums)
                except Exception:
                    return self._send(502, b"picture could not be fetched", "text/plain")
                if data is None:
                    return self._send(404, b"no such picture", "text/plain")
                return self._send(200, data, "image/jpeg", "private, max-age=3600")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if not (self._loopback() and self.headers.get("X-Review") == "1"
                    and (self.headers.get("Content-Type") or "").startswith("application/json")):
                return self._send(403, b"refused", "text/plain")
            if parts[:1] == ["act"] and (len(parts) == 3 and parts[2] == "marks"  # one answer, or the night done (act.py)
                                         or len(parts) == 4 and parts[2:] in (["second", "marks"], ["check", "marks"])):  # or a second-look or check-page mark
                from .act import handle_post
                return handle_post(self, store.act, parts)
            if parts == ["follow", "marks"]:  # one answer, or the gap list done (follow_check.py)
                if store.follow is None:
                    return self._send(404, b"not found", "text/plain")
                from .follow_check import handle_post as follow_post
                return follow_post(self, store.follow, parts)
            if parts == ["new", "marks"]:  # one group's answers (newpeople_page.py)
                from .newpeople_page import handle_post as new_post
                return new_post(self, store.new, parts)
            if len(parts) == 3 and parts[0] == "fix" and parts[1] == "p" and _ID_RE.match(parts[2]):
                size = int(self.headers.get("Content-Length") or 0)
                if size > MAX_POST:
                    return self._send(413, b"too large", "text/plain")
                try:
                    out = store.fix_save(parts[2], json.loads(self.rfile.read(size) or b"{}"))
                except (ValueError, json.JSONDecodeError) as e:
                    return self._json(400, {"error": str(e)})
                return self._json(200, out)
            if parts == ["fix", "refs"]:  # a reference picture removed on a batch page, or put back
                return self._change(lambda body: {"removed": store.fix_set_removed(body)})
            if len(parts) == 3 and parts[0] == "n" and parts[2] == "refs":  # the same on a night's page
                fz = store.frozen(parts[1])
                if fz is None:
                    return self._send(404, b"no such night", "text/plain")
                return self._change(lambda body: {"removed": store.set_removed(
                    fz["people"], str(fz.get("facility_id") or ""), body)})
            if parts == ["fix", "name"]:  # a name typed on a batch page, or cleared
                return self._change(store.fix_set_name)
            if len(parts) == 3 and parts[0] == "n" and parts[2] == "name":  # the same on a night's page
                fz = store.frozen(parts[1])
                if fz is None:
                    return self._send(404, b"no such night", "text/plain")
                return self._change(lambda body: store.set_name(fz["people"], body))
            if len(parts) != 3 or parts[0] != "n" or parts[2] != "marks":
                return self._send(404, b"not found", "text/plain")
            fz = store.frozen(parts[1])
            if fz is None:
                return self._send(404, b"no such night", "text/plain")
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_POST:
                return self._send(413, b"too large", "text/plain")
            try:
                out = store.save_marks(parts[1], fz, json.loads(self.rfile.read(size) or b"{}"))
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})
            return self._json(200, out)
    return H


def serve(root: Path, port: int, log=print, bind: str = LOOPBACK, follow_dir=None) -> None:
    handler = make_handler(Store(root, follow_dir=follow_dir), bind)
    httpd = ThreadingHTTPServer((bind, port), handler)
    log(f"[verify] serving {root} on http://{bind}:{port}/ (Ctrl-C or closing ssh stops it)")
    if follow_dir is not None:
        log(f"[verify] the gap check at http://{bind}:{port}/follow, from {follow_dir}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------------ pages --
_STYLE = """<style>
:root{--bg:#fafafa;--fg:#1c1c1c;--muted:#666;--line:#ddd;--card:#fff;--accent:#2563eb;--bad:#b91c1c;--ok:#15803d;--warn:#b45309}
@media (prefers-color-scheme: dark){:root{--bg:#141414;--fg:#eee;--muted:#aaa;--line:#333;--card:#1e1e1e;--accent:#60a5fa;--bad:#f87171;--ok:#4ade80;--warn:#fbbf24}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:12px 16px}
table{border-collapse:collapse;margin:8px 0 16px}td,th{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}
.muted{color:var(--muted);font-size:13px}.bad{color:var(--bad)}.ok{color:var(--ok)}
a{color:var(--accent)}
img.unconf{outline:3px solid var(--warn);outline-offset:1px}.unconf-note{color:var(--warn);font-size:12px;white-space:nowrap}
</style>"""

# The texts the enlarged view and the reference rows draw. A page may set ``window.ZOOM_TEXT`` (some or all of these keys,
# in another language) in a script placed before the enlarged view; a page that does not set it shows these English texts.
ZOOM_TEXT_EN = {"note": "board's name, not confirmed", "removed": "removed: not this person",
                "none_left": "no reference pictures left", "hide": "hide removed", "show": "{n} removed · show",
                "close": "Close (Esc)", "failed": " · the picture did not load"}

# The enlarged view, shared by every page; it must come before a page's own script, which calls it. A page's script
# must not declare NOTE, Z, ZT, zoom, unzoom, refRow, zoomRef, nameBox or nameButton again (one global scope: a second
# const is an error).
_ZOOM = """<style>
.zoom{position:fixed;inset:0;z-index:50;background:rgba(0,0,0,.9);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;padding:8px;cursor:zoom-out}
.zoom[hidden]{display:none}
.zoom img{width:96vw;height:calc(100vh - 96px);object-fit:contain}
.zbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:center;color:#eee;font-size:14px;cursor:default}
.zbar button{padding:6px 12px;font-size:14px;border-radius:6px;border:1px solid #888;background:#222;color:#eee;cursor:pointer}
.zerr{color:#f87171}
img.zoomable,.ref img,.refs img,#pic,.panel button img{cursor:zoom-in}
img.removed{opacity:.35;outline:3px dashed var(--bad);outline-offset:1px}
.linkish{background:none;border:0;color:var(--accent);cursor:pointer;font-size:12px;padding:0 4px;white-space:nowrap}
.namebox{display:inline-flex;gap:4px;align-items:center}.namebox input{width:10em;font-size:14px}
.rp{display:inline-flex;flex-direction:column;align-items:center;gap:1px}.rp small{font-size:11px;color:var(--muted);line-height:1.1}
</style>
<div class="zoom" id="zoom" hidden><img id="zimg" alt="enlarged picture"><div class="zbar"><span id="zcap"></span>
<span id="zact"></span><button id="zclose">Close (Esc)</button></div></div>
<script>
const ZT = Object.assign({}, """ + json.dumps(ZOOM_TEXT_EN, ensure_ascii=False) + """, window.ZOOM_TEXT || {});
const NOTE = ZT.note;  // a reference picture the board named: nobody checked it
const Z = {open: false};
// The previous picture is cleared first, and the buttons wait for this one: a browser keeps showing the old picture
// until the new one loads, and nobody may act on a picture they never saw.
function zoom(src, cap, extra){ const im = document.getElementById("zimg"), c = document.getElementById("zcap");
  const buttons = extra ? (extra.tagName === "BUTTON" ? [extra] : [...extra.querySelectorAll("button")]) : [];
  buttons.forEach(b => b.disabled = true); im.removeAttribute("src"); im.style.visibility = "hidden"; c.textContent = cap || "";
  im.onload = () => { im.style.visibility = ""; buttons.forEach(b => b.disabled = false); };
  im.onerror = () => { c.textContent = (cap || "") + ZT.failed; };
  im.src = src; document.getElementById("zact").replaceChildren(...(extra ? [extra] : []));
  document.getElementById("zoom").hidden = false; Z.open = true; document.getElementById("zclose").focus(); }  // focus: Enter must not press a button behind
function unzoom(){ document.getElementById("zoom").hidden = true; Z.open = false; }
document.getElementById("zclose").textContent = ZT.close;
document.getElementById("zclose").onclick = unzoom;
document.getElementById("zoom").addEventListener("click", ev => { if (!ev.target.closest(".zbar")) unzoom(); });  // not a button
document.addEventListener("keydown", ev => { if (Z.open && ev.key === "Escape") unzoom(); });
document.addEventListener("click", ev => { const im = ev.target.closest ? ev.target.closest("img.zoomable") : null;
  if (im) zoom(im.src, im.alt); });
// One person's reference pictures into ``row``: removed ones only while shown; a click opens one enlarged (onPick).
function refRow(row, p, src, shown, toggle, onPick){ const gone = p.removed || [], unconf = p.unconf || [];
  for (let j = 0; j < p.photos; j++) { const out = gone.includes(j); if (out && !shown) continue;
    const im = document.createElement("img"); im.loading = "lazy"; im.alt = "reference picture"; im.src = src(j);
    if (unconf.includes(j)) { im.className = "unconf"; im.title = NOTE; }
    if (out) { im.classList.add("removed"); im.title = ZT.removed; }
    im.onclick = ev => { ev.stopPropagation(); onPick(j); };
    const fig = document.createElement("span"); fig.className = "rp"; fig.appendChild(im);  // the date it was taken, under it
    const d = (p.days || [])[j];
    if (d) { const sm = document.createElement("small"); sm.textContent = /^\\d{4}-\\d{2}-\\d{2}$/.test(d) ? d.slice(5) : d; sm.title = d;
      fig.appendChild(sm); }
    row.appendChild(fig); }
  const note = (cls, text) => { const n = document.createElement("span"); n.className = cls; n.textContent = text; row.appendChild(n); };
  if (unconf.some(j => !gone.includes(j))) note("unconf-note", NOTE);
  if (gone.length >= p.photos) note("muted", ZT.none_left);
  if (gone.length) { const t = document.createElement("button"); t.className = "linkish";
    t.textContent = shown ? ZT.hide : ZT.show.replace("{n}", gone.length); t.onclick = ev => { ev.stopPropagation(); toggle(!shown); };
    row.appendChild(t); } }
// Reference picture j of p, enlarged, with the way to remove it from p's references or put it back. post(change)
// -> a fetch promise answering {removed: [...]}; redraw() repaints the page's rows.
function zoomRef(p, j, src, label, post, redraw){ const out = (p.removed || []).includes(j);
  const box = document.createElement("span"), b = document.createElement("button"), msg = document.createElement("span");
  msg.className = "zerr";
  const who = p.label || p.key;
  b.textContent = out ? "Put it back as " + who + "'s reference" : "Not " + who + ": remove it from the references";
  b.onclick = async () => { b.disabled = true;
    try { const r = await post({ref: p.ref, j: j, removed: !out}); if (!r.ok) throw new Error(await r.text());
      p.removed = (await r.json()).removed; redraw(); zoomRef(p, j, src, label, post, redraw); }
    catch (e) { b.disabled = false; msg.textContent = "Not saved: " + e.message; } };
  box.append(b, " ", msg);
  zoom(src(j), label + " · reference " + (j + 1) + " of " + p.photos + ((p.days || [])[j] ? " · taken " + p.days[j] : "")
    + ((p.unconf || []).includes(j) ? " · " + NOTE : "")
    + (out ? " · removed: not this person" : ""), box); }
// An inline name box after ``anchor``: the person's name typed once, kept on the box (names.json) and shown on every
// page. save(name) -> a fetch promise answering {name, label}; done(answer) repaints the page.
function nameBox(anchor, p, save, done){ if (anchor.parentNode.querySelector(".namebox")) return;
  const box = document.createElement("span"); box.className = "namebox";
  const inp = document.createElement("input"); inp.maxLength = 40; inp.value = p.name || ""; inp.placeholder = "name";
  const ok = document.createElement("button"), no = document.createElement("button"), msg = document.createElement("span");
  ok.textContent = "Save"; no.textContent = "Cancel"; msg.className = "zerr";
  const go = async () => { ok.disabled = true;
    try { const r = await save(inp.value); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.status);
      done(await r.json()); }
    catch (e) { ok.disabled = false; msg.textContent = "Not saved: " + e.message; } };
  ok.onclick = ev => { ev.stopPropagation(); go(); }; no.onclick = ev => { ev.stopPropagation(); box.remove(); };
  inp.onkeydown = ev => { if (ev.key === "Enter") go(); if (ev.key === "Escape") box.remove(); };
  box.append(inp, ok, no, msg); anchor.after(box); inp.focus(); }
function nameButton(onClick){ const b = document.createElement("button"); b.className = "linkish"; b.textContent = "✎ name";
  b.title = "type this person's name: every page shows it"; b.onclick = ev => { ev.stopPropagation(); onClick(b); }; return b; }
</script>"""


def _pct(x):
    return "" if x is None else f"{x:.1%}"


NIGHTS_SHOWN = 14  # nights in the list page's main table: the older ones are folded away
WRONG_PER_PAGE = 20  # wrong names on one page of the list page's paged table

_INDEX_STYLE = """<style>
h3{margin:18px 0 6px}details{margin:8px 0}summary{cursor:pointer}
.todo{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0}
.card{display:block;border:1px solid var(--line);background:var(--card);border-radius:8px;padding:10px 14px;min-width:190px;text-decoration:none;color:var(--fg)}
a.card:hover{border-color:var(--accent)}
.num{display:block;font-size:24px}
.pager{margin:6px 0}
</style>"""


def _wrong_page_number(text: str) -> int:
    """The page number a ``?wrong=`` value asks for: plain digits, else 1. Anything that is not plain digits (a sign, a
    ``1_0``, a space) is 1, and so is 0; a number of any length is read without overflowing (a page past the end is
    the last page: :func:`index_html` clamps)."""
    m = re.fullmatch(r"(-?)([0-9]+)", text)
    if m is None or m.group(1):
        return 1
    return max(1, int(m.group(2).lstrip("0")[:12] or "0"))


KIND_ROWS = (("New names (board left them unnamed)", ("fill", "name")),
             ("Corrections of the board's name", ("correction",)),
             ("Board names the machine agreed with", ("agree",)), ("Confirmed strangers", ("stranger",)),
             ("Nobody we know", ("unknown",)))  # the list page's table "By kind of decision", in this order


def _nz(v) -> str:
    return "" if v is None else str(v)


def _machine_text(names: dict, stranger_of: dict, night: str, x: dict) -> str:
    """What the machine said on a wrong item, for the list page: the person's label, "confirmed stranger N" or
    "nobody we know"."""
    if x.get("kind") == "unknown":
        return "nobody we know"
    if x.get("kind") == "stranger":
        return stranger_of.get((night, x["machine"]), "confirmed stranger")
    return names.get(x["machine"], x["machine"][-6:])


def index_html(store: Store, wrong_page: int = 1) -> str:
    e = html.escape
    rows, tot_via, tot_person, wrong_rows = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), []
    tot_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    typed, merged = store.names(), store.merged()
    names = {}  # person_id -> label
    answer_label: dict[tuple[str, str], str] = {}  # (night, key) -> the label of the person that answer names
    stranger_of: dict[tuple[str, str], str] = {}  # (night, stranger id) -> "confirmed stranger N"
    to_check: list[str] = []  # the nights not yet submitted, newest first (store.nights() is)
    finished = 0  # nights submitted
    for night in store.nights():
        fz, mk = store.frozen(night), store.marks(night)
        names.update({p["person_id"]: person_label(p["key"], _name_of(p, typed)) for p in fz["people"]})
        answer_label.update({(night, p["key"]): person_label(p["key"], _name_of(p, typed)) for p in fz["people"]})
        for st in fz.get("strangers") or []:
            answer_label[(night, st["key"])] = stranger_label(st["key"]).lower()
            stranger_of[(night, st["stranger_id"])] = stranger_label(st["key"]).lower()
        done = bool(mk.get("submitted"))
        if not done:
            to_check.append(night)
        sc = score_night(fz, mk, merged) if done else None
        state = "done" if done else (f"{len(mk.get('answers') or {})} of {len(fz['items'])} answered" if mk.get("answers") else "not started")
        res = (f"<span class=ok>{sc['right']} right</span> · <span class=bad>{sc['wrong']} wrong</span> · "
               f"{sc['cant_tell']} can't tell") if sc else "<span class=muted>shown when done</span>"
        rows.append(f"<tr><td><a href='/n/{e(night)}'>{e(fz['day'])}</a></td><td>{fz['pool']}</td>"
                    f"<td>{sum(1 for it in fz['items'] if it.get('kind') != 'check')}</td><td>{e(state)}</td><td>{res}</td>"
                    f"<td class=muted>{e(mk.get('reviewer') or '')}</td></tr>")
        if sc:
            finished += 1
            for v, (r, w) in sc["per_via"].items():
                tot_via[v][0] += r
                tot_via[v][1] += w
            for p, (r, w) in sc["per_person"].items():
                tot_person[p][0] += r
                tot_person[p][1] += w
            for k, (r, w) in sc["per_kind"].items():
                tot_kind[k][0] += r
                tot_kind[k][1] += w
            for x in sc["wrong_items"]:
                wrong_rows.append((night, fz["day"], x))

    def tally(d, label):
        out = []
        for k, (r, w) in sorted(d.items()):
            n = r + w
            out.append(f"<tr><td>{e(label(k))}</td><td>{r}</td><td>{w}</td><td>{_pct(r / n if n else None)}</td>"
                       f"<td>{_pct(cp_lower(r, n))}</td></tr>")
        return "".join(out) or "<tr><td colspan=5 class=muted>no finished nights yet</td></tr>"

    head = "<tr><th>{}</th><th>right</th><th>wrong</th><th>share right</th><th>at least (97.5 %)</th></tr>"
    nights_head = "<tr><th>night</th><th>decisions</th><th>sample</th><th>status</th><th>result</th><th>reviewer</th></tr>"
    older = rows[NIGHTS_SHOWN:]
    older_html = (f"<details><summary>{len(older)} older night(s)</summary><table>{nights_head}{''.join(older)}</table>"
                  f"</details>") if older else ""

    # the one results line over every finished night: the new names (fill, and "name" of a night drawn before kinds)
    right, wrong = sum(tot_kind[k][0] for k in ("fill", "name")), sum(tot_kind[k][1] for k in ("fill", "name"))
    if not finished:
        results_line = "<p class=muted>no finished nights yet</p>"
    else:
        share = (f" · {_pct(right / (right + wrong))} right · at least {_pct(cp_lower(right, right + wrong))}"
                 if right + wrong else "")
        results_line = (f"<p>New names: <span class=ok>{right} right</span> · <span class=bad>{wrong} wrong</span>"
                        f"{share}</p>")

    def kind_row(label, kinds):
        r, w = sum(tot_kind[k][0] for k in kinds), sum(tot_kind[k][1] for k in kinds)
        if not r + w:
            return f"<tr><td>{label}</td><td colspan=4 class=muted>no answers yet</td></tr>"
        return (f"<tr><td>{label}</td><td>{r}</td><td>{w}</td><td>{_pct(r / (r + w))}</td>"
                f"<td>{_pct(cp_lower(r, r + w))}</td></tr>")

    kinds_html = "".join(kind_row(label, kinds) for label, kinds in KIND_ROWS)

    pages = max(1, -(-len(wrong_rows) // WRONG_PER_PAGE))
    page = min(max(wrong_page, 1), pages)
    shown = wrong_rows[(page - 1) * WRONG_PER_PAGE:page * WRONG_PER_PAGE]
    wrong_html = "".join(
        f"<tr><td><a href='/n/{e(night)}'>{e(day)}</a></td><td><img class=zoomable loading=lazy alt='{e(day)}' "
        f"src='/img/{e(night)}/{x['i']}' style='height:120px'></td>"
        f"<td>machine: {e(_machine_text(names, stranger_of, night, x))}<br>answer: "
        f"{e(answer_label.get((night, x['answer']), x['answer']))}</td>"
        f"<td class=muted>{e(str(x['via']))} face {e(_nz(x['face_sim']))} body {e(_nz(x['body_sim']))}</td></tr>"
        for night, day, x in shown) or "<tr><td class=muted>none</td></tr>"
    pager = ""
    if pages > 1:
        newer = f"<a href='/?wrong={page - 1}#wrong'>← newer</a> · " if page > 1 else ""
        later = f" · <a href='/?wrong={page + 1}#wrong'>older →</a>" if page < pages else ""
        pager = f"<p class=pager>{newer}page {page} of {pages}{later}</p>"

    left = sum(len(v) for v in store.fix_todo().values())
    gone = sum(len(v) for v in store.removed().values())
    gone_html = (f"<p class=muted>{gone} reference picture(s) removed as not showing their person. Open a night to "
                 f"see them or put them back.</p>") if gone else ""
    names_err = store.names_error()
    if names_err:  # the pages show keys instead; never a silent loss of the names
        gone_html += f"<p class=bad>{e(names_err)}. Names are not shown until it is fixed.</p>"
    cards = []
    if to_check:
        cards.append(f"<a class=card href='/n/{e(to_check[0])}'><b class=num>{len(to_check)}</b> night(s) to check</a>")
    elif rows:
        cards.append("<div class=card><b class=num>0</b> nights to check: all done</div>")
    cards.append(f"<a class=card href='/fix'><b class=num>{left}</b> picture(s) to review</a>")
    cards.append(store.new.index_line())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Nightly name check</title>{_STYLE}{_INDEX_STYLE}</head>
<body><main>{_ZOOM}<h2>Nightly name check</h2>
<p class=muted>A random sample of each night's machine decisions, of every kind (new names, corrections, agreed names,
confirmed strangers, "nobody we know"): say who each picture shows, and the page measures how often the machine is right.</p>
<details><summary>How it works</summary>
<p class=muted>Each night, a random sample covering every kind of decision the machine made: new names, corrections of the
board's name, names it agreed with, confirmed strangers and "nobody we know" (labels are still hidden in the app). The page
does not say which kind a picture is: it measures how often the machine is right.
Open a night, say who each picture shows, then press "I'm done". Results appear only after that.
Click any picture to see it larger.</p>
<p class=muted>"At least" is the one-sided 97.5 % lower bound: with 0 wrong it reaches 98 % only after 183 answers.</p>
</details>
<h3>To do</h3>
<div class=todo>{''.join(cards)}</div>{gone_html}
<h3>Results</h3>{results_line}
<h4>By kind of decision</h4><table>{head.format('kind of decision')}{kinds_html}</table>
<details><summary>By how the name was made, and by person</summary>
<h4>All finished nights, by how the name was made</h4><table>{head.format('via')}{tally(tot_via, lambda k: k)}</table>
<h4>By the person the machine named</h4><table>{head.format('person')}{tally(tot_person, lambda k: names.get(k, k[-6:]))}</table>
</details>
<h3>Nights</h3>
<table>{nights_head}{''.join(rows[:NIGHTS_SHOWN])}</table>{older_html}
<h3 id=wrong>Wrong names ({len(wrong_rows)})</h3>{pager}<table>{wrong_html}</table>{pager}
</main></body></html>"""


def _js(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def night_html(night: str, data: dict) -> str:
    return _NIGHT.replace("__DATA__", _js(data)).replace("__NIGHT__", _js(night))


_NIGHT = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Name check</title>""" + _STYLE + """
<style>
.refs{display:flex;flex-direction:column;gap:6px;border-bottom:1px solid var(--line);padding-bottom:8px}
.ref{display:flex;gap:6px;align-items:center;overflow-x:auto}.ref b{min-width:9em}.ref img{height:84px;border-radius:4px}
.stage{display:flex;gap:20px;flex-wrap:wrap;margin-top:12px}.stage img{max-height:420px;max-width:100%;border-radius:6px;background:#888}
.choices button{display:block;width:100%;text-align:left;margin:4px 0;padding:8px 12px;font-size:15px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.choices button.on{outline:3px solid var(--accent)}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:8px}
#status.bad{color:var(--bad)}
</style></head><body><main>""" + _ZOOM + """
<div class="bar"><a href="/">← all nights</a><b id="title"></b><span id="progress"></span>
<label class="muted">Your name <input id="reviewer" maxlength="40" style="width:9em"></label><span id="status" class="muted"></span></div>
<p class="muted">Compare each picture with the reference pictures below and pick who it is. If it shows two people, answer
for the main one. Keys: 1–9 pick one of the numbered choices, o = someone else, x = can't tell, ← → move. Click any
picture to see it larger. A reference picture that doesn't show its person can be removed from there.</p>
<div class="refs" id="refs"></div>
<div class="stage"><div><img id="pic" alt="picture"></div><div class="choices" id="choices" style="min-width:16em"></div></div>
<div class="bar"><button id="prev">← Back</button><button id="next">Next →</button><button id="done">I'm done</button></div>
<script>
const D = __DATA__, NIGHT = __NIGHT__;
let marks = {answers:{}, seen:[], failed:[], submitted:false, reviewer:""}, loaded = false, cur = 0, timer = null, pending = false;
let dirty = {}, chain = Promise.resolve();  // dirty: the answers given here and not saved yet; chain: saves go one after another
const seen = new Set(), failed = new Set();
const $ = id => document.getElementById(id);
$("title").textContent = "Night " + D.day;
const shownRemoved = new Set();  // people whose removed reference pictures are shown
const refSrc = p => j => "/ref/" + NIGHT + "/" + p.ref + "/" + j;
const post = what => change => fetch("/n/" + NIGHT + "/" + what, {method: "POST",
  headers: {"Content-Type": "application/json", "X-Review": "1"},
  body: JSON.stringify(Object.assign({reviewer: $("reviewer").value}, change))});
const postRef = post("refs"), postName = post("name");
const named = p => a => { p.name = a.name; p.label = a.label; drawRefs(); drawChoices(); };
const STR = D.strangers || [];  // confirmed strangers: extra choices after the people, with pictures but no name or remove button
const strSrc = s => j => "/sref/" + NIGHT + "/" + s.sref + "/" + j;
const entries = () => D.people.map(p => ({v: p.key, label: p.label})).concat(STR.map(s => ({v: s.key, label: s.label})));
function drawRefs(){ $("refs").replaceChildren();
  D.people.forEach((p, i) => { const row = document.createElement("div"); row.className = "ref";
    const b = document.createElement("b"); b.textContent = (i + 1) + ". " + p.label; row.appendChild(b);
    row.appendChild(nameButton(btn => nameBox(btn, p, name => postName({ref: p.ref, name: name}), named(p))));
    refRow(row, p, refSrc(p), shownRemoved.has(i), on => { if (on) shownRemoved.add(i); else shownRemoved.delete(i); drawRefs(); },
      j => zoomRef(p, j, refSrc(p), b.textContent, postRef, drawRefs));
    $("refs").appendChild(row); });
  STR.forEach((s, i) => { const row = document.createElement("div"); row.className = "ref";
    const b = document.createElement("b"); b.textContent = (D.people.length + i + 1) + ". " + s.label; row.appendChild(b);
    refRow(row, s, strSrc(s), false, () => {}, j => zoom(strSrc(s)(j), b.textContent + " · picture " + (j + 1) + " of " + s.photos
      + ((s.days || [])[j] ? " · taken " + s.days[j] : "")));
    $("refs").appendChild(row); }); }
drawRefs();
$("pic").onclick = () => { if (seen.has(cur)) zoom($("pic").src, "Picture " + (cur + 1) + " of " + D.n); };
function drawChoices(){ $("choices").replaceChildren();
  entries().map((c, i) => ({v: c.v, label: (i + 1) + ". " + c.label}))
    .concat([{v: "other", label: STR.length ? "o. Someone else (none of these)" : "o. Stranger or someone else"},
      {v: "cant_tell", label: "x. Can't tell"}])
    .forEach(c => { const b = document.createElement("button"); b.textContent = c.label; b.dataset.v = c.v;
      b.classList.toggle("on", marks.answers[String(cur)] === c.v);
      b.onclick = () => { b.blur(); answer(c.v); }; $("choices").appendChild(b); }); }  // blur: Enter must not repeat it
drawChoices();
function status(t, bad){ $("status").textContent = t; $("status").className = bad ? "bad" : "muted"; }
function progress(){ $("progress").textContent = "Picture " + (cur + 1) + " of " + D.n + " · " + Object.keys(marks.answers).length + " answered"; }
function show(){ const pic = $("pic"), i = cur;  // i: a late load of an earlier picture must not mark this one
  pic.onload = () => { if (i === cur) { seen.add(i); failed.delete(i); } };
  pic.onerror = () => { if (i === cur) { if (!seen.has(i)) failed.add(i); status("Picture " + (i + 1) + " did not load", true); } };
  pic.src = "/img/" + NIGHT + "/" + cur;
  refresh(); }
function refresh(){ document.querySelectorAll(".choices button").forEach(b => b.classList.toggle("on", marks.answers[String(cur)] === b.dataset.v));
  progress(); }
function answer(v){ if (!loaded) { status("Still loading saved answers…", true); return; }
  if (!seen.has(cur)) { status("Wait for the picture to show before answering", true); return; }
  marks.answers[String(cur)] = v; dirty[String(cur)] = v; queue(); if (cur < D.n - 1) { cur++; } show(); }
function queue(){ pending = true; clearTimeout(timer); timer = setTimeout(save, 400); }
// A save sends only the answers given on this page since the last one; the server adds them to what other pages saved.
function save(){ chain = chain.then(saveNow, saveNow); return chain; }
async function saveNow(){ if (!loaded) return false; const sent = Object.assign({}, dirty);
  const body = {answers: sent, seen: [...seen], failed: [...failed], submitted: marks.submitted, reviewer: $("reviewer").value};
  try { const r = await fetch("/n/" + NIGHT + "/marks", {method: "POST", headers: {"Content-Type": "application/json", "X-Review": "1"}, body: JSON.stringify(body)});
    if (!r.ok) throw new Error(await r.text());
    const m = await r.json();
    for (const k of Object.keys(sent)) if (dirty[k] === sent[k]) delete dirty[k];  // answered again meanwhile: still to send
    for (const k of Object.keys(m.answers || {})) if (!(k in dirty)) marks.answers[k] = m.answers[k];  // saved from another page
    if (m.submitted) marks.submitted = true;
    pending = Object.keys(dirty).length > 0; refresh(); status("Saved"); return true; }
  catch (e) { status("Not saved: " + e.message, true); return false; } }
$("prev").onclick = () => { if (cur > 0) { cur--; show(); } };
$("next").onclick = () => { if (cur < D.n - 1) { cur++; show(); } };
$("done").onclick = () => { const left = D.n - Object.keys(marks.answers).length;
  if (left && !confirm(left + " picture(s) have no answer. Finish anyway?")) return;
  marks.submitted = true; clearTimeout(timer); save().then(ok => { if (ok) location.href = "/"; }); };
$("reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("reviewer").value); } catch (e) {} queue(); };
try { $("reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
document.addEventListener("keydown", ev => { if (Z.open || ev.target.tagName === "INPUT") return; const k = ev.key.toLowerCase();
  if (k === "arrowleft") return $("prev").onclick(); if (k === "arrowright") return $("next").onclick();
  if (/^[1-9]$/.test(k) && entries()[+k - 1]) return answer(entries()[+k - 1].v);
  if (k === "o") return answer("other"); if (k === "x") return answer("cant_tell"); });
window.addEventListener("beforeunload", ev => { if (pending) { ev.preventDefault(); ev.returnValue = ""; } });
fetch("/n/" + NIGHT + "/marks").then(r => r.json()).then(m => { marks = m; marks.answers = m.answers || {};
  (m.seen || []).forEach(i => seen.add(i)); if (!$("reviewer").value) $("reviewer").value = m.reviewer || "";
  loaded = true; cur = Math.min(Object.keys(marks.answers).length, D.n - 1); show();
  if (m.submitted) status("This night is marked done; changes still save."); })
  .catch(() => status("Could not load saved answers; reload the page", true));
show();
</script></main></body></html>"""


def fix_index_html(store: Store) -> str:
    from .corrections import BATCH, list_summary
    e = html.escape
    people, typed = store.fix_people(), store.names()
    todo = sorted(store.fix_todo().items(), key=lambda kv: (-len(kv[1]), kv[0]))
    sm = list_summary(store.root)
    rows = "".join(f"<tr><td>{e(_label(people, pid, typed))}</td><td>{len(v)}</td><td>{-(-len(v) // BATCH)}</td>"
                   f"<td><a href='/fix/p/{e(pid)}'>review the next {min(BATCH, len(v))}</a></td></tr>" for pid, v in todo)
    closed = " · ".join(f"{e(k)} {n}" for k, n in sm["closed"].items()) or "none yet"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Correction list</title>{_STYLE}</head>
<body><main><p><a href="/">← nightly name check</a></p><h2>Correction list</h2>
<p class=muted>Pictures where the machine names someone other than a name nobody confirmed: the camera's, or a
staff name nobody looked at. A batch shows up to {BATCH} pictures the machine named as one person, under that
person's reference pictures. Tap any picture that isn't that person and say who it is. A picture you saw and left
alone confirms the machine's name; one that never reached your screen stays on the list.</p>
<p class=muted>Answers stay on this box. They close the picture at the next nightly update, and the job learns from
them. The names in the app don't change. They never count toward the nightly check's accuracy: these pictures are
chosen for disagreeing, not drawn at random.</p>
<table><tr><th>the machine says</th><th>to review</th><th>batches</th><th></th></tr>
{rows or "<tr><td colspan=4 class=muted>nothing to review</td></tr>"}</table>
<p class=muted>Answered, leaving at the next nightly update: {sm['answered']} · waiting for a check page: {sm['held']}
· closed so far: {closed}</p>
</main></body></html>"""


def fix_batch_html(data: dict) -> str:
    return _FIX.replace("__DATA__", _js(data))


_FIX = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Correction batch</title>""" + _STYLE + """
<style>
.refs{display:flex;gap:6px;align-items:center;overflow-x:auto;border-bottom:1px solid var(--line);padding-bottom:8px}
.refs img{height:96px;border-radius:4px}
.grid{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 96px}
.tile{position:relative;width:150px;margin:0;cursor:pointer;border:3px solid transparent;border-radius:8px;padding:2px}
.zbtn{position:absolute;top:6px;right:6px;padding:2px 6px;font-size:14px;border:0;border-radius:4px;background:rgba(0,0,0,.55);color:#fff;cursor:zoom-in}
.tile img{width:100%;height:200px;object-fit:contain;background:#888;border-radius:5px;display:block}
.tile figcaption{font-size:12px;color:var(--muted);min-height:2.6em}
.tile.marked{border-color:var(--bad)}.tile.marked figcaption{color:var(--bad)}
.panel{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:10px 16px;max-height:55vh;overflow:auto}
.panel button{display:flex;gap:6px;align-items:center;width:100%;text-align:left;margin:4px 0;padding:6px 10px;font-size:15px;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;cursor:pointer}
.panel button img{height:48px;border-radius:3px}
.foot{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:10px 16px}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#status.bad{color:var(--bad)}
</style></head><body><main>""" + _ZOOM + """
<div class="bar"><a href="/fix">← correction list</a><b id="title"></b><span id="left" class="muted"></span>
<label class="muted">Your name <input id="reviewer" maxlength="40" style="width:9em"></label><span id="status" class="muted"></span></div>
<p class="muted">The machine says every picture below shows <b id="who"></b>. Compare them with the reference
pictures. Tap a picture that doesn't, and say who it is. Pictures you saw and left alone confirm the name. A
picture counts as seen once it has loaded and stayed at least half on screen for a moment; the rest stay on the list.
🔍 on a picture shows it larger. Click a reference picture to see it larger, and remove it there if it doesn't show
its person.</p>
<div class="refs" id="refs"></div>
<div class="grid" id="grid"></div>
<div class="panel" id="panel" hidden><div class="bar"><b id="ptitle"></b><button id="pclose" style="width:auto">close</button></div><div id="pchoices"></div></div>
<div class="foot" id="foot"><div class="bar"><button id="submit"></button></div></div>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const marks = {}, seen = new Set(), loaded = new Set(), vis = new Set(), timers = {};
let open = null, saving = false, meShown = false;
const label = p => p.label || p.key;
function drawWho(){ $("title").textContent = D.label; $("who").textContent = D.label;
  document.querySelectorAll(".tile").forEach(caption); }
$("left").textContent = D.left + " to review for this person";
function status(t, bad){ $("status").textContent = t; $("status").className = bad ? "bad" : "muted"; }
const fixSrc = p => j => "/fixref/" + p.ref + "/" + j;
const post = what => change => fetch("/fix/" + what, {method: "POST", headers: {"Content-Type": "application/json", "X-Review": "1"},
  body: JSON.stringify(Object.assign({reviewer: $("reviewer").value, built_at: D.built_at}, change))});
const postRef = post("refs"), postName = post("name");
if (D.me) $("who").after(nameButton(btn => nameBox(btn, D.me, name => postName({ref: D.me.ref, name: name}),
  a => { D.me.name = a.name; D.me.label = D.label = a.label; drawWho(); btn.parentNode.querySelector(".namebox").remove(); })));
const zoomPerson = (p, j) => zoomRef(p, j, fixSrc(p), label(p), postRef, () => { drawMe(); if (open) pick(open); });
function drawMe(){ $("refs").replaceChildren();
  if (D.me) refRow($("refs"), D.me, fixSrc(D.me), meShown, on => { meShown = on; drawMe(); }, j => zoomPerson(D.me, j));
  else { const m = document.createElement("span"); m.className = "muted"; m.textContent = "No reference pictures for this person."; $("refs").appendChild(m); } }
drawMe();
const choices = D.people.map(p => ({v: p.key, text: "It's " + label(p), p}))
  .concat([{v: "other", text: "Someone else, or a stranger"}, {v: "cant_tell", text: "Can't tell"}]);
const answerText = v => { const c = choices.find(c => c.v === v); return c ? c.text : v; };
function update(){ const marked = Object.keys(marks).length, ok = [...seen].filter(s => !(s in marks)).length;
  const b = $("submit"); b.disabled = saving || seen.size === 0;
  b.textContent = "Submit: " + ok + " confirmed · " + marked + " marked · " + (D.items.length - seen.size) + " not seen (stay on the list)"; }
function caption(tile){ const sid = tile.dataset.sid, c = tile.querySelector("figcaption");
  tile.classList.toggle("marked", sid in marks);
  c.textContent = sid in marks ? "Not " + D.label + ": " + answerText(marks[sid]) : (seen.has(sid) ? "seen" : ""); }
function arm(sid, tile){ if (seen.has(sid) || timers[sid] || !vis.has(sid) || !loaded.has(sid) || document.visibilityState !== "visible") return;
  timers[sid] = setTimeout(() => { delete timers[sid];
    if (vis.has(sid) && loaded.has(sid) && document.visibilityState === "visible") { seen.add(sid); caption(tile); update(); } }, 600); }
const tiles = {};
const io = new IntersectionObserver(entries => { for (const en of entries) { const sid = en.target.dataset.sid;
  if (en.intersectionRatio >= 0.5) { vis.add(sid); arm(sid, en.target); }
  else { vis.delete(sid); clearTimeout(timers[sid]); delete timers[sid]; } } }, {threshold: [0, 0.5, 1]});
document.addEventListener("visibilitychange", () => { for (const sid of vis) arm(sid, tiles[sid]); });
D.items.forEach(sid => { const f = document.createElement("figure"); f.className = "tile"; f.dataset.sid = sid;
  const im = document.createElement("img"); im.alt = "picture";
  im.onload = () => { loaded.add(sid); arm(sid, f); };
  im.onerror = () => { f.querySelector("figcaption").textContent = "did not load"; };
  im.src = "/fiximg/" + encodeURIComponent(sid);
  const zb = document.createElement("button"); zb.className = "zbtn"; zb.type = "button"; zb.textContent = "🔍"; zb.title = "see it larger";
  zb.onclick = ev => { ev.stopPropagation(); const m = document.createElement("button"); m.textContent = "Not " + D.label + "? Say who it is";
    m.onclick = () => { unzoom(); pick(sid); }; zoom(im.src, "The machine says: " + D.label, m); };
  f.appendChild(im); f.appendChild(zb); f.appendChild(document.createElement("figcaption"));
  f.onclick = () => pick(sid); tiles[sid] = f; $("grid").appendChild(f); io.observe(f); });
function pick(sid){ if (!seen.has(sid)) { status("Let the picture show for a moment first", true); return; }
  open = sid; $("ptitle").textContent = "Not " + D.label + "? Who is it?"; $("pchoices").innerHTML = "";
  const all = choices.concat(sid in marks ? [{v: null, text: "It is " + D.label + " after all (clear the mark)"}] : []);
  all.forEach(c => { const b = document.createElement("button"); const t = document.createElement("span"); t.textContent = c.text; b.appendChild(t);
    if (c.p) [...Array(c.p.photos).keys()].filter(j => !(c.p.removed || []).includes(j)).slice(0, 3).forEach(j => {
      const im = document.createElement("img"); im.src = fixSrc(c.p)(j); im.alt = "reference picture";
      if ((c.p.unconf || []).includes(j)) { im.className = "unconf"; im.title = NOTE; }
      im.onclick = ev => { ev.stopPropagation(); zoomPerson(c.p, j); }; b.appendChild(im); });
    b.onclick = () => { if (c.v === null) delete marks[open]; else marks[open] = c.v; caption(tiles[open]); closePanel(); update(); };
    $("pchoices").appendChild(b); });
  $("panel").hidden = false; $("foot").hidden = true; }
function closePanel(){ open = null; $("panel").hidden = true; $("foot").hidden = false; }
$("pclose").onclick = closePanel;
$("submit").onclick = async () => { if (saving || seen.size === 0) return; saving = true; update();
  try { const r = await fetch("/fix/p/" + encodeURIComponent(D.machine), {method: "POST",
      headers: {"Content-Type": "application/json", "X-Review": "1"},
      body: JSON.stringify({seen: [...seen], marks: marks, reviewer: $("reviewer").value})});
    if (!r.ok) throw new Error(await r.text());
    for (const k of Object.keys(marks)) delete marks[k];
    status("Saved"); location.reload(); }
  catch (e) { saving = false; update(); status("Not saved: " + e.message, true); } };
$("reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("reviewer").value); } catch (e) {} };
try { $("reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
window.addEventListener("beforeunload", ev => { if (Object.keys(marks).length && !saving) { ev.preventDefault(); ev.returnValue = ""; } });
if (!D.items.length) { const m = document.createElement("p"); m.className = "muted"; m.textContent = "Nothing left to review for this person.";
  $("grid").appendChild(m); $("foot").hidden = true; }
drawWho();
update();
</script></main></body></html>"""
