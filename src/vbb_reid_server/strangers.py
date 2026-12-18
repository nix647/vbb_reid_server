"""Confirmed unregistered people in the nightly run (docs/DESIGN_nightly_regroup.md, "Confirmed strangers in the
nightly run (#175)").

A reviewer judges the groups of the new-people preview (``newpeople_page.py``). ``confirm`` (by hand, ``newpeople-confirm``)
turns the answers into a registry of fixed people, each with an id and the face vectors the reviewer saw. ``night`` (the
nightly run) lets the day's unnamed pictures join those people (``newpeople.assign``, rule N12), retires a person once
humans name their pictures as somebody on the list (N14), and returns the backend rows that label the joined pictures as
"stranger S". It also returns the night's "nobody we know" calls (N15), with or without a registry. ``report`` reads the
run's records back as counts.

The registry is ``<verify root>/newpeople/strangers.json``. It is never written over when it cannot be read, and a change
is always read, applied and written inside one lock on ``strangers.lock``. Logs and reports hold counts and the last 4
characters of a stranger's id, never a person id, a sighting id or a link.
"""

from __future__ import annotations

import base64
import copy
import fcntl
import json
import math
import os
import re
import secrets
import shutil
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import verify
from .newpeople import Params, Stranger, assign, unknown
from .newpeople_page import DIR_NAME, MARKS_FILE, PREVIEW_FILE, _night_inputs, window_faces

REGISTRY_FILE = "strangers.json"
LOCK_FILE = "strangers.lock"
PREV_FILE = "strangers.json.prev"  # the registry as it was before the last write
VERSION = 1
STATUSES = ("active", "withdrawn", "retired")
RETIRE_MIN = 3  # N14: a person's pictures a stranger's look-alikes need at least this many of ...
_ID = re.compile(r"m_[0-9a-f]{12}")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


# ------------------------------------------------------------------------------------------------ the registry --
def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _encode(matrix) -> str:
    """Rows of numbers as base64 of float32 little-endian."""
    return base64.b64encode(np.ascontiguousarray(matrix, dtype="<f4").tobytes()).decode("ascii")


def _decode(text, n: int, dim: int) -> np.ndarray:
    """``n`` x ``dim`` float32 numbers from ``_encode``'s text; ``ValueError`` when the text is not base64, its length is
    not exactly ``n * dim`` numbers, or a number is not finite."""
    if not isinstance(text, str):
        raise ValueError("vectors is not text")
    try:
        raw = base64.b64decode(text.encode("ascii"), validate=True)
    except ValueError:
        raise ValueError("vectors is not base64") from None
    if len(raw) != n * dim * 4:
        raise ValueError(f"vectors hold {len(raw)} bytes, {n} x {dim} numbers need {n * dim * 4}")
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    m = np.frombuffer(raw, dtype="<f4").reshape(n, dim).astype(np.float32)
    if not np.isfinite(m).all():
        raise ValueError("vectors hold a number that is not finite")
    return m


def _check(data, where: str) -> dict:
    """``data`` when it is exactly the registry's shape, else ``ValueError`` naming ``where`` (no id beyond its tail)."""
    def bad(why: str):
        raise ValueError(f"{where} is damaged: {why}")

    if not isinstance(data, dict):
        bad("it is not an object")
    if type(data.get("version")) is not int or data["version"] != VERSION:
        bad(f"its version is not {VERSION}")
    for key in ("facility_id", "face_model_id"):
        if not isinstance(data.get(key), str) or not data[key]:
            bad(f"{key} is not a text")
    dim = data.get("dim")
    if type(dim) is not int or dim < 1:
        bad("dim is not a positive whole number")
    if not isinstance(data.get("strangers"), list):
        bad("strangers is not a list")
    seen: set[str] = set()
    for k, s in enumerate(data["strangers"], 1):
        if not isinstance(s, dict):
            bad(f"stranger {k} is not an object")
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID.fullmatch(sid):
            bad(f"stranger {k} has no valid id")
        if sid in seen:
            bad(f"the id ending {sid[-4:]} repeats")
        seen.add(sid)
        if s.get("status") not in STATUSES:
            bad(f"stranger {k} has a status that is not one of {', '.join(STATUSES)}")
        if not _number(s.get("created_at")):
            bad(f"stranger {k} has no creation time")
        if s.get("retired_at") is not None and not _number(s["retired_at"]):
            bad(f"stranger {k} has a retired_at that is not a number")
        if s.get("named_as") is not None and not isinstance(s["named_as"], str):
            bad(f"stranger {k} has a named_as that is not a text")
        if not isinstance(s.get("sources"), list):
            bad(f"stranger {k} has no list of sources")
        for src in s["sources"]:
            if not isinstance(src, dict) or type(src.get("built_at")) is not int:
                bad(f"stranger {k} has a source without a build time")
            if not isinstance(src.get("groups"), list) or any(type(g) is not int or g < 0 for g in src["groups"]):
                bad(f"stranger {k} has a source whose groups are not group numbers")
            seeds = src.get("seeds")
            if not isinstance(seeds, list) or any(
                    not isinstance(x, dict) or not isinstance(x.get("sighting_id"), str) or not x["sighting_id"]
                    or not isinstance(x.get("day"), str) for x in seeds):
                bad(f"stranger {k} has a source whose seeds are not pictures")
            try:
                _decode(src.get("vectors"), len(seeds), dim)
            except ValueError as e:
                bad(f"stranger {k}: {e}")
    return data


def load(verify_root) -> dict | None:
    """The registry; None when its file is missing. A file that cannot be read, is not JSON or is not exactly the shape
    of the design doc raises ``ValueError`` naming it: a damaged registry is never written over."""
    where = f"{DIR_NAME}/{REGISTRY_FILE}"
    try:
        text = (Path(verify_root) / DIR_NAME / REGISTRY_FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise ValueError(f"{where} is not readable ({e.__class__.__name__})") from None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError(f"{where} is damaged: it is not JSON") from None
    return _check(data, where)


@contextmanager
def _locked(folder: Path):
    """An exclusive lock on ``strangers.lock`` for the whole of a read-change-write; closing the file releases it."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / LOCK_FILE, "a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield


def _save(folder: Path, reg: dict) -> None:
    """The old file is copied to ``strangers.json.prev`` (a temporary file, then a swap), then the new one is written
    whole or not at all. Called inside ``_locked`` only."""
    live = folder / REGISTRY_FILE
    if live.exists():
        tmp = folder / (PREV_FILE + ".tmp")
        try:
            shutil.copyfile(live, tmp)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, folder / PREV_FILE)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    verify._atomic_json(live, reg)


def _vectors(reg: dict, st: dict) -> np.ndarray:
    """All the stranger's vectors, its sources in build order (rows in each source's seeds order)."""
    parts = [_decode(src["vectors"], len(src["seeds"]), reg["dim"])
             for src in sorted(st["sources"], key=lambda s: s["built_at"])]
    return np.concatenate(parts) if parts else np.zeros((0, reg["dim"]), dtype=np.float32)


def _centroid(matrix) -> np.ndarray | None:
    """The rows scaled to length 1, summed and scaled to length 1; None when there is no usable row or they cancel out."""
    m = np.asarray(matrix, dtype=np.float64)
    if len(m) == 0:
        return None
    n = np.linalg.norm(m, axis=1)
    ok = n > 0
    if not ok.any():
        return None
    s = (m[ok] / n[ok][:, None]).sum(axis=0)
    length = float(np.linalg.norm(s))
    return s / length if length > 1e-12 else None


# ------------------------------------------------------------------------------------------------ N13: confirm --
def _json_object(path: Path, name: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{DIR_NAME}/{name} is missing") from None
    except (OSError, ValueError, RecursionError):
        raise ValueError(f"{DIR_NAME}/{name} is not readable JSON") from None
    if not isinstance(data, dict):
        raise ValueError(f"{DIR_NAME}/{name} is not an object")
    return data


def _read_build(verify_root) -> tuple[dict, dict]:
    """(the preview, the saved answers of its groups); ``ValueError`` when either is missing or damaged or the answers
    belong to another build of the groups."""
    folder = Path(verify_root) / DIR_NAME
    preview, marks = _json_object(folder / PREVIEW_FILE, PREVIEW_FILE), _json_object(folder / MARKS_FILE, MARKS_FILE)
    if type(preview.get("built_at")) is not int:
        raise ValueError(f"{DIR_NAME}/{PREVIEW_FILE} has no build time")
    if not isinstance(preview.get("groups"), list) or not all(isinstance(g, dict) for g in preview["groups"]):
        raise ValueError(f"{DIR_NAME}/{PREVIEW_FILE} has no list of groups")
    if not isinstance(marks.get("groups"), dict):
        raise ValueError(f"{DIR_NAME}/{MARKS_FILE} is damaged (its groups are not an object)")
    if marks.get("built_at") != preview["built_at"] or type(marks.get("built_at")) is not int:
        raise ValueError(f"{DIR_NAME}/{MARKS_FILE} belongs to another build of the groups than {PREVIEW_FILE}")
    return preview, marks["groups"]


def _people(preview: dict, answers: dict) -> tuple[list[dict], list[dict]]:
    """N13, the first half: who is a confirmed new person. -> (people, skipped); a person is ``{"groups": [0-based group
    numbers], "seeds": [(sighting id, day)]}``. Groups joined along every ``same_as`` answer are one candidate; it is
    confirmed when every group in it is ``one == "yes"``, every ``who`` is ``new`` or absent and one is ``new``. A skipped
    candidate carries the first reason that applies: bad_link, not_one_person, listed, cant, no_answer. A single group
    nobody answered, and nobody links to, is not reported."""
    groups = preview["groups"]
    n = len(groups)
    given = []
    for g in range(n):
        a = answers.get(str(g))
        given.append(a if isinstance(a, dict) else {})
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    broken: set[int] = set()
    linked: set[int] = set()
    for g, a in enumerate(given):
        to = a.get("same_as")
        if to is None:
            continue
        linked.add(g)
        if type(to) is int and 0 <= to < n and to != g:
            linked.add(to)
            parent[find(g)] = find(to)
        else:
            broken.add(g)
    sets: dict[int, list[int]] = {}
    for g in range(n):
        sets.setdefault(find(g), []).append(g)
    people, skipped = [], []
    for comp in sorted(sets.values(), key=min):
        a = [given[g] for g in comp]
        if len(comp) == 1 and comp[0] not in linked and all(x.get("one") is None and x.get("who") is None for x in a):
            continue
        whos = [x.get("who") for x in a]
        if any(g in broken for g in comp):
            why = "bad_link"
        elif any(x.get("one") != "yes" for x in a):
            why = "not_one_person"
        elif any(w is not None and w not in ("new", "cant") for w in whos):
            why = "listed"
        elif any(w == "cant" for w in whos):
            why = "cant"
        elif not any(w == "new" for w in whos):
            why = "no_answer"
        else:
            why = None
        if why:
            skipped.append({"groups": comp, "why": why})
            continue
        seeds, seen = [], set()
        for g in comp:  # the shown seeds nobody marked as not this person, each picture once
            pics = groups[g].get("pictures")
            wrong = given[g].get("wrong")
            wrong = {j for j in wrong if type(j) is int} if isinstance(wrong, list) else set()
            for j, p in enumerate(pics if isinstance(pics, list) else []):
                if not isinstance(p, dict) or p.get("seed") is not True or j in wrong:
                    continue
                sid, day = p.get("sighting_id"), p.get("day")
                if isinstance(sid, str) and sid and isinstance(day, str) and sid not in seen:
                    seen.add(sid)
                    seeds.append((sid, day))
        people.append({"groups": comp, "seeds": seeds})
    return people, skipped


def _clean(vec) -> np.ndarray | None:
    """A float32 vector for the registry; None when it is not 1-D, is empty or has length 0, or is not finite."""
    try:
        a = np.asarray(vec, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or not float(np.linalg.norm(a)) > 0:
        return None
    f = a.astype(np.float32)
    return f if np.isfinite(f).all() else None


def _token() -> str:
    return secrets.token_hex(6)


def _tail(sid: str) -> str:
    return sid[-4:]


def confirm(verify_root, *, facility, runs_dir, emb_root, test_runs: bool = False, params: Params = Params(),
            dry_run: bool = False, new_id=_token, now=time.time, log=print) -> dict:
    """N13: the preview's confirmed new people go into the registry, each with an id that stays theirs. Reads
    ``preview.json`` and ``marks.json`` (of the same build) and the seeds' vectors from the nights' run records and face
    caches. -> ``{"built_at", "people": [{"id_tail", "groups" (1-based), "seeds", "left_out", "what": "new" | "kept" |
    "matched" | "retired" (the app named them: no labels)}], "skipped": [{"groups", "why"}], "withdrawn": [id tails],
    "written": bool}``: counts only. A damaged
    registry, answers of another build, or a preview without a merge bar while the registry holds people of another
    build raise ``ValueError`` and write nothing. ``new_id()`` gives the 12 hex digits of a new id."""
    facility = str(facility)
    preview, answers = _read_build(verify_root)
    if str(preview.get("facility_id")) != facility:
        raise ValueError(f"{DIR_NAME}/{PREVIEW_FILE} is for facility {preview.get('facility_id')}, not {facility}")
    built = preview["built_at"]
    bars = preview.get("bars")
    merge = bars.get("merge") if isinstance(bars, dict) else None
    merge = float(merge) if _number(merge) else None
    people, skipped = _people(preview, answers)
    folder = Path(verify_root) / DIR_NAME
    days: dict[str, tuple] = {}

    def night_of(d: str):
        """(the night's face model, its usable faces), read once; (None, {}) when the night cannot be read."""
        if d not in days:
            why, rec, _, usable = (_night_inputs(facility, d, runs_dir=runs_dir, emb_root=emb_root, test_runs=test_runs)
                                   if _DAY.fullmatch(d) else ("no_run", None, None, {}))
            model = rec.get("face_model_id") if rec else None
            days[d] = (model if isinstance(model, str) and model else None, {} if why else usable)
        return days[d]

    def work(old):
        """-> (the registry after this call, or None when nothing changes; the report)."""
        if old is not None and old["facility_id"] != facility:
            raise ValueError(f"{DIR_NAME}/{REGISTRY_FILE} is for facility {old['facility_id']}, not {facility}")
        new = copy.deepcopy(old)
        strangers = new["strangers"] if new is not None else []
        if merge is None and any(src["built_at"] != built for s in strangers for src in s["sources"]):
            raise ValueError("the preview has no merge bar, so a confirmed person cannot be told from one confirmed on "
                             "an earlier build: build the preview again when the bars can be set")
        # the seeds' vectors: the registry's face model and size, or (the first time) the commonest model's
        seen_models = Counter(night_of(d)[0] for p in people for d in sorted({d for _, d in p["seeds"]}))
        seen_models.pop(None, None)
        if new is not None:
            model, dim = new["face_model_id"], new["dim"]
        else:
            model = min(seen_models, key=lambda m: (-seen_models[m], m)) if seen_models else None
            dim = None
        ready, skips = [], list(skipped)
        for p in people:
            kept, left = [], 0
            for sid, d in p["seeds"]:
                m, usable = night_of(d)
                found = usable.get(sid) if m is not None and m == model else None
                vec = _clean(found[0]) if found is not None else None
                if vec is not None and dim is None:
                    dim = int(vec.size)
                if vec is None or vec.size != dim:
                    left += 1
                else:
                    kept.append((sid, d, vec))
            if len(kept) < params.min_group:
                skips.append({"groups": p["groups"], "why": "few_seeds"})
                continue
            matrix = np.stack([v for _, _, v in kept])
            ready.append({**p, "kept": kept, "left": left, "matrix": matrix, "centroid": _centroid(matrix)})
        if new is None and ready:
            new = {"version": VERSION, "facility_id": facility, "face_model_id": model, "dim": dim, "strangers": []}
            strangers = new["strangers"]
        taken: set[str] = set()
        report_people = []
        for p in ready:
            anchor, st, what = p["groups"][0], None, None
            same_build = [s for s in strangers if s["id"] not in taken and any(
                src["built_at"] == built and src["groups"] and min(src["groups"]) == anchor for src in s["sources"])]
            if same_build:  # rule 1: the same build and the same lowest group: the same person
                st, what = min(same_build, key=lambda s: (s["created_at"], s["id"])), "kept"
            else:  # rule 2: the likeness of the centroids, against people of other builds only
                best = None
                for s in strangers:
                    if s["id"] in taken or any(src["built_at"] == built for src in s["sources"]):
                        continue
                    c = _centroid(_vectors(new, s))
                    if c is not None and p["centroid"] is not None:
                        key = (-float(c @ p["centroid"]), s["created_at"], s["id"])
                        if best is None or key < best[0]:
                            best = (key, s)
                if best is not None and merge is not None and -best[0][0] >= merge:
                    st, what = best[1], "matched"
                    if st["status"] == "retired":  # the app names this person already
                        skips.append({"groups": p["groups"], "why": "named_already"})
                        continue
            if st is None:  # rule 3: a new id
                existing = {s["id"] for s in strangers}
                for _ in range(1000):
                    sid = "m_" + new_id()
                    if not _ID.fullmatch(sid):
                        raise ValueError("new_id() must give 12 lowercase hex digits")
                    if sid not in existing:
                        break
                else:
                    raise ValueError("new_id() gave only ids that exist already")
                st, what = {"id": sid, "created_at": int(now()), "status": "active", "retired_at": None,
                            "named_as": None, "sources": []}, "new"
                strangers.append(st)
            taken.add(st["id"])
            source = {"built_at": built, "groups": list(p["groups"]),
                      "seeds": [{"sighting_id": sid, "day": d} for sid, d, _ in p["kept"]],
                      "vectors": _encode(p["matrix"])}
            st["sources"] = sorted([x for x in st["sources"] if x["built_at"] != built] + [source],
                                   key=lambda x: x["built_at"])
            if st["status"] != "retired":
                st["status"] = "active"
            report_people.append({"id_tail": _tail(st["id"]), "groups": [g + 1 for g in p["groups"]],
                                  "seeds": len(p["kept"]), "left_out": p["left"],
                                  "what": "retired" if st["status"] == "retired" else what})
        withdrawn = []
        for s in strangers:  # a person of this build nobody confirmed any more
            if s["id"] in taken or s["status"] == "retired" or not any(x["built_at"] == built for x in s["sources"]):
                continue
            earlier = [x for x in s["sources"] if x["built_at"] != built]
            if earlier:
                s["sources"] = earlier
            elif s["status"] == "active":  # its last source stays: it is how the person is found again
                s["status"] = "withdrawn"
                withdrawn.append(_tail(s["id"]))
        out = {"built_at": built, "people": report_people, "written": False, "withdrawn": withdrawn,
               "skipped": [{"groups": [g + 1 for g in x["groups"]], "why": x["why"]}
                           for x in sorted(skips, key=lambda x: x["groups"])]}
        return (new if new is not None and new != old else None), out

    if dry_run:
        _, report = work(load(verify_root))
    else:
        with _locked(folder):
            changed, report = work(load(verify_root))
            if changed is not None:
                _save(folder, changed)
                report["written"] = True
    by = Counter(x["what"] for x in report["people"])
    log(f"[strangers] confirm: {len(report['people'])} person(s) (new {by['new']}, kept {by['kept']}, "
        f"matched {by['matched']}, retired {by['retired']}), {len(report['skipped'])} skipped, "
        f"{len(report['withdrawn'])} withdrawn, "
        f"{'written' if report['written'] else 'nothing written'}")
    return report


# -------------------------------------------------------------------------------------------------- N14: night --
def _retire(verify_root, facility: str, retired: dict, now) -> None:
    """Retire ``retired`` ({stranger id: the person humans named}) in the registry as it is NOW: read again inside the
    lock, so a ``confirm`` that ran meanwhile is not undone. A stranger no longer active there is left as it is."""
    folder = Path(verify_root) / DIR_NAME
    with _locked(folder):
        reg = load(verify_root)
        if reg is None or reg["facility_id"] != facility:
            return
        changed = False
        for s in reg["strangers"]:
            who = retired.get(s["id"])
            if who is not None and s["status"] == "active":
                s["status"], s["retired_at"], s["named_as"] = "retired", int(now()), who
                changed = True
        if changed:
            _save(folder, reg)


def _calls(win: dict, day: str, params: Params, skip=()) -> list[dict]:
    """The night's "nobody we know" calls (``newpeople.unknown``) on the probe day's faces: only pictures the pull
    knows, that carry no human overlay and that the night's labels file has no row for. Sorted by sighting id."""
    got = unknown([f for f in win["faces"] if f.day == day], params, skip)
    out = []
    for sid in sorted(got):
        meta = win["info"].get(sid)
        if meta is None or meta["human"] or meta["labelled"]:
            continue
        best, gate = got[sid]
        url = win["urls"].get(sid)
        out.append({"sighting_id": sid, "board_state": meta["board_state"], "best": round(float(best), 5),
                    "gate": round(float(gate), 5), "url": url if isinstance(url, str) else None})
    return out


def _unknown_counts(calls: list[dict]) -> dict:
    return {"unknown": len(calls), "unknown_board_named": sum(1 for c in calls if c["board_state"] == "known")}


def _links(win: dict, rows: list[dict], calls: list[dict]) -> dict:
    """{sid: link} of the pictures of ``rows`` and ``calls`` that have one (the pushed rows carry no link)."""
    out = {}
    for sid in [r["sighting_id"] for r in rows] + [c["sighting_id"] for c in calls]:
        url = win["urls"].get(sid)
        if isinstance(url, str):
            out[sid] = url
    return out


def night(client, facility, day, *, verify_root, runs_dir, emb_root, nights: int = 7, test_runs: bool = False,
          pulled: dict | None = None, write: bool = True, params: Params = Params(), now=time.time, log=print) -> dict:
    """The nightly step. -> ``{"status", "rows", "summary", "unknown", "urls"}``: ``no_registry``, ``other_facility``,
    ``no_active``, ``night_unreadable`` (tonight's run record, labels, faces or pull could not be read;
    ``summary["why"]`` says which), ``other_model`` (``rows`` empty), or ``ok``. Rows label the day's pictures that
    joined an active stranger (N12) as that stranger; a picture the board named as a registered person, that has any
    row in the night's labels file, or that carries a human overlay gets none. A stranger whose look-alikes (pictures
    with a human overlay) are mostly named as one listed person by humans is retired first (N14: at least
    ``RETIRE_MIN`` of the same person and more than half of them) and gives no rows tonight; with ``write`` the
    registry is saved, without it nothing is written. A damaged registry raises ``ValueError``.

    ``unknown`` holds the night's "nobody we know" calls (N15, the probe day's faces only, minus every picture that
    joined any stranger) for every status that read the window; ``[]`` when not computed. Without an active stranger
    of this facility only the probe night is read (``nights=1``). ``urls`` maps the pictures of ``rows`` and
    ``unknown`` to their links, so the rows themselves stay as the backend takes them."""
    facility = str(facility)
    reg = load(verify_root)
    live: list[dict] = []
    if reg is None:
        status = "no_registry"
    elif reg["facility_id"] != facility:
        status = "other_facility"
    else:
        live = sorted((s for s in reg["strangers"] if s["status"] == "active"), key=lambda s: s["id"])
        status = "ok" if live else "no_active"
    win = window_faces(client, facility, day, nights=nights if live else 1, runs_dir=runs_dir, emb_root=emb_root,
                       test_runs=test_runs, pulled=pulled, log=log)
    if day in win["failed"]:  # tonight's own files or pull could not be read: say so, not "another model"
        return {"status": "night_unreadable", "rows": [], "summary": {"why": str(win["failed"][day])},
                "unknown": [], "urls": {}}
    if not live or win["models"].get(day) != reg["face_model_id"]:
        calls = _calls(win, day, params)
        return {"status": status if not live else "other_model", "rows": [], "summary": _unknown_counts(calls),
                "unknown": calls, "urls": _links(win, [], calls)}
    # a night whose run used another face model is left out: its vectors are not comparable with the seeds'
    faces = [f for f in win["faces"] if win["models"].get(f.day) == reg["face_model_id"]]
    got = assign(faces, [Stranger(s["id"], tuple(_vectors(reg, s))) for s in live], params)

    human_of = {f.sid: f.human_person for f in faces}
    retired: dict[str, str] = {}
    for s in live:  # N14
        touched = [sid for sid, (key, _) in got.looks.items() if key == s["id"]]
        by = Counter(human_of[sid] for sid in touched if human_of.get(sid) is not None)
        if by:
            top = max(by.values())
            if top >= RETIRE_MIN and 2 * top > len(touched):
                retired[s["id"]] = min(p for p, c in by.items() if c == top)
    if retired and write:
        _retire(verify_root, facility, retired, now)

    active = {s["id"] for s in live} - set(retired)
    rows = []
    for sid in sorted(got.joins):
        key, score = got.joins[sid]
        meta = win["info"].get(sid)
        if key not in active or meta is None or win["days_of"].get(sid) != day:
            continue
        if meta["board_state"] == "known" or meta["labelled"] or meta["human"]:
            continue
        rows.append({"sighting_id": sid, "state": "stranger", "relation": "promote", "via": "face",
                     "confidence": round(float(score), 5), "person_id": key, "face_sim": round(float(score), 5),
                     "margin": None, "body_sim": None,
                     "evidence": {"rule": "newpeople", "join_bar": round(float(got.join_bar), 5)}})

    sent = {r["sighting_id"]: r for r in rows}
    cards: dict[str, dict] = {}
    seen: dict[str, dict] = {}
    for sid in sorted(win["info"]):  # the day's pictures nobody labelled by hand (face or not), camera by camera
        meta = win["info"][sid]
        if meta.get("day") != day or meta["human"]:
            continue
        a = seen.setdefault(meta["did"], {"cb": set(), "lb": 0, "ca": set(), "la": 0, "mc": set(), "fu": 0})
        card = meta["provisional"]  # the card the app shows for a stranger picture the board grouped, else loose
        if meta["board_state"] == "stranger":
            if card:
                a["cb"].add(card)
            else:
                a["lb"] += 1
            if sid not in sent:
                if card:
                    a["ca"].add(card)
                else:
                    a["la"] += 1
        if sid in sent:
            a["mc"].add(sent[sid]["person_id"])
            a["fu"] += meta["board_state"] != "stranger"
    for did, a in seen.items():
        cards[did] = {"classes_before": len(a["cb"]), "loose_before": a["lb"], "classes_after": len(a["ca"]),
                      "loose_after": a["la"], "machine_cards": len(a["mc"]), "from_uncertain": int(a["fu"])}
    window_joins = Counter(key for key, _ in got.joins.values())
    tonight = Counter(r["person_id"] for r in rows)
    summary = {"join_bar": None if got.join_bar is None else round(float(got.join_bar), 5),
               "nights": [{"day": n.day, "status": n.status} for n in got.nights],
               "strangers": [{"id_tail": _tail(s["id"]), "rows": tonight[s["id"]], "window": window_joins[s["id"]],
                              "clashes": int(got.clashes.get(s["id"], 0))} for s in live],
               "retired": [_tail(k) for k in sorted(retired)], "cards": cards}
    calls = _calls(win, day, params, skip=got.joins)  # a picture that joined any stranger, retired or not, is known
    summary.update(_unknown_counts(calls))
    log(f"[strangers] {day}: {len(rows)} row(s) for {len(active)} active stranger(s), {len(retired)} retired tonight, "
        f"{len(calls)} nobody-we-know call(s)")
    return {"status": "ok", "rows": rows, "summary": summary, "unknown": calls, "urls": _links(win, rows, calls)}


# ------------------------------------------------------------------------------------------------- the report --
def _count(x) -> int:
    return x if type(x) is int and x >= 0 else 0


def report(runs_dir, facility, days: list[str]) -> list[str]:
    """Printable lines (counts and id tails only) about the nightly step of each of ``days``, from the newest
    ``newpeople_<facility>_<day>_*.json`` the run wrote: its status, rows per stranger, and per camera how many stranger
    classes there were before and after, how many cards the machine's rows make and how many of its rows were on
    pictures the board was unsure about; with ``unknown`` in the file, how many "nobody we know" calls there were and
    how many of them on pictures the board named. A day without a file gets one line saying so."""
    try:
        listing = list(Path(runs_dir).iterdir())
    except OSError:
        listing = []
    lines = []
    for day in days:
        prefix = f"newpeople_{facility}_{day}_"
        mine = sorted((f for f in listing if f.name.startswith(prefix) and f.name.endswith(".json")),
                      key=lambda f: (_mtime(f), f.name), reverse=True)
        rec = None
        for f in mine:  # the newest one that can be read
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                continue
            if isinstance(rec, dict):
                break
            rec = None
        if rec is None:
            lines.append(f"{day}: no stranger record")
            continue
        rows = [r for r in rec.get("rows") if isinstance(r, dict)] if isinstance(rec.get("rows"), list) else []
        lines.append(f"{day}: {str(rec.get('status'))[:40]}, {len(rows)} row(s)")
        per = Counter(str(r.get("person_id") or "")[-4:] for r in rows)
        lines += [f"  stranger ..{tail}: {n} row(s)" for tail, n in sorted(per.items())]
        if isinstance(rec.get("unknown"), list):
            calls = [c for c in rec["unknown"] if isinstance(c, dict)]
            lines.append(f"  nobody we know: {len(calls)} (on board-named pictures: "
                         f"{sum(1 for c in calls if c.get('board_state') == 'known')})")
        summary = rec.get("summary") if isinstance(rec.get("summary"), dict) else {}  # night()'s summary, as it is
        cards = summary.get("cards") if isinstance(summary.get("cards"), dict) else {}
        for did in sorted(cards, key=str):
            c = cards[did] if isinstance(cards[did], dict) else {}
            lines.append(f"  camera {str(did)[:40]}: classes {_count(c.get('classes_before'))} -> "
                         f"{_count(c.get('classes_after'))}, loose {_count(c.get('loose_before'))} -> "
                         f"{_count(c.get('loose_after'))}, {_count(c.get('machine_cards'))} machine card(s), "
                         f"{_count(c.get('from_uncertain'))} from uncertain")
    return lines


def _mtime(f: Path) -> int:
    try:
        return f.stat().st_mtime_ns
    except OSError:
        return 0
