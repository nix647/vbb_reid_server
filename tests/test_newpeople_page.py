"""The preview of possible unregistered people (owner 2026-12-16, plan decision 42, #149): the build that reads the nights, the
preview file and its replacement, the page server's routes and the answers saved per field. Made-up ids only.

A fake backend client and real run, label and face-cache files stand in for the production ones; where a test is about what
the build does with ``discover``'s answer, ``discover`` is replaced by one that returns a fixed ``Result``.
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
import urllib.request
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from helpers import FACE_ID, basis, near, write_face_cache
from test_ref_removal import NIGHT, _data
from test_ref_removal import _root as _night_root
from test_verify import REVIEW, URL, _req
from vbb_reid_server import cli, verify
from vbb_reid_server import newpeople_page as npp
from vbb_reid_server.api import BackendError, day_start_ms
from vbb_reid_server.newpeople import Group, NightBars, Params, Result
from vbb_reid_server.verify import IMAGE_PREFIX, Store, make_handler

FAC, DAY, BUILT = "3", "2026-12-14", 1000
NOT_UPLOADED = "https://cdn.example/x.jpg"
MARKS = "/new/marks"


# ----------------------------------------------------------------------------------------------- the build --
class FakeClient:
    """``pull_references`` and ``pull_sightings`` of the backend client, from lists."""

    def __init__(self, sightings=None, refs=(), roster=(), refs_error=None, pull_errors=()):
        self.sightings, self.refs, self.roster = dict(sightings or {}), list(refs), list(roster)
        self.refs_error, self.pull_errors, self.pulled, self.since = refs_error, set(pull_errors), [], []

    def pull_references(self, facility_id, since_ts):
        self.since.append(since_ts)
        if self.refs_error:
            raise self.refs_error
        return self.refs, self.roster, "Asia/Shanghai"

    def pull_sightings(self, facility_id, day):
        self.pulled.append(day)
        if day in self.pull_errors:
            raise BackendError("worker/sightings/pull", 500, "down")
        return self.sightings.get(day, []), "Asia/Shanghai"

    def redact(self, text):
        return str(text)


def _row(sid, *, url=True, human=0, did="45", track=None, ts=1_800_000_000_000):
    return {"sighting_id": sid, "image_url": URL.format(sid) if url is True else url, "human_labeled": human,
            "did": did, "track_id": track, "capture_ts": ts}


class World:
    """The nightly run's folder and the face cache of facility 3."""

    def __init__(self, tmp_path):
        self.runs, self.emb = tmp_path / "runs", tmp_path / "emb"
        self.runs.mkdir()
        self.emb.mkdir()

    def run(self, day, labels=(), *, rid="r1", labels_file=True, model=FACE_ID, namer="regroup", dry=False):
        rec = {"run_id": rid, "dry_run": dry, "namer": namer, "started_at": 1.0, "ref_policy": {"unknown_key": 1}}
        if model is not None:
            rec["face_model_id"] = model
        (self.runs / f"run_{FAC}_{day}_{rid}.json").write_text(json.dumps(rec))
        if labels_file:
            with (self.runs / f"labels_{FAC}_{day}_{rid}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["sighting_id", "state", "person_id", "via"])
                w.writerows(labels)

    def faces(self, day, vecs):
        """``vecs``: sid -> vector. A clear face each (one face, raw norm 20)."""
        write_face_cache(self.emb, FAC, day, [(sid, 0, v, 0.9, 80.0) for sid, v in vecs.items()])

    def build(self, client, *, nights=1, day=DAY, log=None, **kw):
        return npp.build_preview(client, FAC, day, nights=nights, runs_dir=self.runs, emb_root=self.emb,
                                 now=lambda: BUILT, log=log or (lambda line: None), **kw)


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


@pytest.fixture
def spy(monkeypatch):
    """What ``discover`` was given; it still runs for real."""
    seen = {}
    real = npp.discover

    def spying(faces, params=Params()):
        seen["faces"] = list(faces)
        return real(seen["faces"], params)

    monkeypatch.setattr(npp, "discover", spying)
    return seen


def _vec(i, rng=None):
    return near(basis(i), 0.05, rng or np.random.default_rng(i))


def test_a_night_without_a_run_labels_or_faces_or_whose_pull_fails_gets_that_status_and_adds_no_faces(w, spy):
    # 12-10: no run at all. 12-11: a run, no labels file. 12-12: labels, no face cache. 12-13: faces, but the pull fails.
    # 12-14: labels, but the run record names no face model.
    w.run("2026-12-11", labels_file=False)
    w.run("2026-12-12", [["sidA", "known", "pA", "face"]])
    w.run("2026-12-13", [["sidB", "known", "pA", "face"]])
    w.faces("2026-12-13", {"sidB": _vec(0)})
    w.run("2026-12-14", [["sidC", "known", "pA", "face"]], model=None)
    client = FakeClient({"2026-12-13": [_row("sidB")]}, pull_errors={"2026-12-13"})
    preview = w.build(client, nights=5)
    assert [(r["day"], r["status"]) for r in preview["night_reports"]] == [
        ("2026-12-10", "no_run"), ("2026-12-11", "no_labels"), ("2026-12-12", "no_faces"), ("2026-12-13", "no_pull"),
        ("2026-12-14", "no_faces")]
    assert spy["faces"] == []
    assert all(r["faces"] == r["clear"] == r["listed_people"] == r["candidates"] == 0
               and r["gate"] is r["pair"] is r["join"] is None for r in preview["night_reports"])
    assert client.pulled == ["2026-12-13"]  # a night that failed an earlier step is never pulled


def test_a_night_whose_only_run_was_made_by_another_namer_or_is_a_dry_run_is_no_run(w, spy):
    w.run("2026-12-13", namer="decide")
    w.run("2026-12-14", dry=True)
    preview = w.build(FakeClient(), nights=2)
    assert [r["status"] for r in preview["night_reports"]] == ["no_run", "no_run"] and spy["faces"] == []


def test_a_dry_run_is_the_nights_run_only_when_test_runs_is_on(w, spy):
    w.run(DAY, [["sidA", "known", "pA", "face"]], dry=True)
    w.faces(DAY, {"sidA": _vec(0)})
    w.build(FakeClient({DAY: [_row("sidA")]}))
    assert spy["faces"] == []
    w.build(FakeClient({DAY: [_row("sidA")]}), test_runs=True)
    assert [f.sid for f in spy["faces"]] == ["sidA"]


def test_a_failing_references_pull_fails_the_build_before_any_night_is_read(w):
    w.run(DAY)
    client = FakeClient(refs_error=BackendError("worker/references/pull", 500, "down"))
    with pytest.raises(BackendError):
        w.build(client)
    assert client.pulled == []


def test_the_references_are_pulled_from_the_start_of_the_first_night(w):
    client = FakeClient()
    w.build(client, nights=3)
    assert client.since == [day_start_ms("2026-12-12", "Asia/Shanghai")]


def test_a_labels_row_under_a_merged_away_id_names_the_person_it_was_merged_into_and_only_a_face_name_is_listed(w, spy):
    w.run(DAY, [["sidF", "known", "pOld", "face"], ["sidB", "known", "pOld", "body"],
                ["sidU", "uncertain", "pOld", "face"], ["sidS", "stranger", "", "face"]])
    w.faces(DAY, {s: _vec(0) for s in ("sidF", "sidB", "sidU", "sidS", "sidH", "sidC1", "sidC2")})
    roster = [{"person_id": "pOld", "merged_into": "pMid"}, {"person_id": "pMid", "merged_into": "pNew"},
              {"person_id": "pNew"}]
    refs = [{"sighting_id": "sidC1", "person_id": "pOld", "reviewed": True},
            {"sighting_id": "sidC2", "person_id": "pOld", "reviewed": False}]
    rows = [_row("sidF", track=7, did="45", ts=1_800_000_000_123), _row("sidB", track=True), _row("sidU", track="7"),
            _row("sidS"), _row("sidH", human=1), _row("sidC1"), _row("sidC2"), _row("sidNoFace")]
    w.build(FakeClient({DAY: rows}, refs, roster))
    got = {f.sid: f for f in spy["faces"]}
    assert sorted(got) == ["sidB", "sidC1", "sidC2", "sidF", "sidH", "sidS", "sidU"]  # sidNoFace has no usable face
    assert (got["sidF"].listed, got["sidF"].named) == ("pNew", True)  # the chain pOld -> pMid -> pNew is followed
    assert (got["sidB"].listed, got["sidB"].named) == (None, True)  # named by body: named, but not a listed face
    assert (got["sidU"].listed, got["sidU"].named) == (None, False)  # a row that is not 'known' names nobody
    assert (got["sidS"].listed, got["sidS"].named, got["sidH"].named) == (None, False, False)
    assert got["sidH"].human is True and got["sidF"].human is False
    assert got["sidC1"].confirmed == "pNew" and got["sidC2"].confirmed is None and got["sidF"].confirmed is None


def test_a_face_carries_its_camera_track_time_day_and_clarity_and_a_track_that_is_not_a_whole_number_is_none(w, spy):
    w.run(DAY)
    w.faces(DAY, {"sidA": _vec(0), "sidB": _vec(0), "sidC": _vec(0)})
    w.build(FakeClient({DAY: [_row("sidA", track=7, did="45", ts=1_800_000_000_123), _row("sidB", track=True, did=None),
                              _row("sidC", track=7.5)]}))
    got = {f.sid: f for f in spy["faces"]}
    assert (got["sidA"].did, got["sidA"].track, got["sidA"].ts, got["sidA"].day) == ("45", 7, 1_800_000_000_123, DAY)
    assert got["sidA"].quality == 20.0 and len(got["sidA"].vec) == 32
    assert (got["sidB"].track, got["sidB"].did, got["sidC"].track) == (None, "", None)


def test_a_picture_pulled_on_two_nights_is_one_face_of_the_first_night(w, spy):
    for d in ("2026-12-13", DAY):
        w.run(d)
        w.faces(d, {"sidA": _vec(0)})
    w.build(FakeClient({"2026-12-13": [_row("sidA")], DAY: [_row("sidA")]}), nights=2)
    assert [(f.sid, f.day) for f in spy["faces"]] == [("sidA", "2026-12-13")]


def _fake_groups(monkeypatch, w, groups, *, no_link=(), merge_bar=0.73, log=None, near=None, days=None, cameras=None,
                 clashes=0, listed_like=None):
    """A night with the pictures of ``groups`` (``[(seeds, grown, pieces)]``, sid tuples; the sids in ``no_link`` have no
    uploaded link) and a ``discover`` that returns exactly those groups. -> the preview."""
    every = [s for seeds, grown, _ in groups for s in seeds + grown]
    w.run(DAY)
    w.faces(DAY, {s: _vec(0, np.random.default_rng(k)) for k, s in enumerate(every)})
    rows = [_row(s, url=NOT_UPLOADED if s in no_link else True) for s in every]
    result = Result(
        groups=tuple(Group(seeds=a, grown=g, days=(days or {}).get(i, (DAY,)), cameras=(cameras or {}).get(i, ("45",)),
                           clashes=clashes if i == 0 else 0, near=(near or {}).get(i, ()), pieces=pc,
                           listed_like=(listed_like or {}).get(i, ()))
                     for i, (a, g, pc) in enumerate(groups)),
        nights=(NightBars(day=DAY, status="used", faces=90, clear=60, listed_people=2, candidates=77, gate=0.31234,
                          pair=0.4, join=0.5),),
        pair_bar=0.4, join_bar=0.5, candidates=77, dropped=3, leak=(171, 1), merge_bar=merge_bar)
    monkeypatch.setattr(npp, "discover", lambda faces, params=Params(): result)
    return w.build(FakeClient({DAY: rows}), log=log)


def _sids(prefix, n):
    return tuple(f"{prefix}{i:03d}" for i in range(n))


def _fake_result(monkeypatch, w, *, log=None):
    """A night of 80 pictures (two without an uploaded link) and two fixed groups, the first joined from 3 pieces."""
    seeds_a, grown_a = _sids("sidS", 70), _sids("sidG", 5)
    seeds_b, grown_b = ("sidX1", "sidX2"), ("sidX3", "sidX4", "sidX5")
    preview = _fake_groups(monkeypatch, w, [(seeds_a, grown_a, 3), (seeds_b, grown_b, 1)], no_link=("sidX1", "sidX4"),
                           log=log, near={0: ((1, 0.71234),)}, days={1: ("2026-12-13", DAY)},
                           cameras={0: ("45", "46")}, clashes=2, listed_like={0: (("pA3", 0.88123), ("pB3", 0.7))})
    return preview, seeds_a, seeds_b


def _shown(group):
    return [(p["sighting_id"], p["seed"]) for p in group["pictures"]]


def test_a_card_shows_forty_seeds_then_twenty_joined_pictures_when_the_group_has_that_many_of_each(w, monkeypatch):
    seeds, grown = _sids("sidS", 70), _sids("sidG", 30)
    g = _fake_groups(monkeypatch, w, [(seeds, grown, 1)])["groups"][0]
    assert (npp.SHOWN_SEEDS, npp.MAX_SHOWN) == (40, 60)
    assert _shown(g) == [(s, True) for s in seeds[:40]] + [(s, False) for s in grown[:20]]
    assert (g["n_seeds"], g["n_grown"]) == (70, 30)  # shown or not, all of them are counted


def test_a_group_with_fewer_seeds_than_forty_leaves_the_rest_of_the_room_to_the_joined_pictures(w, monkeypatch):
    seeds, grown = _sids("sidS", 10), _sids("sidG", 100)
    g = _fake_groups(monkeypatch, w, [(seeds, grown, 1)])["groups"][0]
    assert _shown(g) == [(s, True) for s in seeds] + [(s, False) for s in grown[:50]]
    assert (g["n_seeds"], g["n_grown"]) == (10, 100)


def test_a_group_with_fewer_joined_pictures_than_twenty_leaves_the_rest_of_the_room_to_the_seeds(w, monkeypatch):
    seeds, grown = _sids("sidS", 100), _sids("sidG", 5)
    g = _fake_groups(monkeypatch, w, [(seeds, grown, 1)])["groups"][0]
    assert _shown(g) == [(s, True) for s in seeds[:55]] + [(s, False) for s in grown]
    assert (g["n_seeds"], g["n_grown"]) == (100, 5)


def test_a_card_never_shows_more_than_sixty_pictures_and_always_lists_its_seeds_before_its_joined_pictures(w, monkeypatch):
    sizes = [(0, 0), (1, 0), (0, 1), (39, 21), (40, 20), (41, 19), (100, 100), (3, 200), (200, 3), (60, 60)]
    groups = [(_sids(f"sidS{k}x", a), _sids(f"sidG{k}x", g), 1) for k, (a, g) in enumerate(sizes)]
    preview = _fake_groups(monkeypatch, w, groups)
    for (a, g), card in zip(sizes, preview["groups"]):
        flags = [seed for _, seed in _shown(card)]
        assert len(flags) == min(a + g, 60), (a, g)
        assert flags == sorted(flags, reverse=True), (a, g)  # every seed before every joined picture
        assert (card["n_seeds"], card["n_grown"]) == (a, g)


def test_a_card_shows_only_pictures_with_an_uploaded_link_and_the_room_is_shared_out_among_those(w, monkeypatch):
    seeds, grown = _sids("sidS", 50), _sids("sidG", 30)
    no_link = set(seeds[:15]) | set(grown[:5])  # 35 seeds and 25 joined pictures can be shown
    g = _fake_groups(monkeypatch, w, [(seeds, grown, 1)], no_link=no_link)["groups"][0]
    assert _shown(g) == [(s, True) for s in seeds[15:]] + [(s, False) for s in grown[5:]]
    assert (g["n_seeds"], g["n_grown"]) == (50, 30)  # the ones without a link are counted, not shown
    assert all(set(p) == {"sighting_id", "day", "url", "seed"} and p["url"].startswith(IMAGE_PREFIX) and p["day"] == DAY
               for p in g["pictures"])


def test_a_small_group_shows_its_uploaded_seeds_then_its_uploaded_joined_pictures_in_their_own_order(w, monkeypatch):
    preview, _, _ = _fake_result(monkeypatch, w)
    b = preview["groups"][1]
    assert _shown(b) == [("sidX2", True), ("sidX3", False), ("sidX5", False)]
    assert (b["n_seeds"], b["n_grown"]) == (2, 3)  # sidX1 and sidX4 have no uploaded link: counted, not shown


def test_the_pieces_of_each_group_and_the_merge_bar_travel_from_the_result_into_the_preview(w, monkeypatch):
    preview, _, _ = _fake_result(monkeypatch, w)
    assert [g["pieces"] for g in preview["groups"]] == [3, 1] and preview["bars"]["merge"] == 0.73


def test_the_listed_persons_a_group_looks_like_travel_from_the_result_into_the_preview_as_person_ids_and_likenesses(w, monkeypatch):
    preview, _, _ = _fake_result(monkeypatch, w)
    assert [g["listed_like"] for g in preview["groups"]] == [[["pA3", 0.88123], ["pB3", 0.7]], []]


def test_a_result_without_a_merge_bar_gives_a_preview_with_a_merge_bar_of_none(w, monkeypatch):
    preview = _fake_groups(monkeypatch, w, [(_sids("sidS", 6), (), 1)], merge_bar=None)
    assert preview["bars"] == {"pair": 0.4, "join": 0.5, "merge": None}


def test_the_preview_carries_the_groups_bars_leak_and_every_night_in_plain_json_types(w, monkeypatch):
    preview, _, _ = _fake_result(monkeypatch, w)
    assert set(preview) == {"facility_id", "day", "nights", "built_at", "bars", "candidates", "dropped", "leak",
                            "night_reports", "groups"}
    assert (preview["facility_id"], preview["day"], preview["nights"], preview["built_at"]) == (FAC, DAY, 1, BUILT)
    assert preview["bars"] == {"pair": 0.4, "join": 0.5, "merge": 0.73} and preview["leak"] == [171, 1]
    assert (preview["candidates"], preview["dropped"]) == (77, 3)
    assert preview["night_reports"] == [{"day": DAY, "status": "used", "faces": 90, "clear": 60, "listed_people": 2,
                                         "candidates": 77, "gate": 0.31234, "pair": 0.4, "join": 0.5}]
    a, b = preview["groups"]
    assert (a["days"], a["cameras"], a["clashes"], a["near"]) == ([DAY], 2, 2, [[1, 0.71234]])
    assert (b["days"], b["cameras"], b["clashes"], b["near"]) == (["2026-12-13", DAY], 1, 0, [])
    assert json.loads(json.dumps(preview, allow_nan=False)) == preview


def test_the_build_logs_hold_counts_only_no_id_and_no_link(w, monkeypatch):
    lines: list[str] = []
    _fake_result(monkeypatch, w, log=lines.append)
    text = "\n".join(lines)
    assert lines and "2 group(s)" in text and "171" in text
    assert "sid" not in text and "http" not in text and FACE_ID not in text and IMAGE_PREFIX not in text


def test_a_clear_unlisted_person_comes_out_of_the_real_discover_as_one_group_and_no_listed_picture_is_in_it(w):
    rng = np.random.default_rng(7)
    unlike = -(basis(0) + basis(1)) / np.sqrt(2)
    vecs = {f"sidA{i}": near(basis(0), 0.05, rng) for i in range(8)}
    vecs |= {f"sidB{i}": near(basis(1), 0.05, rng) for i in range(8)}
    vecs |= {f"sidN{i}": near(unlike, 0.05, rng) for i in range(8)}
    labels = [[f"sidA{i}", "known", "pA", "face"] for i in range(8)] + [[f"sidB{i}", "known", "pB", "face"] for i in range(8)]
    labels += [[f"sidN{i}", "stranger", "", "face"] for i in range(8)]
    w.run(DAY, labels)
    w.faces(DAY, vecs)
    preview = w.build(FakeClient({DAY: [_row(s) for s in vecs]}))
    assert [r["status"] for r in preview["night_reports"]] == ["used"] and preview["night_reports"][0]["candidates"] == 8
    assert len(preview["groups"]) == 1
    g = preview["groups"][0]
    assert sorted(p["sighting_id"] for p in g["pictures"]) == [f"sidN{i}" for i in range(8)]
    assert g["n_seeds"] + g["n_grown"] == 8 and g["clashes"] == 0
    assert preview["bars"]["pair"] is not None and preview["bars"]["join"] is not None


# ------------------------------------------------------------------------------------------ the shared loader --
def _fields(faces):
    """What identifies a face, without comparing the vector arrays."""
    return [(f.sid, f.day, f.listed, f.named, f.human, f.confirmed, f.human_person, f.did, f.track, f.ts) for f in faces]


def _two_nights(w):
    """Nights 12-13 and 12-14, each with a run, a labels file and two faces; -> the sightings of each night."""
    rows = {}
    for d, tag in (("2026-12-13", "A"), (DAY, "B")):
        w.run(d)
        w.faces(d, {f"sid{tag}1": _vec(0), f"sid{tag}2": _vec(1)})
        rows[d] = [_row(f"sid{tag}1", track=3, ts=1_800_000_000_111), _row(f"sid{tag}2")]
    return rows


def _window(w, client, **kw):
    kw.setdefault("log", lambda line: None)
    return npp.window_faces(client, FAC, kw.pop("day", DAY), nights=kw.pop("nights", 1), runs_dir=w.runs, emb_root=w.emb, **kw)


def test_window_faces_does_not_pull_a_night_the_caller_gave_and_gives_the_same_faces_as_when_it_pulls_it(w):
    rows = _two_nights(w)
    own = FakeClient(rows)
    first = _window(w, own, nights=2)
    assert own.pulled == ["2026-12-13", DAY] and len(first["faces"]) == 4
    given = FakeClient({DAY: rows[DAY]})
    second = _window(w, given, nights=2, pulled={"2026-12-13": rows["2026-12-13"]})
    assert given.pulled == [DAY]  # the night given as a list is not pulled again
    assert _fields(second["faces"]) == _fields(first["faces"])
    assert (second["info"], second["models"], second["failed"], second["days_of"]) == (
        first["info"], first["models"], first["failed"], first["days_of"])
    assert len(given.since) == 1  # the references are never in `pulled`: they are pulled as ever


def test_window_faces_pulls_every_night_the_caller_gave_none_or_nothing_for_and_none_when_all_are_given(w):
    rows = _two_nights(w)
    again = FakeClient(rows)
    _window(w, again, nights=2, pulled={"2026-12-13": None})  # None = not pulled by the caller
    assert again.pulled == ["2026-12-13", DAY]
    everything = FakeClient()
    got = _window(w, everything, nights=2, pulled=dict(rows))
    assert everything.pulled == [] and len(everything.since) == 1 and len(got["faces"]) == 4


def test_window_faces_with_a_night_given_by_the_caller_still_reads_the_label_file_and_the_face_cache_of_that_night(w):
    rows = _two_nights(w)
    (w.runs / f"labels_{FAC}_{DAY}_r1.csv").unlink()
    got = _window(w, FakeClient(), nights=1, pulled={DAY: rows[DAY]})
    assert got["failed"] == {DAY: "no_labels"} and got["faces"] == []


def test_a_human_label_nobody_looked_at_gives_human_person_while_confirmed_stays_none(w):
    w.run(DAY)
    sids = ("sidA", "sidB", "sidC", "sidD")
    w.faces(DAY, {s: _vec(0) for s in sids})
    roster = [{"person_id": "pOld", "merged_into": "pNew"}, {"person_id": "pNew"}]
    refs = [{"sighting_id": "sidA", "person_id": "pOld", "reviewed": False},
            {"sighting_id": "sidB", "person_id": "pB", "reviewed": True},
            {"sighting_id": "sidC"}, "not a row", {"person_id": "pZ", "reviewed": True}]  # nobody named / not a label
    got = {f.sid: f for f in _window(w, FakeClient({DAY: [_row(s) for s in sids]}, refs, roster))["faces"]}
    assert (got["sidA"].human_person, got["sidA"].confirmed) == ("pNew", None)  # folded through the merge, nobody looked
    assert (got["sidB"].human_person, got["sidB"].confirmed) == ("pB", "pB")  # a person looked: both
    assert (got["sidC"].human_person, got["sidC"].confirmed) == (None, None)
    assert (got["sidD"].human_person, got["sidD"].confirmed) == (None, None)


def test_info_gives_each_pictures_board_state_card_camera_label_row_and_human_overlay(w):
    w.run(DAY, [["sidK", "known", "pA", "face"], ["sidL", "uncertain", "", "face"], ["sidX", "stranger", "", "face"]])
    sids = ("sidK", "sidL", "sidS", "sidW", "sidH", "sidE", "sidX")
    w.faces(DAY, {s: _vec(0) for s in sids})
    rows = [{**_row("sidK"), "board_state": "known"}, _row("sidL", did="46"),
            {**_row("sidS"), "board_state": "stranger", "provisional_person_id": "provA"},
            {**_row("sidW"), "board_state": "weird"}, _row("sidH", human=1),
            {**_row("sidE"), "board_state": "stranger", "provisional_person_id": ""},
            {**_row("sidX"), "board_state": "stranger", "provisional_person_id": 5},
            {**_row("sidN"), "board_state": "stranger", "provisional_person_id": "provN"}]  # no usable face

    def meta(state, prov, did, labelled, human):
        return {"board_state": state, "provisional": prov, "did": did, "labelled": labelled, "human": human, "day": DAY}

    got = _window(w, FakeClient({DAY: rows}))
    assert got["info"] == {
        "sidK": meta("known", None, "45", True, False),  # a 'known' row of the labels file
        "sidL": meta("uncertain", None, "46", True, False),  # no board_state: uncertain; a flag row of the labels file
        "sidS": meta("stranger", "provA", "45", False, False),
        "sidW": meta("uncertain", None, "45", False, False),  # a state this version does not know
        "sidH": meta("uncertain", None, "45", False, True),
        "sidE": meta("stranger", None, "45", False, False),  # an empty card is no card
        "sidX": meta("stranger", None, "45", True, False),  # a card that is not text is no card; the labels file has a row
        "sidN": meta("stranger", "provN", "45", False, False)}  # a picture without a usable face is listed here only
    assert set(got["days_of"]) == set(got["urls"]) == {f.sid for f in got["faces"]} == set(sids)
    assert set(got["days_of"].values()) == {DAY}


def test_models_hold_each_nights_face_model_and_a_night_without_a_run_has_none(w):
    w.run(DAY, model="other-model")  # a record naming a model that has no face cache here: no faces, but the model is known
    got = _window(w, FakeClient(), nights=2)
    assert got["days"] == ["2026-12-13", DAY] and got["models"] == {DAY: "other-model"}
    assert got["failed"] == {"2026-12-13": "no_run", DAY: "no_faces"}


def test_window_faces_refuses_a_night_count_that_is_not_a_whole_number_before_any_call(w):
    client = FakeClient()
    for bad in (0, -1, True, 2.0, "3"):
        with pytest.raises(ValueError):
            _window(w, client, nights=bad)
    assert client.since == [] and client.pulled == []


# --------------------------------------------------------------------------------------------- the file --
def _pv(built_at, tag):
    return {"built_at": built_at, "groups": [], "tag": tag}


def _read(p):
    return json.loads(Path(p).read_text())


def test_a_first_preview_is_written_alone_and_nothing_is_moved(tmp_path):
    out = npp.write_preview(tmp_path, _pv(100, "first"))
    assert out == tmp_path / "newpeople" / "preview.json" and _read(out)["tag"] == "first"
    assert sorted(p.name for p in out.parent.iterdir()) == ["preview.json"]


def test_a_new_preview_moves_the_old_preview_and_its_marks_aside_under_the_old_build_time(tmp_path):
    d = tmp_path / "newpeople"
    npp.write_preview(tmp_path, _pv(100, "old"))
    (d / "marks.json").write_text('{"built_at": 100, "groups": {"0": {"one": "yes"}}}')
    (d / "marks.log").write_text("a line\n")
    npp.write_preview(tmp_path, _pv(200, "new"))
    assert _read(d / "preview.json")["tag"] == "new" and not (d / "marks.json").exists() and not (d / "marks.log").exists()
    assert _read(d / "preview_100.json")["tag"] == "old"
    assert _read(d / "marks_100.json")["groups"] == {"0": {"one": "yes"}} and (d / "marks_100.log").read_text() == "a line\n"
    assert sorted(p.name for p in d.iterdir()) == ["marks_100.json", "marks_100.log", "preview.json", "preview_100.json"]


def test_an_old_preview_without_a_readable_build_time_is_moved_aside_under_its_files_modification_time(tmp_path):
    d = tmp_path / "newpeople"
    d.mkdir()
    (d / "preview.json").write_text("{not json")
    os.utime(d / "preview.json", (12345, 12345))
    npp.write_preview(tmp_path, _pv(200, "new"))
    assert (d / "preview_12345.json").read_text() == "{not json"


def test_a_preview_replaced_twice_in_the_same_second_keeps_every_earlier_preview(tmp_path):
    d = tmp_path / "newpeople"
    for tag in ("one", "two", "three"):
        npp.write_preview(tmp_path, _pv(100, tag))
    assert _read(d / "preview.json")["tag"] == "three"
    assert sorted(_read(p)["tag"] for p in d.glob("preview_*.json")) == ["one", "two"]


def test_a_swap_that_fails_leaves_the_old_preview_and_its_marks_in_place_and_no_temporary_file(tmp_path, monkeypatch):
    d = tmp_path / "newpeople"
    npp.write_preview(tmp_path, _pv(100, "old"))
    (d / "marks.json").write_text('{"built_at": 100, "groups": {}}')

    def broken(src, dst):
        raise OSError("disk says no")

    monkeypatch.setattr(npp.os, "replace", broken)
    with pytest.raises(OSError):
        npp.write_preview(tmp_path, _pv(200, "new"))
    monkeypatch.undo()
    assert _read(d / "preview.json")["tag"] == "old" and (d / "marks.json").exists()
    assert sorted(p.name for p in d.iterdir()) == ["marks.json", "preview.json"]


def test_a_final_swap_that_fails_after_the_old_files_were_moved_aside_moves_them_back(tmp_path, monkeypatch):
    d = tmp_path / "newpeople"
    npp.write_preview(tmp_path, _pv(100, "old"))
    (d / "marks.json").write_text('{"built_at": 100, "groups": {}}')
    (d / "marks.log").write_text("a line\n")
    real = os.replace

    def flaky(src, dst):
        if Path(src).name == "preview.json.tmp":  # only the swap of the new file in, not the move back
            raise OSError("disk says no")
        return real(src, dst)

    monkeypatch.setattr(npp.os, "replace", flaky)
    with pytest.raises(OSError):
        npp.write_preview(tmp_path, _pv(200, "new"))
    monkeypatch.undo()
    assert _read(d / "preview.json")["tag"] == "old" and (d / "marks.json").exists() and (d / "marks.log").exists()
    assert sorted(p.name for p in d.iterdir()) == ["marks.json", "marks.log", "preview.json"]


def test_a_preview_that_cannot_be_written_out_leaves_the_old_one_untouched_and_no_temporary_file(tmp_path):
    d = tmp_path / "newpeople"
    npp.write_preview(tmp_path, _pv(100, "old"))
    with pytest.raises(TypeError):
        npp.write_preview(tmp_path, {"built_at": 200, "groups": [], "bad": object()})
    assert _read(d / "preview.json")["tag"] == "old" and sorted(p.name for p in d.iterdir()) == ["preview.json"]


# ---------------------------------------------------------------------------------------------- the server --
def _photo(sid):
    return {"sighting_id": sid, "day": "2026-12-01", "url": URL.format(sid), "confirmed": True}


def _preview(n_groups=3, pics=4, built_at=BUILT, bad=(), boom=()):
    groups = []
    for g in range(n_groups):
        pictures = [{"sighting_id": f"sidG{g}P{j}", "day": "2026-12-13" if j % 2 == 0 else DAY,
                     "url": NOT_UPLOADED if (g, j) in bad else (IMAGE_PREFIX + "boom.jpg") if (g, j) in boom
                     else URL.format(f"sidG{g}P{j}"), "seed": j < 2} for j in range(pics)]
        groups.append({"pictures": pictures, "n_seeds": 2, "n_grown": pics - 2, "days": ["2026-12-13", DAY],
                       "cameras": 1, "clashes": 0, "near": [], "pieces": 2 if g == 0 else 1,
                       "listed_like": [["pA3", 0.8812]] if g == 0 else [["pZ9", 0.7], ["pB3", 0.659]] if g == 1 else []})
    return {"facility_id": FAC, "day": DAY, "nights": 7, "built_at": built_at, "bars": {"pair": 0.123456, "join": 0.5, "merge": 0.7312},
            "candidates": 11, "dropped": 0, "leak": [171, 1],
            "night_reports": [{"day": DAY, "status": "used", "faces": 30, "clear": 10, "listed_people": 2,
                               "candidates": 11, "gate": 0.3, "pair": 0.12, "join": 0.5}], "groups": groups}


def _fetch(fetched):
    def fetch(url):
        fetched.append(url)
        if "boom" in url:
            raise OSError("the picture site is down")
        return b"JPEG"
    return fetch


@pytest.fixture
def srv(tmp_path):
    """A page server over a root with refs.json (H1, H2 with pictures; H3 without) and no preview yet."""
    root = tmp_path / "verify"
    root.mkdir()
    people = [{"person_id": "pA3", "key": "H1", "name": "", "photos": [_photo("r1"), _photo("r2")]},
              {"person_id": "pB3", "key": "H2", "name": "", "photos": [_photo("r3")]},
              {"person_id": "pC3", "key": "H3", "name": "", "photos": []}]
    (root / "refs.json").write_text(json.dumps({"facility_id": FAC, "built_at": 5, "people": people}))
    fetched: list[str] = []
    store = Store(root, fetch=_fetch(fetched))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield SimpleNamespace(base=f"http://127.0.0.1:{httpd.server_address[1]}", root=root, dir=root / "newpeople",
                          fetched=fetched, store=store)
    httpd.shutdown()


def _put(srv, **kw):
    return npp.write_preview(srv.root, _preview(**kw))


def _get(srv, path, headers=None):
    return _req(srv.base + path, None, headers)


def _send(srv, body, path=MARKS, headers=REVIEW):
    code, out = _req(srv.base + path, json.dumps(body).encode(), headers, "POST")
    return code, (json.loads(out) if code in (200, 400) else out)


def _save(srv, group=0, **fields):
    return _send(srv, {"built_at": BUILT, "group": group, "reviewer": "me", **fields})


def _saved(srv):
    return json.loads((srv.dir / "marks.json").read_text())


def _saved_aside(srv, built_at):
    return json.loads((srv.dir / f"marks_{built_at}.json").read_text())


def _refused(srv, body, word=None):
    """The save is refused with 400 and nothing was written."""
    code, out = _send(srv, body)
    assert code == 400 and "error" in out, (body, code, out)
    if word:
        assert word in out["error"], (body, out)
    assert not (srv.dir / "marks.json").exists() and not (srv.dir / "marks.log").exists(), body
    assert not (srv.dir / "marks.json.tmp").exists(), body


def test_the_page_is_404_and_so_are_its_pictures_until_a_preview_exists(srv):
    assert _get(srv, "/new") == (404, b"no preview yet")
    assert _get(srv, "/new/img/0/0")[0] == 404
    assert json.loads(_get(srv, MARKS)[1]) == {"built_at": None, "groups": {}}
    code, out = _send(srv, {"built_at": BUILT, "group": 0, "one": "yes"})
    assert code == 400 and "no preview" in out["error"] and not srv.dir.exists()


def test_a_preview_file_that_is_missing_not_json_not_an_object_or_without_a_list_of_groups_is_none_and_never_raises(srv):
    assert srv.store.new.preview() is None
    srv.dir.mkdir()
    for text in ("{not json", "[1]", "7", "", '{"groups": {}}', '{"groups": "x"}', '{"groups": [1]}', '{"built_at": 1}'):
        (srv.dir / "preview.json").write_text(text)
        assert srv.store.new.preview() is None, text
        assert _get(srv, "/new")[0] == 404, text
    (srv.dir / "preview.json").write_bytes(b"\xff\xfe\x00")
    assert srv.store.new.preview() is None
    (srv.dir / "preview.json").write_text('{"groups": []}')
    assert srv.store.new.preview() == {"groups": []}


def test_the_pages_data_and_markup_hold_no_picture_link_and_no_sighting_id(srv):
    _put(srv, bad=((0, 2),))
    code, page = _get(srv, "/new")
    text = page.decode()
    assert code == 200
    for leak in (IMAGE_PREFIX, "https://", ".jpg", "sidG", "sighting_id", "boom"):
        assert leak not in text, leak
    marks = _get(srv, MARKS)[1].decode()
    assert "sidG" not in marks and IMAGE_PREFIX not in marks


def test_the_pages_data_and_markup_hold_no_person_id_not_even_for_a_group_that_looks_like_a_listed_person(srv):
    _put(srv)  # group 0 looks like pA3, group 1 like pZ9 (not on the list) and pB3
    text = _get(srv, "/new")[1].decode()
    assert "Looks like " in text and "a listed person" in text
    for pid in ("pA3", "pB3", "pC3", "pZ9"):
        assert pid not in text, pid
    assert not any(pid in _get(srv, MARKS)[1].decode() for pid in ("pA3", "pB3", "pZ9"))


def test_the_pages_data_carries_counts_dates_and_places_per_group_and_the_listed_people_with_pictures(srv):
    pv = _preview()
    pv["groups"][0]["near"] = [[1, 0.7123], [7, 0.9], [1], "x"]  # one good entry; a group that is not there and junk are dropped
    pv["groups"][1]["n_grown"] = 9  # more grown pictures than are shown
    npp.write_preview(srv.root, pv)
    d = _data(_get(srv, "/new")[1])
    assert (d["built_at"], d["day"], d["nights"], d["leak"], d["marks"]) == (BUILT, DAY, 7, [171, 1], {})
    assert d["bars"] == {"pair": 0.12, "join": 0.5, "merge": 0.73}  # rounded to 2
    assert d["night_reports"] == [{"day": DAY, "status": "used", "candidates": 11}]
    assert d["groups"][0] == {"n": 4, "seeds": 2, "days": ["2026-12-13", DAY, "2026-12-13", DAY], "n_seeds": 2,
                              "n_grown": 2, "nights": 2, "cameras": 1, "clashes": 0, "near": [[1, 0.7123]], "pieces": 2,
                              "listed_like": [["H1", 0.88]]}
    assert d["groups"][1]["listed_like"] == [["a listed person", 0.7], ["H2", 0.66]] and d["groups"][2]["listed_like"] == []
    assert (d["groups"][1]["n"], d["groups"][1]["n_grown"], d["groups"][1]["pieces"]) == (4, 9, 1)
    assert [(p["key"], p["label"], p["photos"], p["ref"], p["days"]) for p in d["people"]] == [
        ("H1", "H1", 2, 0, ["2026-12-01"] * 2), ("H2", "H2", 1, 1, ["2026-12-01"])]  # H3 has no pictures: no reference row
    assert d["listed"] == [{"key": "H1", "label": "H1", "photos": 2}, {"key": "H2", "label": "H2", "photos": 1},
                           {"key": "H3", "label": "H3", "photos": 0}]  # but every listed person can be named in "Who?"
    assert all({"name", "unconf", "removed"} <= set(p) for p in d["people"])


def test_a_group_without_a_valid_piece_count_counts_as_one_piece_and_a_preview_without_a_merge_bar_gives_none(srv):
    pv = _preview(n_groups=4)
    del pv["groups"][0]["pieces"]
    pv["groups"][1]["pieces"] = -3
    pv["groups"][2]["pieces"] = True
    pv["groups"][3]["pieces"] = 5
    del pv["bars"]["merge"]
    npp.write_preview(srv.root, pv)
    d = _data(_get(srv, "/new")[1])
    assert [g["pieces"] for g in d["groups"]] == [1, 1, 1, 5] and d["bars"]["merge"] is None


def test_the_page_header_of_a_joined_group_names_its_pieces_only_when_there_are_several(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    assert '(G.pieces > 1 ? t("card_pieces", {pieces: G.pieces}) : "")' in page
    assert _data(_get(srv, "/new")[1])["groups"][0]["pieces"] == 2


def test_the_page_script_declares_none_of_the_shared_enlarged_views_globals_again(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    for declared in ("const NOTE ", "const Z ", "const ZT ", "function zoom(", "function unzoom(", "function refRow(",
                     "function zoomRef(", "function nameBox(", "function nameButton(", "const LANG ", "const ZOOM_TXT "):
        assert page.count(declared) == 1, declared  # the one in the shared block, or in the small script before it
    assert "\\" not in page.split("const D = ", 1)[1]  # this page's own script has no backslash to double


def test_the_page_offers_the_controls_and_texts_the_owner_asked_for(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    for needed in ("Possible unregistered people", "Nothing on this page changes any label", "Your name", "Judged ",
                   "People on the list (reference pictures)", "/fixref/", "/new/img/", 'loading = "lazy"', "joined afterwards",
                   "Not this person", "Put it back", "One person?", "Not on the list (a new person)", "— choose —",
                   "Same person as group", "Looks like ", "who is on the list: probably that person",
                   "(no reference pictures)", "pair(s) of pictures taken at the same moment on one camera",
                   "May be the same person as group", 'localStorage.getItem("reviewer")', " pieces",
                   't("card_pieces"', "pieces joined at", "that joined afterwards"):
        assert needed in page, needed  # the English texts are in the page's dictionary, the script asks for them by key


# ------------------------------------------------------------------------------------------ the languages --
CJK = re.compile("[\u4e00-\u9fff]")
NOT_CHINESE = {"none", "lang_en", "lang_zh"}  # a dash and two names of languages


def _served_json(page, name):
    return json.loads(re.search(rf"const {name} = (\{{.*\}});", page).group(1))


def _own_script(page):
    """The page's own script after the dictionary: where the texts are only asked for by key."""
    return page.split("const $ = ", 1)[1]


def test_the_chinese_and_english_dictionaries_have_exactly_the_same_keys():
    assert set(npp.TEXT) == {"zh", "en"} and set(npp.TEXT["zh"]) == set(npp.TEXT["en"])


def test_every_chinese_text_but_a_dash_and_the_names_of_the_languages_holds_a_chinese_character():
    assert [k for k, v in npp.TEXT["zh"].items() if k not in NOT_CHINESE and not CJK.search(v)] == []
    assert not any(CJK.search(npp.TEXT["en"][k]) for k in npp.TEXT["en"] if k != "lang_zh")  # English holds none


def test_every_key_the_page_script_asks_for_is_in_both_dictionaries_and_every_key_is_asked_for(srv):
    _put(srv)
    script = _own_script(_get(srv, "/new")[1].decode())
    asked = set(re.findall(r'(?<![A-Za-z_.])t\("([A-Za-z_]+)"', script))
    assert asked and asked <= set(npp.TEXT["zh"]) and asked <= set(npp.TEXT["en"])
    unused = [k for k in npp.TEXT["en"] if not k.startswith("st_") and f'"{k}"' not in script]
    assert unused == []  # a key nobody asks for is a text nobody sees


def test_the_chinese_texts_with_placeholders_hold_the_same_placeholders_as_the_english_ones():
    name = re.compile(r"[{]([A-Za-z_]+)(?:[|][a-z]+)?[}]")
    assert {k: set(name.findall(v)) for k, v in npp.TEXT["zh"].items()} == {k: set(name.findall(v)) for k, v in
                                                                            npp.TEXT["en"].items()}
    assert not any("|" in v for v in npp.TEXT["zh"].values())  # the plural syntax is for English only


def test_the_texts_that_are_appended_start_with_a_dot_and_a_space_in_both_languages():
    for lang in ("zh", "en"):
        for key in ("taken", "joined_after", "marked_wrong", "summary_open", "card_pieces"):
            assert npp.TEXT[lang][key].startswith(" · "), (lang, key)


def test_the_shared_views_texts_exist_in_both_languages_with_the_same_keys_as_the_default_ones():
    assert npp.ZOOM_TXT["en"] == verify.ZOOM_TEXT_EN
    assert set(npp.ZOOM_TXT["zh"]) == set(verify.ZOOM_TEXT_EN)
    assert all(CJK.search(v) for v in npp.ZOOM_TXT["zh"].values())
    assert all("{n}" in npp.ZOOM_TXT[lang]["show"] for lang in ("zh", "en"))


def test_the_served_page_is_chinese_by_default_and_carries_both_dictionaries_and_the_language_switch(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    assert page.startswith('<!doctype html><html lang="zh-Hans">') and f"<title>{npp.TEXT['zh']['title']}</title>" in page
    assert _served_json(page, "TXT") == npp.TEXT and _served_json(page, "ZOOM_TXT") == npp.ZOOM_TXT
    assert 'localStorage.getItem("lang") === "en" ? "en" : "zh"' in page  # anything but "en" is Chinese
    assert 'localStorage.setItem("lang", code); } catch (e) {} location.reload();' in page
    assert 'id="langs"' in page and '"lang_zh"' in _own_script(page) and '"lang_en"' in _own_script(page)
    assert 'document.documentElement.lang = LANG === "en" ? "en" : "zh-Hans"' in page and "document.title = t(" in page


def test_the_language_is_decided_in_a_script_before_the_shared_view_and_the_view_is_given_its_texts(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    assert page.index("const LANG = ") < page.index("window.ZOOM_TEXT = ZOOM_TXT[LANG];") < page.index("const ZT = ")
    assert page.index("const ZT = ") < page.index("const D = ")


def test_no_english_sentence_of_the_old_page_is_left_in_the_markup_or_the_script_outside_the_dictionaries(srv):
    _put(srv)
    page = _get(srv, "/new")[1].decode()
    markup = re.sub(r"<script>.*?</script>", "", page, flags=re.S)
    for english in ("Possible unregistered people", "Your name", "The nights", "all nights", "People on the list"):
        assert english not in markup and english not in _own_script(page), english
        assert english in page  # it is in the English dictionary, which the page carries


def test_the_night_page_and_the_batch_page_still_show_the_english_shared_view_texts_and_set_nothing(tmp_path):
    root = _night_root(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root, fetch=lambda url: b"JPEG")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        for path in (f"/n/{NIGHT}", "/fix/p/pA3"):
            page = _req(base + path)[1].decode()
            assert json.dumps(verify.ZOOM_TEXT_EN, ensure_ascii=False) in page, path
            assert "window.ZOOM_TEXT =" not in page and "ZOOM_TXT" not in page and "const LANG" not in page, path
            assert "window.ZOOM_TEXT || {}" in page and "<button id=\"zclose\">Close (Esc)</button>" in page, path
    finally:
        httpd.shutdown()


def test_the_shared_views_english_texts_are_the_ones_it_showed_before_it_took_them_from_a_dictionary():
    assert verify.ZOOM_TEXT_EN == {"note": "board's name, not confirmed", "removed": "removed: not this person",
                                   "none_left": "no reference pictures left", "hide": "hide removed",
                                   "show": "{n} removed · show", "close": "Close (Esc)",
                                   "failed": " · the picture did not load"}
    for use in ("const NOTE = ZT.note;", "im.title = ZT.removed;", 'note("muted", ZT.none_left);', "ZT.failed; };",
                'shown ? ZT.hide : ZT.show.replace("{n}", gone.length)', 'getElementById("zclose").textContent = ZT.close;'):
        assert use in verify._ZOOM, use


def test_a_picture_is_served_only_for_a_shown_picture_of_a_group_whose_link_is_an_uploaded_one(srv):
    _put(srv, bad=((0, 2),), boom=((1, 0),))
    code, body = _get(srv, "/new/img/0/1")
    assert (code, body) == (200, b"JPEG") and srv.fetched == [URL.format("sidG0P1")]
    for path in ("/new/img/0/4", "/new/img/3/0", "/new/img/0/99999", "/new/img/0/2", "/new/img/-1/0", "/new/img/0/x",
                 "/new/img/0", "/new/img/0/1/2"):
        assert _get(srv, path)[0] == 404, path
    assert srv.fetched == [URL.format("sidG0P1")]  # none of those reached the picture site
    assert _get(srv, "/new/img/1/0")[0] == 502  # the picture site failing is a 502, not a dropped connection


def test_a_negative_group_or_picture_number_is_no_picture_instead_of_counting_from_the_end(srv):
    assert srv.store.new.image(0, 0) is None  # no preview yet
    _put(srv)
    assert srv.store.new.image(0, 0) == b"JPEG"
    assert srv.store.new.image(-1, 0) is None and srv.store.new.image(0, -1) is None and srv.fetched == [URL.format("sidG0P0")]


def test_a_picture_is_sent_as_a_jpeg_that_may_be_kept_for_an_hour_and_privately(srv):
    _put(srv)
    r = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(srv.base + "/new/img/0/0", timeout=5)
    assert r.headers["Content-Type"] == "image/jpeg" and r.headers["Cache-Control"] == "private, max-age=3600"


def test_the_list_page_shows_a_to_do_card_for_the_preview_only_when_there_is_one(srv):
    assert "href='/new'" not in _get(srv, "/")[1].decode()
    _put(srv)
    assert ("<a class=card href='/new'><b class=num>3</b> 可能未登记的人 · possible unregistered people (groups)</a>"
            in _get(srv, "/")[1].decode())


# ------------------------------------------------------------------------------------------------ the answers --
def test_a_save_for_a_group_number_that_is_not_a_group_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in (3, -1, True, "0", 0.0, None, [0]):
        _refused(srv, {"built_at": BUILT, "group": bad, "one": "yes"}, "group")
    _refused(srv, {"built_at": BUILT, "one": "yes"}, "group")


def test_a_one_that_is_not_yes_no_cant_or_null_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in ("maybe", 1, True, ["yes"], "Yes", ""):
        _refused(srv, {"built_at": BUILT, "group": 0, "one": bad}, "one")


def test_a_who_that_is_not_new_cant_null_or_the_key_of_a_listed_person_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in ("H9", 5, ["H1"], "NEW", "pA3", "", True):  # pA3 is a person id, not a key
        _refused(srv, {"built_at": BUILT, "group": 0, "who": bad}, "who")


def test_a_same_as_that_is_this_group_a_missing_group_or_not_a_whole_number_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in (0, 3, -1, True, "1", 1.0, [1]):
        _refused(srv, {"built_at": BUILT, "group": 0, "same_as": bad}, "same_as")


def test_a_wrong_list_that_is_not_a_list_of_shown_picture_numbers_of_the_group_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in ([4], [-1], [True], ["0"], "0", {"0": 1}, [0, 9], [1.0], 2, None):
        _refused(srv, {"built_at": BUILT, "group": 0, "wrong": bad}, "wrong")


def test_a_wrong_number_is_checked_against_the_pictures_shown_of_that_group_not_the_ones_it_has(srv):
    pv = _preview()
    pv["groups"][1]["pictures"] = pv["groups"][1]["pictures"][:2]  # two shown, however many it has
    pv["groups"][1]["n_grown"] = 50
    npp.write_preview(srv.root, pv)
    assert _save(srv, 1, wrong=[1])[0] == 200
    again = _save(srv, 1, wrong=[2])
    assert again[0] == 400 and "wrong" in again[1]["error"]
    assert _saved(srv)["groups"]["1"]["wrong"] == [1]


def test_a_save_made_for_other_groups_than_the_ones_on_disk_is_refused_with_a_reload_message(srv):
    _put(srv)
    for stale in (BUILT - 1, BUILT + 1, True, str(BUILT), None, 1000.0):
        _refused(srv, {"built_at": stale, "group": 0, "one": "yes"}, "reload")
    _refused(srv, {"group": 0, "one": "yes"}, "reload")


def test_a_save_that_is_not_an_object_or_names_no_answer_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    for bad in ([1, 2], "text", 7, None):
        _refused(srv, bad)
    _refused(srv, {"built_at": BUILT, "group": 0}, "nothing to save")
    _refused(srv, {"built_at": BUILT, "group": 0, "colour": "red", "at": 5, "reviewer": "me"}, "nothing to save")


def test_a_save_answers_with_the_whole_saved_marks_and_the_first_one_writes_the_previews_build_time(srv):
    _put(srv)
    code, out = _save(srv, 1, one="yes", who="H2")
    assert code == 200 and out["built_at"] == BUILT and set(out["groups"]) == {"1"}
    row = out["groups"]["1"]
    assert (row["one"], row["who"], row["reviewer"]) == ("yes", "H2", "me") and type(row["at"]) is int
    assert _saved(srv) == out and json.loads(_get(srv, MARKS)[1]) == out
    assert _save(srv, 2, who="new")[1]["groups"].keys() == {"1", "2"}


def test_a_listed_person_with_or_without_reference_pictures_new_and_cant_are_the_answers_to_who(srv):
    _put(srv)
    for who in ("H1", "H2", "H3", "new", "cant", None):  # H3 is registered but has no reference pictures
        assert _save(srv, 0, who=who)[0] == 200, who


def test_two_saves_of_different_fields_of_one_group_add_up_and_a_field_left_out_stays(srv):
    _put(srv)
    _save(srv, 0, one="yes")
    _save(srv, 0, who="new")
    _save(srv, 0, same_as=2)
    out = _save(srv, 0, wrong=[3, 1, 1])[1]
    assert {k: out["groups"]["0"][k] for k in ("one", "who", "same_as", "wrong")} == {
        "one": "yes", "who": "new", "same_as": 2, "wrong": [1, 3]}  # sorted, no repeats
    assert _saved(srv) == out


def test_a_saved_wrong_list_is_replaced_by_the_next_one_and_an_empty_list_clears_it(srv):
    _put(srv)
    _save(srv, 0, wrong=[1, 2])
    assert _save(srv, 0, wrong=[3])[1]["groups"]["0"]["wrong"] == [3]
    out = _save(srv, 0, one="no", wrong=[])[1]
    assert "wrong" not in out["groups"]["0"] and out["groups"]["0"]["one"] == "no"


def test_a_field_sent_as_null_is_cleared_the_others_stay_and_a_group_left_with_no_answer_is_dropped(srv):
    _put(srv)
    _save(srv, 0, one="yes", who="H1", same_as=1)
    _save(srv, 1, one="no")
    out = _save(srv, 0, one=None, same_as=None)[1]
    assert {k for k in out["groups"]["0"] if k in ("one", "who", "same_as", "wrong")} == {"who"} and out["groups"]["0"]["who"] == "H1"
    out = _save(srv, 0, who=None)[1]
    assert set(out["groups"]) == {"1"} and out["groups"]["1"]["one"] == "no"  # nothing left for group 0, and group 1 is untouched
    assert _saved(srv) == out


def test_a_save_touches_only_its_own_group(srv):
    _put(srv)
    first = _save(srv, 0, one="yes", who="new")[1]["groups"]["0"]
    _save(srv, 1, one="no")
    assert _saved(srv)["groups"]["0"] == first


def test_the_saved_row_keeps_the_time_and_the_reviewer_cut_to_forty_characters(srv, monkeypatch):
    _put(srv)
    monkeypatch.setattr("vbb_reid_server.newpeople_page.time.time", lambda: 100)
    row = _send(srv, {"built_at": BUILT, "group": 0, "one": "yes", "reviewer": "x" * 60})[1]["groups"]["0"]
    assert (row["at"], row["reviewer"]) == (100, "x" * 40)


def test_each_save_adds_one_log_line_naming_the_group_the_fields_sent_and_the_reviewer(srv, monkeypatch):
    _put(srv)
    monkeypatch.setattr("vbb_reid_server.newpeople_page.time.time", lambda: 100)
    _save(srv, 2, one="yes")
    _send(srv, {"built_at": BUILT, "group": 0, "wrong": [1], "who": "new", "reviewer": "you"})
    _save(srv, 2, one=None)
    lines = [json.loads(x) for x in (srv.dir / "marks.log").read_text().splitlines()]
    assert lines == [{"at": 100, "group": 2, "fields": ["one"], "reviewer": "me"},
                     {"at": 100, "group": 0, "fields": ["who", "wrong"], "reviewer": "you"},
                     {"at": 100, "group": 2, "fields": ["one"], "reviewer": "me"}]


def test_a_refused_save_adds_no_log_line(srv):
    _put(srv)
    _save(srv, 0, one="yes")
    before = (srv.dir / "marks.log").read_text()
    assert _save(srv, 0, one="maybe")[0] == 400 and _save(srv, 7, one="yes")[0] == 400
    assert (srv.dir / "marks.log").read_text() == before


def test_a_marks_file_that_is_damaged_or_belongs_to_another_build_is_refused_and_never_written_over(srv):
    _put(srv)
    srv.dir.mkdir(exist_ok=True)
    f = srv.dir / "marks.json"
    for text in ("{not json", "[1, 2]", "7", '{"built_at": 1000, "groups": []}', '{"built_at": 1000}',
                 '{"built_at": 1000, "groups": "x"}', '{"built_at": 999, "groups": {}}', '{"groups": {}}',
                 '{"built_at": true, "groups": {}}', '{"built_at": 1000, "groups": {"0": 5}}'):
        f.write_text(text)
        code, out = _save(srv, 0, one="yes")
        assert code == 400 and "newpeople/marks.json" in out["error"], (text, out)
        assert f.read_text() == text and not (srv.dir / "marks.log").exists() and not (srv.dir / "marks.json.tmp").exists(), text


def test_a_damaged_marks_file_is_still_answered_on_get_with_the_error_and_no_marks_and_the_page_opens(srv):
    _put(srv)
    srv.dir.mkdir(exist_ok=True)
    f = srv.dir / "marks.json"
    for text in ("{not json", '{"built_at": 1000, "groups": []}', '{"built_at": 999, "groups": {"0": {"one": "yes"}}}',
                 '{"groups": {}}'):
        f.write_text(text)
        code, body = _get(srv, MARKS)
        out = json.loads(body)
        assert code == 200 and out["built_at"] is None and out["groups"] == {} and "newpeople/marks.json" in out["error"], text
        page = _get(srv, "/new")
        assert page[0] == 200 and _data(page[1])["marks"] == {}, text


def test_a_marks_file_of_this_build_is_read_back_by_get_and_the_page(srv):
    _put(srv)
    _save(srv, 0, one="yes", who="new")
    out = json.loads(_get(srv, MARKS)[1])
    assert "error" not in out and out["groups"]["0"]["who"] == "new"
    assert _data(_get(srv, "/new")[1])["marks"]["0"]["one"] == "yes"


def test_a_save_from_a_page_that_loaded_before_a_rebuild_is_refused_and_the_old_answers_moved_aside(srv):
    _put(srv)
    _save(srv, 0, one="yes")
    _put(srv, built_at=BUILT + 50)
    code, out = _save(srv, 0, one="no")
    assert code == 400 and "reload" in out["error"]
    assert not (srv.dir / "marks.json").exists() and _saved_aside(srv, BUILT)["groups"]["0"]["one"] == "yes"
    assert json.loads(_get(srv, MARKS)[1]) == {"built_at": None, "groups": {}}
    assert _send(srv, {"built_at": BUILT + 50, "group": 0, "one": "no"})[0] == 200


def test_a_post_without_the_review_header_the_json_type_or_with_a_foreign_host_is_refused_and_nothing_is_saved(srv):
    _put(srv)
    body = {"built_at": BUILT, "group": 0, "one": "yes"}
    assert _send(srv, body, headers={"Content-Type": "application/json"})[0] == 403
    assert _send(srv, body, headers={"X-Review": "1"})[0] == 403
    assert _send(srv, body, headers={"Content-Type": "text/plain", "X-Review": "1"})[0] == 403
    assert _send(srv, body, headers=REVIEW | {"Host": "evil.example"})[0] == 403
    assert not (srv.dir / "marks.json").exists()
    assert _send(srv, body)[0] == 200


def test_a_get_with_a_foreign_host_name_is_refused_on_every_route_of_the_page(srv):
    _put(srv)
    for path in ("/new", MARKS, "/new/img/0/0"):
        assert _get(srv, path, {"Host": "evil.example"})[0] == 403, path
    assert srv.fetched == []


def test_five_saves_at_once_for_five_different_groups_all_land_because_the_read_merge_write_is_one_step(srv, monkeypatch):
    _put(srv, n_groups=5)
    real = verify._atomic_json

    def slow(path, obj):  # a slow disk widens the window between a save's read and its write
        time.sleep(0.05)
        real(path, obj)

    monkeypatch.setattr("vbb_reid_server.verify._atomic_json", slow)
    start, results = threading.Barrier(5), {}

    def save_one(i):
        start.wait()
        results[i] = _save(srv, i, one="yes", who="new")[0]

    threads = [threading.Thread(target=save_one, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert results == {i: 200 for i in range(5)}
    assert sorted(_saved(srv)["groups"]) == ["0", "1", "2", "3", "4"]
    assert len((srv.dir / "marks.log").read_text().splitlines()) == 5


def test_five_saves_at_once_for_different_fields_of_one_group_all_land(srv, monkeypatch):
    _put(srv, n_groups=5)
    real = verify._atomic_json
    monkeypatch.setattr("vbb_reid_server.verify._atomic_json", lambda path, obj: (time.sleep(0.05), real(path, obj))[1])
    start, results = threading.Barrier(4), {}
    changes = [{"one": "no"}, {"who": "H1"}, {"same_as": 3}, {"wrong": [0, 3]}]

    def save_one(i):
        start.wait()
        results[i] = _save(srv, 0, **changes[i])[0]

    threads = [threading.Thread(target=save_one, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert results == {i: 200 for i in range(4)}
    row = _saved(srv)["groups"]["0"]
    assert (row["one"], row["who"], row["same_as"], row["wrong"]) == ("no", "H1", 3, [0, 3])


# ---------------------------------------------------------------------------------------------------- the command --
TOKEN = "t0ken-abcdefghijklmnop"


class StubClient:
    def __init__(self, base, token):
        self.token = token

    def redact(self, text):
        return str(text).replace(self.token, "***")


@pytest.fixture
def cmd(tmp_path, monkeypatch):
    """``newpeople-build`` with the backend client and the build replaced; -> (run it, what the build was given)."""
    monkeypatch.setattr("vbb_reid_server.api.BackendClient", StubClient)
    (tmp_path / "token").write_text(TOKEN + "\n")
    given: dict = {}

    def run(*extra):
        return cli.main(["newpeople-build", "--backend", "https://backend.example/api", "--token-file", str(tmp_path / "token"),
                         "--facility", FAC, "--emb", str(tmp_path / "emb"), "--runs", str(tmp_path / "runs"),
                         "--verify-root", str(tmp_path / "verify"), *extra])

    return run, given, tmp_path


def test_the_command_builds_for_the_last_day_it_is_given_writes_the_preview_and_prints_counts_only(cmd, monkeypatch, capsys):
    run, given, tmp_path = cmd

    def build(client, facility, day, **kw):
        given.update(facility=facility, day=day, **kw)
        return _preview(n_groups=2)

    monkeypatch.setattr(npp, "build_preview", build)
    assert run("--day", "2026-12-10..2026-12-12", "--nights", "3", "--test-runs") == 0
    assert (given["facility"], given["day"], given["nights"], given["test_runs"], given["tz_name"]) == (
        FAC, "2026-12-12", 3, True, "Asia/Shanghai")
    assert given["runs_dir"] == tmp_path / "runs" and given["emb_root"] == tmp_path / "emb"
    out = capsys.readouterr().out
    assert "2 group(s) holding 8 picture(s)" in out and "171" in out and f"{DAY}: used, 11 candidate(s)" in out
    assert str(tmp_path / "verify" / "newpeople" / "preview.json") in out
    assert TOKEN not in out and "sidG" not in out and IMAGE_PREFIX not in out
    assert _read(tmp_path / "verify" / "newpeople" / "preview.json")["built_at"] == BUILT


def test_the_command_defaults_to_seven_nights_ending_yesterday(cmd, monkeypatch):
    run, given, _ = cmd
    monkeypatch.setattr(npp, "build_preview", lambda client, facility, day, **kw: given.update(day=day, **kw) or _preview())
    run()
    assert given["nights"] == 7 and given["test_runs"] is False
    assert given["day"] == (datetime.now(ZoneInfo("Asia/Shanghai")).date() - timedelta(days=1)).isoformat()


def test_a_failing_build_stops_with_a_message_that_never_holds_the_token_and_writes_nothing(cmd, monkeypatch):
    run, _, tmp_path = cmd

    def build(client, facility, day, **kw):
        raise BackendError("worker/references/pull", 500, f"refused for {TOKEN}")

    monkeypatch.setattr(npp, "build_preview", build)
    with pytest.raises(SystemExit) as e:
        run("--day", DAY)
    assert "FAILED" in str(e.value) and TOKEN not in str(e.value) and "***" in str(e.value)
    assert not (tmp_path / "verify").exists()


def test_a_token_file_that_cannot_be_read_stops_the_command_with_its_name_and_no_traceback(cmd):
    run, _, tmp_path = cmd
    (tmp_path / "token").unlink()
    with pytest.raises(SystemExit) as e:
        run("--day", DAY)
    assert "cannot read token file" in str(e.value)
