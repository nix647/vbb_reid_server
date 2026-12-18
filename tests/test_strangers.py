"""Confirmed unregistered people in the nightly run (docs/DESIGN_nightly_regroup.md, "Confirmed strangers in the nightly run
(#175)"): the registry, ``confirm`` (N13), ``night`` (N12 rows and N14 retirement) and ``report``. Made-up ids only.

``confirm`` runs on real files: a preview and its answers, run records, label files and a face cache of facility 3 (the
fixtures of test_newpeople_page.py). ``night`` replaces the window loader and ``assign`` with fixed answers where a test is
about the registry or the rows, and uses the real ``assign`` on exact synthetic geometry (test_newpeople.py's ``Faces``)
where a test is about the two working together.
"""

from __future__ import annotations

import base64
import fcntl
import json
import os
import re
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest
from helpers import FACE_ID, basis, near, unit
from test_newpeople import DIM, Faces, add_listed
from test_newpeople_page import DAY, FAC, FakeClient, World
from test_newpeople_page import _row as _pulled_row
from vbb_reid_server.api import day_start_ms
from vbb_reid_server import strangers
from vbb_reid_server.newpeople import Assigned, Face, NightBars, Params

DAY0, DAY2 = "2026-12-13", "2026-12-15"
B1, B2 = 1000, 2000
URL = "https://cdn.example/x.jpg"
YES_NEW = {"one": "yes", "who": "new"}
ID_PATTERN = re.compile(r"^m_[0-9a-f]{12}$")
A_ID, B_ID, C_ID = ("m_" + c * 12 for c in "abc")  # made-up stranger ids; their tails are "aaaa", "bbbb", "cccc"


# ------------------------------------------------------------------------------------------- the registry --
def _src(built, rows, *, groups=(0,)):
    rows = np.asarray(rows, dtype=np.float32)
    return {"built_at": built, "groups": list(groups),
            "seeds": [{"sighting_id": f"seed{built}x{i}", "day": DAY} for i in range(len(rows))],
            "vectors": strangers._encode(rows)}


def _st(tag, *, status="active", sources=None, created=100):
    rows = [[1, 0, 0, 0], [0, 1, 0, 0]]
    return {"id": "m_" + tag * 12, "created_at": created, "status": status, "retired_at": None, "named_as": None,
            "sources": [_src(B1, rows)] if sources is None else sources}


def _registry(people, *, facility=FAC, model=FACE_ID, dim=4):
    return {"version": 1, "facility_id": facility, "face_model_id": model, "dim": dim, "strangers": list(people)}


def _put(root, reg):
    folder = root / "newpeople"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strangers.json").write_text(json.dumps(reg))
    return folder / "strangers.json"


@pytest.fixture
def root(tmp_path):
    return tmp_path / "verify"


def test_a_missing_registry_loads_as_none(root):
    assert strangers.load(root) is None
    assert strangers.load(root / "nowhere") is None


def test_a_valid_registry_loads_as_it_was_written_and_its_vectors_decode_to_the_seeds_by_dim(root):
    reg = _registry([_st("a"), _st("b", status="withdrawn"), _st("c", status="retired")])
    _put(root, reg)
    assert strangers.load(root) == reg
    assert strangers._decode(reg["strangers"][0]["sources"][0]["vectors"], 2, 4).tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_vectors_are_float32_little_endian_base64_of_the_rows_in_seed_order():
    raw = base64.b64decode(strangers._encode(np.array([[1.0, 2.0], [3.0, 4.0]])))
    assert raw == np.array([1, 2, 3, 4], dtype="<f4").tobytes() and len(raw) == 16


def _damage(fn):
    def apply(reg):
        fn(reg)
        return reg
    return apply


def _first(reg):
    return reg["strangers"][0]


BAD = {
    "version_2": _damage(lambda r: r.update(version=2)),
    "version_text": _damage(lambda r: r.update(version="1")),
    "version_true": _damage(lambda r: r.update(version=True)),
    "no_facility": _damage(lambda r: r.pop("facility_id")),
    "no_model": _damage(lambda r: r.update(face_model_id="")),
    "dim_zero": _damage(lambda r: r.update(dim=0)),
    "dim_text": _damage(lambda r: r.update(dim="4")),
    "dim_true": _damage(lambda r: r.update(dim=True)),
    "dim_negative": _damage(lambda r: r.update(dim=-4)),
    "strangers_not_a_list": _damage(lambda r: r.update(strangers={})),
    "stranger_not_an_object": _damage(lambda r: r.update(strangers=[3])),
    "id_not_the_pattern": _damage(lambda r: _first(r).update(id="m_XYZ")),
    "id_with_capitals": _damage(lambda r: _first(r).update(id="m_0123456789AB")),
    "id_too_short": _damage(lambda r: _first(r).update(id="m_0123456789a")),
    "id_too_long": _damage(lambda r: _first(r).update(id="m_0123456789abc")),
    "id_without_prefix": _damage(lambda r: _first(r).update(id="0123456789ab")),
    "id_repeats": _damage(lambda r: r["strangers"][1].update(id=_first(r)["id"])),
    "status_unknown": _damage(lambda r: _first(r).update(status="gone")),
    "status_missing": _damage(lambda r: _first(r).pop("status")),
    "created_at_text": _damage(lambda r: _first(r).update(created_at="now")),
    "sources_not_a_list": _damage(lambda r: _first(r).update(sources={})),
    "source_without_build_time": _damage(lambda r: _first(r)["sources"][0].pop("built_at")),
    "source_groups_not_numbers": _damage(lambda r: _first(r)["sources"][0].update(groups=["x"])),
    "source_seeds_without_a_sighting": _damage(lambda r: _first(r)["sources"][0].update(seeds=[{"day": DAY}] * 2)),
    "vectors_too_few_rows": _damage(lambda r: _first(r)["sources"][0].update(vectors=strangers._encode([[1, 0, 0, 0]]))),
    "vectors_too_many_rows": _damage(lambda r: _first(r)["sources"][0].update(vectors=strangers._encode(np.ones((3, 4))))),
    "vectors_of_another_dim": _damage(lambda r: _first(r)["sources"][0].update(vectors=strangers._encode(np.ones((2, 3))))),
    "vectors_not_base64": _damage(lambda r: _first(r)["sources"][0].update(vectors="***")),
    "vectors_not_text": _damage(lambda r: _first(r)["sources"][0].update(vectors=[1, 2])),
    "vectors_with_nan": _damage(lambda r: _first(r)["sources"][0].update(
        vectors=strangers._encode([[np.nan, 0, 0, 0], [0, 1, 0, 0]]))),
    "vectors_with_inf": _damage(lambda r: _first(r)["sources"][0].update(
        vectors=strangers._encode([[np.inf, 0, 0, 0], [0, 1, 0, 0]]))),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_a_registry_that_is_not_exactly_the_shape_raises_value_error_naming_the_file(root, name):
    _put(root, BAD[name](_registry([_st("a"), _st("b")])))
    with pytest.raises(ValueError, match="strangers.json"):
        strangers.load(root)


@pytest.mark.parametrize("text", ["{not json", "[]", "null", "3", ""])
def test_a_registry_file_that_is_not_json_or_not_an_object_raises_value_error(root, text):
    path = _put(root, {})
    path.write_text(text)
    with pytest.raises(ValueError, match="strangers.json"):
        strangers.load(root)


def test_a_registry_file_that_is_not_readable_text_raises_value_error(root):
    path = _put(root, {})
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="strangers.json"):
        strangers.load(root)


# ----------------------------------------------------------------------------------------- N13: the people --
def _preview(n, *, seeds=3, shown=5, same_picture=None):
    """``n`` groups of ``shown`` pictures, the first ``seeds`` of them seeds; picture ``j`` of group ``g`` is ``s<g>x<j>``."""
    groups = [{"pictures": [{"sighting_id": f"s{g}x{j}", "day": DAY, "url": URL, "seed": j < seeds}
                            for j in range(shown)]} for g in range(n)]
    if same_picture:  # (group, j) takes the sighting of (group, j) already shown in another group
        (g, j), (h, k) = same_picture
        groups[g]["pictures"][j]["sighting_id"] = groups[h]["pictures"][k]["sighting_id"]
    return {"groups": groups}


REAL_ANSWERS = {
    "0": {"one": "yes", "who": "new", "wrong": [1]},
    "1": {"one": "yes", "who": "new"},
    "2": {"one": "yes", "same_as": 1},
    "3": {"one": "yes", "who": "cant"},
    "4": {"one": "no", "who": "cant"},
    # 5 was never answered and nobody links to it
    "6": {"one": "yes", "who": "new", "same_as": 0, "wrong": [0]},
    "7": {"one": "yes", "who": "pListedKey"},
    "8": {"one": "yes", "who": "new", "same_as": 9},
    "9": {"one": "yes", "who": "pListedKey"},
    "10": {"one": "yes", "who": "new", "same_as": 3},
    "11": {"one": "yes", "who": "new", "same_as": 99},
    "12": {"one": "yes"},
    "13": {"one": "yes", "who": "new", "same_as": 4},
}


def test_groups_joined_along_same_as_are_one_person_and_every_other_answer_has_its_own_skip_reason():
    people, skipped = strangers._people(_preview(14, same_picture=((6, 2), (0, 2))), REAL_ANSWERS)
    assert [p["groups"] for p in people] == [[0, 6], [1, 2]]
    assert skipped == [
        {"groups": [3, 10], "why": "cant"},  # one group says cant, the group linked to it says new
        {"groups": [4, 13], "why": "not_one_person"},  # a group answered one=no, and a yes group links to it
        {"groups": [7], "why": "listed"},
        {"groups": [8, 9], "why": "listed"},  # a new group linked to a group that is a listed person
        {"groups": [11], "why": "bad_link"},  # same_as names a group that does not exist
        {"groups": [12], "why": "no_answer"},  # one person, but nobody said who
    ]


def test_the_seeds_of_a_person_are_the_shown_seeds_nobody_marked_wrong_each_picture_once_and_never_grown_ones():
    people, _ = strangers._people(_preview(14, same_picture=((6, 2), (0, 2))), REAL_ANSWERS)
    one, two = people
    # group 0: seeds 0, 1, 2 without 1 (wrong); group 6: seeds 0, 1, 2 without 0 (wrong), and its picture 2 is group 0's
    # picture 2 again, so it counts once; pictures 3 and 4 are not seeds
    assert one["seeds"] == [("s0x0", DAY), ("s0x2", DAY), ("s6x1", DAY)]
    assert two["seeds"] == [(f"s{g}x{j}", DAY) for g in (1, 2) for j in range(3)]


def test_a_single_group_with_no_one_no_who_and_no_link_is_not_reported_but_one_with_a_who_only_is():
    people, skipped = strangers._people(_preview(3), {"1": {"wrong": [0]}, "2": {"who": "new"}})
    assert people == [] and skipped == [{"groups": [2], "why": "not_one_person"}]


def test_a_same_as_that_points_at_the_group_itself_a_bool_or_a_text_is_a_bad_link():
    answers = {"0": {"one": "yes", "who": "new", "same_as": 0}, "1": {"one": "yes", "who": "new", "same_as": True},
               "2": {"one": "yes", "who": "new", "same_as": "1"}}
    people, skipped = strangers._people(_preview(3), answers)
    assert people == [] and [(s["groups"], s["why"]) for s in skipped] == [([0], "bad_link"), ([1], "bad_link"),
                                                                           ([2], "bad_link")]


def test_a_picture_marked_wrong_with_a_number_that_is_not_a_whole_number_is_ignored_not_fatal():
    people, _ = strangers._people(_preview(1), {"0": {"one": "yes", "who": "new", "wrong": [0, "1", 1.5, None, 99]}})
    assert people[0]["seeds"] == [("s0x1", DAY), ("s0x2", DAY)]


# ------------------------------------------------------------------------------------------------ confirm --
class Env:
    """A verify root holding a preview and its answers, and the nights behind it: run records, label files, face cache."""

    def __init__(self, tmp_path):
        self.world = World(tmp_path)
        self.root = tmp_path / "verify"
        self.dir = self.root / "newpeople"
        self.dir.mkdir(parents=True)
        self.rng = np.random.default_rng(3)
        self.vecs: dict[str, dict] = {}
        self.serial = 0xA00000000000

    def new_id(self):
        self.serial += 1
        return f"{self.serial:012x}"

    def build(self, groups, answers, *, built=B1, merge=0.6, day=DAY):
        """``groups``: ``[(centre vector, seeds, grown pictures)]``; every picture gets a face near its centre."""
        vecs = self.vecs.setdefault(day, {})
        out = []
        for g, (centre, n_seeds, n_grown) in enumerate(groups):
            shown = []
            for j in range(n_seeds + n_grown):
                sid = f"b{built}g{g}p{j}"
                vecs[sid] = near(centre, 0.05, self.rng)
                shown.append({"sighting_id": sid, "day": day, "url": URL, "seed": j < n_seeds})
            out.append({"pictures": shown, "n_seeds": n_seeds, "n_grown": n_grown})
        self.world.run(day)
        self.world.faces(day, vecs)
        preview = {"facility_id": FAC, "day": day, "nights": 1, "built_at": built,
                   "bars": {"pair": 0.4, "join": 0.5, "merge": merge}, "groups": out}
        (self.dir / "preview.json").write_text(json.dumps(preview))
        self.set_marks(answers, built=built)
        return preview

    def set_marks(self, answers, *, built=B1):
        (self.dir / "marks.json").write_text(json.dumps({"built_at": built, "groups": {str(g): a for g, a in answers.items()}}))

    def confirm(self, **kw):
        kw.setdefault("log", lambda line: None)
        return strangers.confirm(self.root, facility=FAC, runs_dir=self.world.runs, emb_root=self.world.emb,
                                 new_id=self.new_id, **kw)

    @property
    def path(self):
        return self.dir / "strangers.json"

    def registry(self):
        return json.loads(self.path.read_text())

    def seeds(self, preview, g):
        return [p["sighting_id"] for p in preview["groups"][g]["pictures"] if p["seed"]]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_the_first_confirm_mints_ids_writes_the_registry_with_the_seeds_vectors_and_reports_counts_and_tails_only(env):
    pv = env.build([(basis(0), 6, 2), (basis(0), 6, 0), (basis(1), 7, 0), (basis(2), 6, 0)],
                   {0: YES_NEW, 1: {"one": "yes", "who": "new", "same_as": 0}, 2: YES_NEW})
    report = env.confirm()
    reg = env.registry()
    assert strangers.load(env.root) == reg
    assert (reg["facility_id"], reg["face_model_id"], reg["dim"]) == (FAC, FACE_ID, 32)
    assert len(reg["strangers"]) == 2 and all(ID_PATTERN.match(s["id"]) for s in reg["strangers"])
    assert len({s["id"] for s in reg["strangers"]}) == 2
    one, two = reg["strangers"]
    assert (one["status"], one["retired_at"], one["named_as"]) == ("active", None, None)
    (src,) = one["sources"]
    assert (src["built_at"], src["groups"]) == (B1, [0, 1])
    assert [x["sighting_id"] for x in src["seeds"]] == env.seeds(pv, 0) + env.seeds(pv, 1)  # grown pictures are no seeds
    assert all(x["day"] == DAY for x in src["seeds"])
    rows = strangers._decode(src["vectors"], 12, 32)
    assert np.allclose(rows[0], env.vecs[DAY][src["seeds"][0]["sighting_id"]], atol=1e-6)
    assert two["sources"][0]["groups"] == [2] and len(two["sources"][0]["seeds"]) == 7
    assert report == {
        "built_at": B1, "written": True, "withdrawn": [], "skipped": [],
        "people": [{"id_tail": one["id"][-4:], "groups": [1, 2], "seeds": 12, "left_out": 0, "what": "new"},
                   {"id_tail": two["id"][-4:], "groups": [3], "seeds": 7, "left_out": 0, "what": "new"}]}
    text = json.dumps(report)
    assert not any(s["id"] in text for s in reg["strangers"]) and "b1000" not in text


def test_a_second_identical_confirm_keeps_every_id_and_every_vector_and_writes_nothing(env):
    env.build([(basis(0), 6, 0), (basis(1), 6, 0)], {0: YES_NEW, 1: YES_NEW})
    env.confirm()
    before = env.path.read_bytes()
    report = env.confirm()
    assert env.path.read_bytes() == before
    assert [p["what"] for p in report["people"]] == ["kept", "kept"] and report["written"] is False
    assert not (env.dir / "strangers.json.prev").exists()


def test_moving_a_groups_same_as_to_another_person_of_the_same_build_keeps_both_ids_and_moves_the_seeds(env):
    pv = env.build([(basis(0), 6, 0), (basis(0), 6, 0), (basis(1), 6, 0), (basis(1), 6, 0)],
                   {0: YES_NEW, 1: {**YES_NEW, "same_as": 0}, 2: YES_NEW, 3: {**YES_NEW, "same_as": 0}})
    env.confirm()
    ids = {tuple(s["sources"][0]["groups"]): s["id"] for s in env.registry()["strangers"]}
    assert set(ids) == {(0, 1, 3), (2,)}
    env.set_marks({0: YES_NEW, 1: {**YES_NEW, "same_as": 0}, 2: YES_NEW, 3: {**YES_NEW, "same_as": 2}})
    report = env.confirm()
    now = {s["id"]: s["sources"][0] for s in env.registry()["strangers"]}
    assert set(now) == set(ids.values())  # nobody new, nobody lost
    assert now[ids[(0, 1, 3)]]["groups"] == [0, 1] and now[ids[(2,)]]["groups"] == [2, 3]
    assert [x["sighting_id"] for x in now[ids[(0, 1, 3)]]["seeds"]] == env.seeds(pv, 0) + env.seeds(pv, 1)
    assert [x["sighting_id"] for x in now[ids[(2,)]]["seeds"]] == env.seeds(pv, 2) + env.seeds(pv, 3)
    assert len(strangers._decode(now[ids[(2,)]]["vectors"], 12, 32)) == 12
    assert [p["what"] for p in report["people"]] == ["kept", "kept"] and report["written"] is True


def test_a_person_answered_no_is_withdrawn_keeps_its_id_and_comes_back_with_it_when_answered_yes_again(env):
    env.build([(basis(0), 6, 0), (basis(1), 6, 0)], {0: YES_NEW, 1: YES_NEW})
    env.confirm()
    first = {tuple(s["sources"][0]["groups"]): s for s in env.registry()["strangers"]}
    env.set_marks({0: {"one": "no"}, 1: YES_NEW})
    gone = env.confirm()
    assert gone["withdrawn"] == [first[(0,)]["id"][-4:]] and gone["skipped"] == [{"groups": [1], "why": "not_one_person"}]
    after = {s["id"]: s for s in env.registry()["strangers"]}
    assert after[first[(0,)]["id"]]["status"] == "withdrawn" and after[first[(1,)]["id"]]["status"] == "active"
    env.set_marks({0: YES_NEW, 1: YES_NEW})
    back = env.confirm()
    assert [p["what"] for p in back["people"]] == ["kept", "kept"] and back["withdrawn"] == []
    final = {s["id"]: s for s in env.registry()["strangers"]}
    assert set(final) == set(first[k]["id"] for k in first) and all(s["status"] == "active" for s in final.values())


def test_a_confirm_that_changes_something_leaves_the_registry_it_replaced_in_the_prev_file(env):
    env.build([(basis(0), 6, 0), (basis(1), 6, 0)], {0: YES_NEW, 1: YES_NEW})
    env.confirm()
    first = env.path.read_bytes()
    assert not (env.dir / "strangers.json.prev").exists()  # nothing to copy before the first write
    env.set_marks({0: YES_NEW})
    env.confirm()
    assert env.path.read_bytes() != first and (env.dir / "strangers.json.prev").read_bytes() == first
    assert not list(env.dir.glob("*.tmp"))


def test_a_person_of_a_new_build_that_looks_like_a_confirmed_one_keeps_its_id_and_adds_a_source(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    env.confirm()
    (old,) = env.registry()["strangers"]
    # the same person on another night: a look-alike of 0.71 against the old centroid, above the merge bar 0.6; the second
    # group is somebody else, 0.0 alike
    env.build([(unit(basis(0) + basis(1)), 6, 0), (basis(5), 6, 0)], {0: YES_NEW, 1: YES_NEW}, built=B2, day=DAY2)
    report = env.confirm()
    reg = env.registry()
    assert [p["what"] for p in report["people"]] == ["matched", "new"] and report["people"][0]["id_tail"] == old["id"][-4:]
    assert len(reg["strangers"]) == 2
    kept = next(s for s in reg["strangers"] if s["id"] == old["id"])
    assert [s["built_at"] for s in kept["sources"]] == [B1, B2] and kept["created_at"] == old["created_at"]
    assert kept["sources"][0] == old["sources"][0] and kept["sources"][1]["groups"] == [0]
    assert {x["day"] for x in kept["sources"][1]["seeds"]} == {DAY2}


def test_a_person_of_a_new_build_below_the_merge_bar_gets_a_new_id_and_the_old_one_is_untouched(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    env.confirm()
    (old,) = env.registry()["strangers"]
    env.build([(unit(basis(0) + basis(1)), 6, 0)], {0: YES_NEW}, built=B2, day=DAY2, merge=0.8)
    report = env.confirm()
    reg = env.registry()
    assert [p["what"] for p in report["people"]] == ["new"] and len(reg["strangers"]) == 2
    assert reg["strangers"][0] == old and reg["strangers"][1]["id"] != old["id"]


def test_a_match_to_a_retired_stranger_is_skipped_as_named_already_and_nothing_is_written(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    env.confirm()
    reg = env.registry()
    reg["strangers"][0].update(status="retired", retired_at=5, named_as="pListed")
    env.path.write_text(json.dumps(reg))
    before = env.path.read_bytes()
    env.build([(basis(0), 6, 0)], {0: YES_NEW}, built=B2, day=DAY2)
    report = env.confirm()
    assert report["people"] == [] and report["skipped"] == [{"groups": [1], "why": "named_already"}]
    assert report["written"] is False and env.path.read_bytes() == before


def test_no_merge_bar_and_a_stranger_of_another_build_raise_and_write_nothing(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    env.confirm()
    before = env.path.read_bytes()
    env.build([(basis(5), 6, 0)], {0: YES_NEW}, built=B2, day=DAY2, merge=None)
    with pytest.raises(ValueError, match="merge bar"):
        env.confirm()
    assert env.path.read_bytes() == before and not (env.dir / "strangers.json.prev").exists()


def test_no_merge_bar_is_no_problem_while_the_registry_holds_nobody_of_another_build(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW}, merge=None)
    assert [p["what"] for p in env.confirm()["people"]] == ["new"]
    assert [p["what"] for p in env.confirm()["people"]] == ["kept"]  # the same build again: still no other build


def test_a_person_with_fewer_usable_seeds_than_min_group_is_skipped_and_exactly_min_group_is_enough(env):
    env.build([(basis(0), 4, 0), (basis(1), 5, 0), (basis(2), 6, 0)],
              {0: YES_NEW, 1: YES_NEW, 2: {**YES_NEW, "wrong": [0, 1]}})  # 4 seeds; 5 seeds; 6 seeds of which 2 are wrong
    report = env.confirm()
    assert [p["groups"] for p in report["people"]] == [[2]] and report["people"][0]["seeds"] == 5
    assert report["skipped"] == [{"groups": [1], "why": "few_seeds"}, {"groups": [3], "why": "few_seeds"}]
    assert len(env.registry()["strangers"]) == 1
    assert [p["groups"] for p in env.confirm(params=Params(min_group=4))["people"]] == [[1], [2], [3]]


def test_with_nobody_confirmed_and_no_registry_nothing_is_written(env):
    env.build([(basis(0), 3, 0)], {0: YES_NEW})
    report = env.confirm()
    assert report["people"] == [] and report["written"] is False and not env.path.exists()


def test_seeds_of_a_night_whose_run_used_another_face_model_are_left_out_and_counted(env, monkeypatch):
    pv = env.build([(basis(0), 8, 0)], {0: YES_NEW})
    moved = [p["sighting_id"] for p in pv["groups"][0]["pictures"][5:]]
    edited = json.loads((env.dir / "preview.json").read_text())
    for p in edited["groups"][0]["pictures"][5:]:
        p["day"] = DAY2
    (env.dir / "preview.json").write_text(json.dumps(edited))
    real = strangers._night_inputs

    def other_model_on_day2(facility, d, **kw):
        if d == DAY2:  # a night whose record names another model, with usable vectors that must not be used
            return None, {"face_model_id": "z-other"}, [], {s: (env.vecs[DAY][s].astype(np.float64), 20.0) for s in moved}
        return real(facility, d, **kw)

    monkeypatch.setattr(strangers, "_night_inputs", other_model_on_day2)
    report = env.confirm()
    reg = env.registry()
    assert reg["face_model_id"] == FACE_ID  # a tie between two models goes to the lower name
    assert report["people"][0]["seeds"] == 5 and report["people"][0]["left_out"] == 3
    assert [x["sighting_id"] for x in reg["strangers"][0]["sources"][0]["seeds"]] == env.seeds(pv, 0)[:5]


def test_seeds_with_no_usable_vector_that_night_are_left_out_and_counted(env):
    pv = env.build([(basis(0), 7, 0)], {0: YES_NEW})
    edited = json.loads((env.dir / "preview.json").read_text())
    edited["groups"][0]["pictures"][0]["sighting_id"] = "sidWithoutFace"
    edited["groups"][0]["pictures"][1]["day"] = "../not-a-day"
    (env.dir / "preview.json").write_text(json.dumps(edited))
    report = env.confirm()
    assert report["people"][0]["seeds"] == 5 and report["people"][0]["left_out"] == 2
    assert [x["sighting_id"] for x in env.registry()["strangers"][0]["sources"][0]["seeds"]] == env.seeds(pv, 0)[2:]


def test_a_dry_run_computes_the_report_and_writes_nothing(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    report = env.confirm(dry_run=True)
    assert [p["what"] for p in report["people"]] == ["new"] and report["written"] is False
    assert not env.path.exists() and not (env.dir / "strangers.json.prev").exists()
    env.confirm()
    before = env.path.read_bytes()
    env.set_marks({0: {"one": "no"}})
    assert env.confirm(dry_run=True)["withdrawn"] and env.path.read_bytes() == before


def test_confirm_refuses_answers_of_another_build_a_preview_of_another_facility_or_missing_files(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    env.set_marks({0: YES_NEW}, built=B2)
    with pytest.raises(ValueError, match="another build"):
        env.confirm()
    env.set_marks({0: YES_NEW})
    edited = json.loads((env.dir / "preview.json").read_text())
    edited["facility_id"] = "9"
    (env.dir / "preview.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="facility"):
        env.confirm()
    (env.dir / "marks.json").unlink()
    with pytest.raises(ValueError, match="marks.json"):
        env.confirm()
    assert not env.path.exists()


def test_a_registry_of_another_facility_is_not_confirmed_into(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    _put(env.root, _registry([], facility="9"))
    before = env.path.read_bytes()
    with pytest.raises(ValueError, match="facility"):
        env.confirm()
    assert env.path.read_bytes() == before


@pytest.mark.parametrize("name", ["version_2", "vectors_with_nan", "id_repeats"])
def test_a_damaged_registry_is_never_written_over_by_confirm(env, name):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    _put(env.root, BAD[name](_registry([_st("a"), _st("b")])))
    before = env.path.read_bytes()
    with pytest.raises(ValueError, match="strangers.json"):
        env.confirm()
    with pytest.raises(ValueError, match="strangers.json"):
        env.confirm(dry_run=True)
    assert env.path.read_bytes() == before and not (env.dir / "strangers.json.prev").exists()


def test_confirm_reads_and_writes_the_registry_inside_one_lock_and_a_dry_run_takes_none(env, monkeypatch):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    state = {"inside": False, "loads": [], "saves": []}
    real_locked, real_load, real_save = strangers._locked, strangers.load, strangers._save

    @contextmanager
    def locked(folder):
        with real_locked(folder):
            state["inside"] = True
            try:
                yield
            finally:
                state["inside"] = False

    monkeypatch.setattr(strangers, "_locked", locked)
    monkeypatch.setattr(strangers, "load", lambda r: state["loads"].append(state["inside"]) or real_load(r))
    monkeypatch.setattr(strangers, "_save", lambda f, reg: state["saves"].append(state["inside"]) or real_save(f, reg))
    env.confirm()
    assert state["loads"] == [True] and state["saves"] == [True]
    state["loads"].clear()
    env.confirm(dry_run=True)
    assert state["loads"] == [False]


def test_confirm_waits_for_the_lock_another_process_holds_before_it_reads_the_registry(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    held = open(env.dir / "strangers.lock", "a")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX)
    done = {}
    thread = threading.Thread(target=lambda: done.update(report=env.confirm()))
    thread.start()
    try:
        time.sleep(0.3)
        assert thread.is_alive() and not env.path.exists()  # blocked on the lock: nothing read or written yet
    finally:
        fcntl.flock(held.fileno(), fcntl.LOCK_UN)
        held.close()
    thread.join(10)
    assert not thread.is_alive() and done["report"]["written"] is True and env.path.exists()


def test_confirm_logs_counts_only(env):
    env.build([(basis(0), 6, 0)], {0: YES_NEW})
    lines: list[str] = []
    env.confirm(log=lines.append)
    text = "\n".join(lines)
    assert lines and "1 person(s)" in text and "b1000" not in text and not re.search(r"m_[0-9a-f]{12}", text)


# ------------------------------------------------------------------------------------------------ night --
def _meta(**kw):
    return {"board_state": "uncertain", "provisional": None, "did": "45", "labelled": False, "human": False, "day": DAY,
            **kw}


def _face(sid, *, day=DAY, human=False, human_person=None):
    return Face(sid, day, [1.0, 0.0], 1.0, human=human, human_person=human_person)


def _stub(monkeypatch, *, faces=(), joins=None, looks=None, clashes=None, join_bar=0.6, info=None, days_of=None,
          models=None):
    """The window loader and ``assign`` answer what the test says; -> what they were called with."""
    calls = {"window": [], "assign": []}
    win = {"days": [DAY], "faces": list(faces), "failed": {}, "urls": {},
           "days_of": {f.sid: f.day for f in faces} if days_of is None else days_of,
           "info": {f.sid: _meta() for f in faces} if info is None else info,
           "models": {DAY: FACE_ID} if models is None else models}

    def window(client, facility, day, **kw):
        calls["window"].append((facility, day, kw))
        return win

    def assigner(faces_, people, params=Params()):
        calls["assign"].append(list(people))
        return Assigned(dict(joins or {}), dict(looks or {}), dict(clashes or {}),
                        (NightBars(DAY, "used", 10, 3, 2, 1, 0.5, 0.4, 0.6),), join_bar)

    monkeypatch.setattr(strangers, "window_faces", window)
    monkeypatch.setattr(strangers, "assign", assigner)
    return calls


def _night(tmp_path, root, **kw):
    kw.setdefault("log", lambda line: None)
    client = kw.pop("client", None) or FakeClient()
    return strangers.night(client, FAC, DAY, verify_root=root, runs_dir=tmp_path / "runs", emb_root=tmp_path / "emb", **kw)


def _nobody_world(tmp_path, *, days=(DAY,)):
    """Real run, label and face files of facility 3: on each of ``days`` two listed people (six pictures each, named by
    face, exact vectors with a shared part so the night's gate is 0.36) and two far pictures nobody knows."""
    w = World(tmp_path)
    e = np.eye(32)
    vecs, rows = {}, {}
    for day in days:
        labels = []
        for who, axis in (("pA", 0), ("pB", 1)):
            for i in range(6):
                sid = f"{day}-{who}{i}"
                vecs[sid] = 0.8 * e[axis] + 0.6 * e[2]
                labels.append([sid, "known", who, "face"])
        for i in range(2):
            vecs[f"{day}-far{i}"] = e[5 + i]
        w.run(day, labels)
        w.faces(day, {sid: v for sid, v in vecs.items() if sid.startswith(day)})
        rows[day] = [_pulled_row(sid) for sid in vecs if sid.startswith(day)]
    return w, rows


def test_with_no_registry_night_gives_the_probe_days_far_clear_faces_as_unknown_calls_and_no_rows(tmp_path, root):
    w, rows = _nobody_world(tmp_path, days=(DAY0, DAY))
    client = FakeClient(rows)
    got = strangers.night(client, FAC, DAY, verify_root=root, runs_dir=w.runs, emb_root=w.emb, log=lambda line: None)
    assert (got["status"], got["rows"]) == ("no_registry", [])
    assert [c["sighting_id"] for c in got["unknown"]] == [f"{DAY}-far0", f"{DAY}-far1"]  # none of the earlier night
    assert all(c["gate"] == 0.36 and c["best"] == 0.0 and c["board_state"] == "uncertain" for c in got["unknown"])
    assert got["summary"] == {"unknown": 2, "unknown_board_named": 0}
    assert not root.exists()  # not even a folder was made


def test_with_no_registry_the_window_read_is_the_probe_night_alone_whatever_nights_says(tmp_path, root):
    w, rows = _nobody_world(tmp_path, days=(DAY0, DAY))
    client = FakeClient(rows)
    strangers.night(client, FAC, DAY, verify_root=root, runs_dir=w.runs, emb_root=w.emb, nights=7, log=lambda line: None)
    assert client.pulled == [DAY] and client.since == [day_start_ms(DAY, "Asia/Shanghai")]


def test_with_an_active_stranger_the_window_read_is_all_the_nights_asked_for(tmp_path, root):
    w, rows = _nobody_world(tmp_path, days=(DAY0, DAY))
    _put(root, _registry([_st("a", sources=[_src(B1, np.eye(32)[[9, 10]])])], dim=32))
    client = FakeClient(rows)
    strangers.night(client, FAC, DAY, verify_root=root, runs_dir=w.runs, emb_root=w.emb, nights=2, log=lambda line: None)
    assert client.pulled == [DAY0, DAY]


def test_with_an_active_stranger_the_unknown_calls_come_from_the_probe_day_alone_not_the_earlier_nights(tmp_path, root):
    w, rows = _nobody_world(tmp_path, days=(DAY0, DAY))  # both nights have two far clear faces nobody knows
    _put(root, _registry([_st("a", sources=[_src(B1, np.eye(32)[[9, 10]])])], dim=32))  # far from all of them
    got = strangers.night(FakeClient(rows), FAC, DAY, verify_root=root, runs_dir=w.runs, emb_root=w.emb, nights=2,
                          log=lambda line: None)
    assert [c["sighting_id"] for c in got["unknown"]] == [f"{DAY}-far0", f"{DAY}-far1"]


def test_a_registry_of_another_facility_or_without_an_active_stranger_gives_its_status_and_reads_the_probe_night_only(
        tmp_path, root, monkeypatch):
    calls = _stub(monkeypatch)
    _put(root, _registry([_st("a")], facility="9"))
    assert _night(tmp_path, root) == {"status": "other_facility", "rows": [], "summary": {"unknown": 0,
                                      "unknown_board_named": 0}, "unknown": [], "urls": {}}
    _put(root, _registry([_st("a", status="withdrawn"), _st("b", status="retired")]))
    assert _night(tmp_path, root)["status"] == "no_active"
    _put(root, _registry([]))
    assert _night(tmp_path, root)["status"] == "no_active"
    assert [kw["nights"] for _, _, kw in calls["window"]] == [1, 1, 1] and calls["assign"] == []


def test_a_night_whose_run_used_another_face_model_or_none_gives_other_model_and_no_rows(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    calls = _stub(monkeypatch, faces=[_face("s1")], joins={"s1": (A_ID, 0.9)}, models={DAY: "another-model"})
    got = _night(tmp_path, root)
    assert (got["status"], got["rows"]) == ("other_model", []) and calls["assign"] == []
    calls = _stub(monkeypatch, faces=[_face("s1")], joins={"s1": (A_ID, 0.9)}, models={DAY0: FACE_ID})
    assert _night(tmp_path, root)["status"] == "other_model" and calls["assign"] == []


def test_night_gives_the_window_loader_what_it_was_given_and_assign_only_the_active_strangers_in_source_order(
        tmp_path, root, monkeypatch):
    late = _src(2000, [[2, 0, 0, 0], [0, 2, 0, 0]])
    early = _src(1000, [[1, 0, 0, 0]])
    _put(root, _registry([_st("b"), _st("a", sources=[late, early]), _st("c", status="withdrawn"),
                          _st("d", status="retired")]))
    calls = _stub(monkeypatch)
    pulled = {DAY: [], DAY0: None}
    params = Params(min_group=3)
    got = strangers.night(FakeClient(), 3, DAY, verify_root=root, runs_dir=tmp_path / "r", emb_root=tmp_path / "e",
                          nights=3, test_runs=True, pulled=pulled, params=params, log=lambda line: None)
    assert got["status"] == "ok"
    ((facility, day, kw),) = calls["window"]
    assert (facility, day) == (FAC, DAY)  # the facility as text
    assert (kw["nights"], kw["test_runs"], kw["pulled"]) == (3, True, pulled)
    assert kw["runs_dir"] == tmp_path / "r" and kw["emb_root"] == tmp_path / "e"
    people = calls["assign"][0]
    assert [p.key for p in people] == [A_ID, B_ID]  # key order, active only
    assert [[float(x) for x in v] for v in people[0].seeds] == [[1, 0, 0, 0], [2, 0, 0, 0], [0, 2, 0, 0]]
    assert [[float(x) for x in v] for v in people[1].seeds] == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_rows_go_only_to_the_probe_day_and_never_to_a_board_known_labelled_or_human_picture(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a"), _st("b")]))
    sids = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"]
    info = {"s1": _meta(), "s2": _meta(board_state="known"), "s3": _meta(labelled=True), "s4": _meta(human=True),
            "s5": _meta(), "s6": _meta(), "s7": _meta(board_state="stranger", provisional="pv"),
            "s8": _meta(board_state="known", labelled=True), "s9": _meta()}
    days_of = {s: DAY for s in sids}
    days_of["s5"] = DAY0  # an earlier night's picture: joins the stranger, gets no row tonight
    faces = [_face(s, day=days_of[s]) for s in sids]
    joins = {"s1": (A_ID, 0.81234567), "s2": (A_ID, 0.9), "s3": (A_ID, 0.9), "s4": (A_ID, 0.9), "s5": (A_ID, 0.9),
             "s6": (B_ID, 0.7), "s7": (A_ID, 0.6), "s8": (B_ID, 0.9)}  # s9 joins nobody
    _stub(monkeypatch, faces=faces, joins=joins, info=info, days_of=days_of, join_bar=0.601234)
    got = _night(tmp_path, root)
    assert got["status"] == "ok"
    assert [r["sighting_id"] for r in got["rows"]] == ["s1", "s6", "s7"]  # in sid order
    assert got["rows"][0] == {"sighting_id": "s1", "state": "stranger", "relation": "promote", "via": "face",
                              "confidence": 0.81235, "person_id": A_ID, "face_sim": 0.81235, "margin": None,
                              "body_sim": None, "evidence": {"rule": "newpeople", "join_bar": 0.60123}}
    assert [r["person_id"] for r in got["rows"]] == [A_ID, B_ID, A_ID]
    assert all(ID_PATTERN.match(r["person_id"]) and r["via"] == "face" and r["state"] == "stranger"
               for r in got["rows"])


def test_a_stranger_that_is_not_active_never_gets_a_row_even_if_assign_names_it(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a"), _st("c", status="withdrawn")]))
    _stub(monkeypatch, faces=[_face("s1"), _face("s2")], joins={"s1": (A_ID, 0.9), "s2": (C_ID, 0.9)})
    assert [r["sighting_id"] for r in _night(tmp_path, root)["rows"]] == ["s1"]


def _retirement(tmp_path, root, monkeypatch, humans, **kw):
    """Stranger a with look-alikes humans named as ``humans`` (None = a human overlay that names nobody), and one
    joined picture on tonight; b has one too. -> (what night returned, the registry file's bytes before)."""
    _put(root, _registry([_st("a"), _st("b")]))
    faces = [_face(f"l{i}", human=True, human_person=p) for i, p in enumerate(humans)] + [_face("s1"), _face("s2")]
    looks = {f"l{i}": (A_ID, 0.9) for i in range(len(humans))}
    _stub(monkeypatch, faces=faces, looks=looks, joins={"s1": (A_ID, 0.8), "s2": (B_ID, 0.8)})
    before = (root / "newpeople" / "strangers.json").read_bytes()
    return _night(tmp_path, root, now=lambda: 1234.9, **kw), before


@pytest.mark.parametrize("humans, named", [
    (["p1", "p1", "p1", "p2", None], "p1"),  # 3 of 5: the boundary, retired
    (["p1", "p1", "p1"], "p1"),  # 3 of 3
    (["p2", "p2", "p2", "p1", "p1", "p1", "p1"], "p1"),  # 4 of 7
    (["p1", "p1"], None),  # 2 of 2: too few
    (["p1", "p1", "p1", "p2", "p3", None], None),  # 3 of 6: not more than half
    ([None, None, None, None], None),  # humans looked, nobody named
    ([], None),
])
def test_a_stranger_is_retired_at_three_of_the_same_person_among_more_than_half_of_its_touched_look_alikes(
        tmp_path, root, monkeypatch, humans, named):
    got, before = _retirement(tmp_path, root, monkeypatch, humans)
    reg = strangers.load(root)
    a, b = reg["strangers"]
    assert b["status"] == "active"
    if named is None:
        assert (root / "newpeople" / "strangers.json").read_bytes() == before
        assert a["status"] == "active" and got["summary"]["retired"] == []
        assert [r["person_id"] for r in got["rows"]] == [A_ID, B_ID]
    else:
        assert (a["status"], a["named_as"], a["retired_at"]) == ("retired", named, 1234)
        assert got["summary"]["retired"] == ["aaaa"]
        assert [r["person_id"] for r in got["rows"]] == [B_ID]  # a retired stranger gives no rows the same night
        assert (root / "newpeople" / "strangers.json.prev").read_bytes() == before


def test_with_write_off_a_retirement_changes_nothing_on_disk_but_still_silences_the_stranger(tmp_path, root, monkeypatch):
    got, before = _retirement(tmp_path, root, monkeypatch, ["p1", "p1", "p1", "p2", None], write=False)
    assert (root / "newpeople" / "strangers.json").read_bytes() == before
    assert not (root / "newpeople" / "strangers.json.prev").exists() and not (root / "newpeople" / "strangers.lock").exists()
    assert got["summary"]["retired"] == ["aaaa"] and [r["person_id"] for r in got["rows"]] == [B_ID]


def test_the_retirement_is_applied_to_the_registry_as_it_is_inside_the_lock_not_to_the_copy_night_read(
        tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    faces = [_face(f"l{i}", human=True, human_person="p1") for i in range(3)]
    _stub(monkeypatch, faces=faces, looks={f"l{i}": (A_ID, 0.9) for i in range(3)})
    window = strangers.window_faces

    def meanwhile_a_confirm_added_somebody(*a, **k):
        _put(root, _registry([_st("a"), _st("c", created=200)]))
        return window(*a, **k)

    monkeypatch.setattr(strangers, "window_faces", meanwhile_a_confirm_added_somebody)
    _night(tmp_path, root)
    ids_and_status = [(s["id"], s["status"]) for s in strangers.load(root)["strangers"]]
    assert ids_and_status == [(A_ID, "retired"), (C_ID, "active")]


def test_a_registry_damaged_after_night_read_it_is_not_written_over_by_the_retirement(tmp_path, root, monkeypatch):
    path = _put(root, _registry([_st("a")]))
    faces = [_face(f"l{i}", human=True, human_person="p1") for i in range(3)]
    _stub(monkeypatch, faces=faces, looks={f"l{i}": (A_ID, 0.9) for i in range(3)})
    window = strangers.window_faces

    def damage(*a, **k):
        path.write_text("oops")
        return window(*a, **k)

    monkeypatch.setattr(strangers, "window_faces", damage)
    with pytest.raises(ValueError, match="strangers.json"):
        _night(tmp_path, root)
    assert path.read_text() == "oops" and not (root / "newpeople" / "strangers.json.prev").exists()


def test_a_retirement_that_is_already_done_by_another_process_is_not_written_again(tmp_path, root, monkeypatch):
    path = _put(root, _registry([_st("a")]))
    faces = [_face(f"l{i}", human=True, human_person="p1") for i in range(3)]
    _stub(monkeypatch, faces=faces, looks={f"l{i}": (A_ID, 0.9) for i in range(3)})
    window = strangers.window_faces
    done = _registry([_st("a", status="retired")])
    done["strangers"][0].update(retired_at=7, named_as="pEarlier")

    def meanwhile(*a, **k):
        _put(root, done)
        return window(*a, **k)

    monkeypatch.setattr(strangers, "window_faces", meanwhile)
    _night(tmp_path, root)
    assert json.loads(path.read_text()) == done  # kept as the other process left it


def test_night_takes_the_lock_to_re_read_the_registry_only_when_it_retires_somebody(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    state = {"inside": False, "loads": []}
    real_locked, real_load = strangers._locked, strangers.load

    @contextmanager
    def locked(folder):
        with real_locked(folder):
            state["inside"] = True
            try:
                yield
            finally:
                state["inside"] = False

    monkeypatch.setattr(strangers, "_locked", locked)
    monkeypatch.setattr(strangers, "load", lambda r: state["loads"].append(state["inside"]) or real_load(r))
    faces = [_face(f"l{i}", human=True, human_person="p1") for i in range(3)]
    _stub(monkeypatch, faces=faces, looks={})
    _night(tmp_path, root)
    assert state["loads"] == [False]  # nothing to retire: a read outside any lock, no lock taken
    state["loads"].clear()
    _stub(monkeypatch, faces=faces, looks={f"l{i}": (A_ID, 0.9) for i in range(3)})
    _night(tmp_path, root)
    assert state["loads"] == [False, True]


def test_the_summary_counts_rows_window_joins_clashes_nights_and_the_join_bar_and_holds_no_id(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a"), _st("b")]))
    faces = [_face("sidZ91"), _face("sidZ92", day=DAY0), _face("sidZ93")]
    joins = {"sidZ91": (A_ID, 0.9), "sidZ92": (A_ID, 0.9), "sidZ93": (A_ID, 0.9)}
    info = {"sidZ91": _meta(), "sidZ92": _meta(), "sidZ93": _meta(human=True)}
    _stub(monkeypatch, faces=faces, joins=joins, clashes={A_ID: 2}, info=info, join_bar=0.601234)
    lines: list[str] = []
    got = _night(tmp_path, root, log=lines.append)
    assert got["summary"]["join_bar"] == 0.60123
    assert got["summary"]["nights"] == [{"day": DAY, "status": "used"}]
    assert got["summary"]["strangers"] == [{"id_tail": "aaaa", "rows": 1, "window": 3, "clashes": 2},
                                           {"id_tail": "bbbb", "rows": 0, "window": 0, "clashes": 0}]
    assert got["summary"]["retired"] == []
    text = json.dumps(got["summary"]) + "\n".join(lines)
    assert not re.search(r"m_[0-9a-f]{12}", text) and "sidZ9" not in text and lines


def test_the_card_counts_say_how_many_classes_loose_pictures_and_machine_cards_a_camera_has_before_and_after(
        tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a"), _st("b")]))
    meta = {
        "c1": _meta(board_state="stranger", provisional="pa"), "c2": _meta(board_state="stranger", provisional="pa"),
        "c3": _meta(board_state="stranger", provisional="pb"), "c4": _meta(board_state="stranger"),
        "c5": _meta(board_state="stranger"), "c6": _meta(), "c7": _meta(board_state="known"),
        "c8": _meta(board_state="stranger", provisional="pz", human=True),  # a human labelled it: not counted
        "d1": _meta(board_state="stranger", provisional="pc", did="46"),
    }
    joins = {"c1": (A_ID, 0.9), "c2": (A_ID, 0.9), "c4": (A_ID, 0.9), "c6": (B_ID, 0.9), "c8": (A_ID, 0.9)}
    _stub(monkeypatch, faces=[_face(s) for s in meta], joins=joins, info=meta)
    got = _night(tmp_path, root)
    assert sorted(r["sighting_id"] for r in got["rows"]) == ["c1", "c2", "c4", "c6"]
    assert got["summary"]["cards"] == {
        "45": {"classes_before": 2, "loose_before": 2, "classes_after": 1, "loose_after": 1, "machine_cards": 2,
               "from_uncertain": 1},
        "46": {"classes_before": 1, "loose_before": 0, "classes_after": 1, "loose_after": 0, "machine_cards": 0,
               "from_uncertain": 0}}


def test_a_night_whose_own_files_cannot_be_read_says_so_and_never_reaches_the_rule(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    win = {"days": [DAY0, DAY], "faces": [_face("old", day=DAY0)], "failed": {DAY: "no_run"}, "urls": {},
           "days_of": {"old": DAY0}, "info": {"old": _meta(day=DAY0)}, "models": {DAY0: FACE_ID}}
    monkeypatch.setattr(strangers, "window_faces", lambda *a, **k: win)
    monkeypatch.setattr(strangers, "assign", lambda *a, **k: pytest.fail("the rule ran on a night that was not read"))
    assert _night(tmp_path, root) == {"status": "night_unreadable", "rows": [], "summary": {"why": "no_run"},
                                      "unknown": [], "urls": {}}


def test_the_card_counts_include_the_days_pictures_that_have_no_usable_face_and_leave_out_other_days(
        tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    meta = {"f1": _meta(board_state="stranger", provisional="pa"),
            "n1": _meta(board_state="stranger", provisional="pq"),  # no usable face: the loader lists it in info only
            "n2": _meta(board_state="stranger"),
            "n3": _meta(board_state="stranger", provisional="pr", day=DAY0)}  # an earlier night's picture
    _stub(monkeypatch, faces=[_face("f1")], joins={"f1": (A_ID, 0.9)}, info=meta)
    got = _night(tmp_path, root)
    assert [r["sighting_id"] for r in got["rows"]] == ["f1"]
    assert got["summary"]["cards"] == {"45": {"classes_before": 2, "loose_before": 1, "classes_after": 1,
                                              "loose_after": 1, "machine_cards": 1, "from_uncertain": 0}}


def test_the_faces_of_a_night_whose_run_used_another_face_model_are_not_given_to_the_rule(tmp_path, root, monkeypatch):
    _put(root, _registry([_st("a")]))
    win = {"days": [DAY0, DAY], "faces": [_face("old", day=DAY0), _face("new")], "failed": {}, "urls": {},
           "days_of": {"old": DAY0, "new": DAY}, "info": {"old": _meta(day=DAY0), "new": _meta()},
           "models": {DAY0: "another-model", DAY: FACE_ID}}
    monkeypatch.setattr(strangers, "window_faces", lambda *a, **k: win)
    seen = []

    def assigner(faces_, people, params=Params()):
        seen.append(sorted(f.sid for f in faces_))
        return Assigned({}, {}, {}, (), 0.6)
    monkeypatch.setattr(strangers, "assign", assigner)
    assert _night(tmp_path, root)["status"] == "ok" and seen == [["new"]]


def _night_with_the_real_assign(tmp_path, root, monkeypatch, fx, strangers_vecs, *, meta=None, urls=None):
    """The window is ``fx``'s faces (fillers included) and the registry holds one stranger made of ``strangers_vecs``.
    ``meta``: per picture, what replaces its ``_meta()``; ``urls``: the window's links."""
    reg = _registry([_st("a", sources=[{"built_at": B1, "groups": [0], "vectors": strangers._encode(strangers_vecs),
                                        "seeds": [{"sighting_id": f"seed{i}", "day": DAY} for i in range(len(strangers_vecs))]}])],
                    dim=DIM)
    _put(root, reg)
    faces = fx.all()
    win = {"days": [DAY], "faces": faces, "failed": {}, "urls": dict(urls or {}), "days_of": {f.sid: f.day for f in faces},
           "info": {f.sid: _meta() for f in faces} | dict(meta or {}), "models": {DAY: FACE_ID}}
    monkeypatch.setattr(strangers, "window_faces", lambda *a, **k: win)
    return _night(tmp_path, root, now=lambda: 1234.9)


def test_with_the_real_assign_the_unnamed_pictures_of_a_confirmed_person_get_rows_and_listed_people_get_none(
        tmp_path, root, monkeypatch):
    fx = Faces()
    listed = add_listed(fx, DAY)
    unknown = fx.add(DAY, "u-", [fx.outside_vec(0) for _ in range(8)])
    seeds = np.stack([fx.outside_vec(0) for _ in range(6)])  # six pictures of that person from outside the window
    got = _night_with_the_real_assign(tmp_path, root, monkeypatch, fx, seeds)
    assert got["status"] == "ok"
    assert [r["sighting_id"] for r in got["rows"]] == sorted(unknown)
    assert {r["person_id"] for r in got["rows"]} == {A_ID} and not {r["sighting_id"] for r in got["rows"]} & {
        s for sids in listed.values() for s in sids}
    assert all(abs(r["confidence"] - 4.8 / 30 ** 0.5) < 1e-4 for r in got["rows"])  # 6 seeds, 0.8 alike each: 0.876
    assert got["summary"]["strangers"] == [{"id_tail": "aaaa", "rows": 8, "window": 8, "clashes": 0}]


def test_with_the_real_assign_a_stranger_whose_look_alikes_humans_named_as_one_person_is_retired_and_gives_no_rows(
        tmp_path, root, monkeypatch):
    fx = Faces()
    add_listed(fx, DAY)
    fx.add(DAY, "u-", [fx.outside_vec(0) for _ in range(8)])
    fx.add(DAY, "h-", [fx.outside_vec(0) for _ in range(3)], human=True, human_person="pListed")
    seeds = np.stack([fx.outside_vec(0) for _ in range(6)])
    got = _night_with_the_real_assign(tmp_path, root, monkeypatch, fx, seeds)
    assert got["rows"] == [] and got["summary"]["retired"] == ["aaaa"]
    (a,) = strangers.load(root)["strangers"]
    assert (a["status"], a["named_as"], a["retired_at"]) == ("retired", "pListed", 1234)


def _unknown_world(tmp_path, root, monkeypatch, *, meta=None, urls=None):
    """Listed people, eight pictures of a confirmed stranger (they join it) and four of somebody else (they do not).
    -> (what night returned, the sids that joined, the sids that did not)."""
    fx = Faces()
    add_listed(fx, DAY)
    joined = fx.add(DAY, "u0-", [fx.outside_vec(0) for _ in range(8)])
    free = fx.add(DAY, "u1-", [fx.outside_vec(1) for _ in range(4)])
    seeds = np.stack([fx.outside_vec(0) for _ in range(6)])
    return _night_with_the_real_assign(tmp_path, root, monkeypatch, fx, seeds, meta=meta, urls=urls), joined, free


def test_with_the_real_assign_a_picture_that_joined_a_stranger_is_not_an_unknown_call_and_one_that_did_not_is(
        tmp_path, root, monkeypatch):
    got, joined, free = _unknown_world(tmp_path, root, monkeypatch)
    assert [r["sighting_id"] for r in got["rows"]] == sorted(joined)
    assert [c["sighting_id"] for c in got["unknown"]] == sorted(free)
    assert got["summary"]["unknown"] == 4 and got["summary"]["unknown_board_named"] == 0


def test_a_picture_with_a_human_overlay_or_a_row_in_the_labels_file_is_not_an_unknown_call(tmp_path, root, monkeypatch):
    free = [f"{DAY}-u1-{i:03d}" for i in range(4)]
    got, _, built = _unknown_world(tmp_path, root, monkeypatch,
                                   meta={free[0]: _meta(human=True), free[1]: _meta(labelled=True)})
    assert built == free and [c["sighting_id"] for c in got["unknown"]] == free[2:]


def test_an_unknown_call_carries_the_boards_state_and_the_link_from_the_window_and_the_rows_stay_without_a_link(
        tmp_path, root, monkeypatch):
    sids = [f"{DAY}-u0-{i:03d}" for i in range(8)] + [f"{DAY}-u1-{i:03d}" for i in range(4)]
    urls = {sid: f"https://example.test/{sid}.jpg" for sid in sids}
    del urls[sids[-1]]  # one picture without a link
    got, joined, free = _unknown_world(tmp_path, root, monkeypatch, urls=urls, meta={
        free_sid: _meta(board_state=state) for free_sid, state in
        zip(sids[8:], ("known", "stranger", "uncertain", "known"))})
    calls = {c["sighting_id"]: c for c in got["unknown"]}
    assert (calls[free[0]]["board_state"], calls[free[1]]["board_state"]) == ("known", "stranger")
    assert calls[free[0]]["url"] == urls[free[0]] and calls[free[3]]["url"] is None
    assert all(set(c) == {"sighting_id", "board_state", "best", "gate", "url"} for c in calls.values())
    assert all(c["best"] == 0.0 and 0 < c["gate"] < 1 and c["gate"] == round(c["gate"], 5) for c in calls.values())
    assert got["summary"]["unknown_board_named"] == 2
    assert all("url" not in r for r in got["rows"])  # what the backend takes is unchanged
    assert got["urls"] == {sid: urls[sid] for sid in joined + free[:3]}  # the pictures of rows and calls with a link


def test_with_the_real_assign_the_pictures_of_a_retired_stranger_are_not_unknown_calls(tmp_path, root, monkeypatch):
    fx = Faces()
    add_listed(fx, DAY)
    fx.add(DAY, "u-", [fx.outside_vec(0) for _ in range(8)])
    fx.add(DAY, "h-", [fx.outside_vec(0) for _ in range(3)], human=True, human_person="pListed")
    seeds = np.stack([fx.outside_vec(0) for _ in range(6)])
    got = _night_with_the_real_assign(tmp_path, root, monkeypatch, fx, seeds)
    assert got["rows"] == [] and got["summary"]["retired"] == ["aaaa"]
    assert got["unknown"] == []  # they joined the stranger that was retired tonight: known pictures all the same


def test_with_another_face_model_there_are_no_rows_but_the_unknown_calls_are_still_made(tmp_path, root, monkeypatch):
    fx = Faces()
    add_listed(fx, DAY)
    free = fx.add(DAY, "u1-", [fx.outside_vec(1) for _ in range(4)])
    faces = fx.all()
    win = {"days": [DAY], "faces": faces, "failed": {}, "urls": {}, "days_of": {f.sid: f.day for f in faces},
           "info": {f.sid: _meta() for f in faces}, "models": {DAY: "another-model"}}
    monkeypatch.setattr(strangers, "window_faces", lambda *a, **k: win)
    monkeypatch.setattr(strangers, "assign", lambda *a, **k: pytest.fail("the rule ran on another face model"))
    _put(root, _registry([_st("a")]))
    got = _night(tmp_path, root)
    assert (got["status"], got["rows"]) == ("other_model", [])
    assert [c["sighting_id"] for c in got["unknown"]] == sorted(free) and got["summary"]["unknown"] == 4


# ----------------------------------------------------------------------------------------------- report --
def _record(runs, day, *, run="abcd1234", facility=FAC, status="ok", rows=(), cards=None, mtime=None, unknown=None):
    path = runs / f"newpeople_{facility}_{day}_{run}.json"
    body = {"run_id": run + "-full", "day": day, "status": status,
            "rows": [{"sighting_id": f"sidZ{i}", "person_id": pid, "score": 0.8} for i, pid in enumerate(rows)],
            "summary": {"join_bar": 0.6, "nights": [], "strangers": [], "retired": [],
                        "cards": cards or {}}}  # night()'s summary, as run.py writes it
    if unknown is not None:
        body["unknown"] = unknown
    path.write_text(json.dumps(body))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


CARDS = {"45": {"classes_before": 2, "loose_before": 2, "classes_after": 1, "loose_after": 1, "machine_cards": 2,
                "from_uncertain": 1}}


def test_the_report_gives_per_day_the_status_rows_per_stranger_tail_and_per_camera_the_card_counts(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _record(runs, DAY, rows=[A_ID, A_ID, B_ID], cards=CARDS)
    lines = strangers.report(runs, FAC, [DAY, DAY0])
    assert lines == [f"{DAY}: ok, 3 row(s)", "  stranger ..aaaa: 2 row(s)", "  stranger ..bbbb: 1 row(s)",
                     "  camera 45: classes 2 -> 1, loose 2 -> 1, 2 machine card(s), 1 from uncertain",
                     f"{DAY0}: no stranger record"]
    text = "\n".join(lines)
    assert not re.search(r"m_[0-9a-f]{12}", text) and "sidZ" not in text


def test_the_report_adds_one_line_with_the_unknown_calls_and_those_on_board_named_pictures_when_the_file_has_them(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    calls = [{"sighting_id": f"sidZ{i}", "board_state": state, "best": 0.1, "gate": 0.4, "url": None}
             for i, state in enumerate(("known", "stranger", "known", "uncertain", "known"))]
    _record(runs, DAY, rows=[A_ID], unknown=calls)
    _record(runs, DAY0, rows=[A_ID])
    with_calls, without = strangers.report(runs, FAC, [DAY]), strangers.report(runs, FAC, [DAY0])
    assert with_calls == [f"{DAY}: ok, 1 row(s)", "  stranger ..aaaa: 1 row(s)",
                          "  nobody we know: 5 (on board-named pictures: 3)"]
    assert without == [f"{DAY0}: ok, 1 row(s)", "  stranger ..aaaa: 1 row(s)"]
    assert "sidZ" not in "\n".join(with_calls)
    _record(runs, DAY, unknown=[])
    assert strangers.report(runs, FAC, [DAY])[-1] == "  nobody we know: 0 (on board-named pictures: 0)"


def test_the_newest_record_of_a_day_wins_a_record_of_another_facility_is_ignored_and_a_damaged_one_is_skipped(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _record(runs, DAY, run="aaaa0001", status="old", mtime=1_000_000)
    _record(runs, DAY, run="bbbb0002", status="new", mtime=2_000_000)
    _record(runs, DAY, run="cccc0003", facility="9", status="other", mtime=3_000_000)
    assert strangers.report(runs, FAC, [DAY]) == [f"{DAY}: new, 0 row(s)"]
    (runs / f"newpeople_{FAC}_{DAY}_dddd0004.json").write_text("{broken")
    os.utime(runs / f"newpeople_{FAC}_{DAY}_dddd0004.json", (4_000_000, 4_000_000))
    assert strangers.report(runs, FAC, [DAY]) == [f"{DAY}: new, 0 row(s)"]


def test_a_report_over_a_folder_that_does_not_exist_says_there_is_no_record_for_each_day(tmp_path):
    assert strangers.report(tmp_path / "nowhere", FAC, [DAY, DAY0]) == [f"{DAY}: no stranger record",
                                                                        f"{DAY0}: no stranger record"]


def test_a_report_of_a_record_whose_parts_are_missing_or_of_the_wrong_type_still_prints_its_status(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / f"newpeople_{FAC}_{DAY}_abcd1234.json").write_text(json.dumps(
        {"status": "no_active", "rows": "x", "summary": {"strangers": "y", "cards": {"45": 3}}}))
    assert strangers.report(runs, FAC, [DAY]) == [
        f"{DAY}: no_active, 0 row(s)",
        "  camera 45: classes 0 -> 0, loose 0 -> 0, 0 machine card(s), 0 from uncertain"]
