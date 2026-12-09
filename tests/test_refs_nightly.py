"""Reference pictures rebuilt every night (owner 2026-12-09, plan decision 40): the clearest face of each day, the days
with the clearest faces first; a rebuild that would leave far fewer people with pictures keeps the old file; the file
is replaced whole or not at all; and the nightly script runs the rebuild where it is asked for, before the draw."""

from __future__ import annotations

import json
import os
import subprocess

import pytest
from test_run_regroup import NEEDS_BOX, SCRIPT
from test_v020 import ROSTER, FakeBackend, _probe, _ref, ms
from test_verify_refs_board import people, run_cli, world, write_cache
from vbb_reid_server.verify import IMAGE_PREFIX

DAYS = ["2026-10-10", "2026-10-11", "2026-10-12"]


def clear_world(tmp_path):
    """pA's confirmed pictures, by day, with their face norms: 10-10: r0 5, r1 40; 10-11: r2 10; 10-12: r3 30, r4 12."""
    pics = [("r0", DAYS[0], 5.0), ("r1", DAYS[0], 40.0), ("r2", DAYS[1], 10.0), ("r3", DAYS[2], 30.0), ("r4", DAYS[2], 12.0)]
    refs = [_ref(sid, "pA", ms(2026, 10, int(day[-2:]), 9) + i, day=day, reviewed=True) for i, (sid, day, _) in enumerate(pics)]
    for r in refs:
        r["image_url"] = IMAGE_PREFIX + f"x/{r['sighting_id']}.jpg"
    for d in DAYS:
        write_cache(tmp_path / "emb", d, [(sid, norm, 1) for sid, day, norm in pics if day == d])
    return FakeBackend([_probe("q1", ms(2026, 10, 20, 9))], refs, ROSTER)


def test_confirmed_references_are_the_clearest_face_of_each_day_the_clearest_days_first(tmp_path, monkeypatch):
    fake = clear_world(tmp_path)
    two = [p["sighting_id"] for p in people(run_cli(tmp_path, monkeypatch, fake, "--per-person", "2"))["pA"]]
    assert two == ["r1", "r3"]  # 10-10's 40 and 10-12's 30; never 10-11's 10, never the blurrier one of a day
    three = [p["sighting_id"] for p in people(run_cli(tmp_path, monkeypatch, fake, "--per-person", "3"))["pA"]]
    assert three == ["r1", "r3", "r2"]  # one per day before a day's second picture


def _photos_of(path):
    return {p["person_id"]: len(p["photos"]) for p in json.loads(path.read_text())["people"]}


def test_a_rebuild_that_leaves_far_fewer_people_with_pictures_keeps_the_old_file(tmp_path, monkeypatch, capsys):
    run_cli(tmp_path, monkeypatch, world(tmp_path), "--per-person", "4")  # pA confirmed, pB the board's: 2 people
    out = tmp_path / "refs.json"
    before = out.read_bytes()
    assert sum(1 for n in _photos_of(out).values() if n) == 2
    empty = FakeBackend([_probe("q1", ms(2026, 10, 20, 9))], [], ROSTER)  # the backend answers with nobody's pictures
    with pytest.raises(SystemExit, match="kept"):
        run_cli(tmp_path, monkeypatch, empty, "--per-person", "4")
    assert out.read_bytes() == before
    fewer = world(tmp_path)
    fewer.references = []  # pA loses every confirmed picture (and the board's one of pA goes too); pB keeps the
    fewer.sightings = [s for s in fewer.sightings if s["sighting_id"] != "a15"]  # board's: 1 of 2 is half, allowed
    refs = run_cli(tmp_path, monkeypatch, fewer, "--per-person", "4")
    assert [p["person_id"] for p in refs["people"] if p["photos"]] == ["pB"]


def test_the_file_is_replaced_whole_or_not_at_all(tmp_path, monkeypatch):
    run_cli(tmp_path, monkeypatch, world(tmp_path), "--per-person", "4")
    out = tmp_path / "refs.json"
    before = out.read_bytes()

    def no_swap(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", no_swap)
    with pytest.raises(OSError, match="disk full"):
        run_cli(tmp_path, monkeypatch, world(tmp_path), "--per-person", "2")
    assert out.read_bytes() == before  # never half a file: the page and the nightly job read it


# the nightly script ------------------------------------------------------------------------------------------------


def _run_script(tmp_path, *args, rebuild=True, face_model="facemodel", fail=None, test_line=True):
    """The real script against a stub `vbb-reid-server` that records each call; ``fail``: the command that exits 1."""
    venv, root = tmp_path / "venv", tmp_path / "root"
    (venv / "bin").mkdir(parents=True)
    stub = venv / "bin" / "vbb-reid-server"
    stub.write_text('#!/bin/bash\necho "$@" >> "$STUB_LOG"\n[ "$1" = "$STUB_FAIL" ] && exit 1\nexit 0\n')
    stub.chmod(0o755)
    (root / "verify").mkdir(parents=True)
    (root / "verify" / "refs.json").write_text("{}")
    env = {**os.environ, "VBB_RUN_VENV": str(venv), "VBB_RUN_ROOT": str(root), "STUB_LOG": str(tmp_path / "calls.txt"),
           "HOME": str(tmp_path), "STUB_FAIL": fail or "", "VBB_RUN_FACILITY": "5"}
    for k in ("VBB_RUN_TEST", "VBB_RUN_REFS_REBUILD", "VBB_REFS_FACE_MODEL"):
        env.pop(k, None)
    if test_line:
        env["VBB_RUN_TEST"] = "1"
    if rebuild:
        env["VBB_RUN_REFS_REBUILD"] = "1"
    if face_model is not None:
        env["VBB_REFS_FACE_MODEL"] = face_model
    done = subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.txt").read_text().splitlines() if (tmp_path / "calls.txt").exists() else []
    failed = (root / "FAILED").read_text() if (root / "FAILED").exists() else ""
    return done, [c.split() for c in calls], failed, root


def _arg(call, name):
    return call[call.index(name) + 1]


@NEEDS_BOX
def test_the_script_rebuilds_the_references_before_the_draw_when_asked(tmp_path):
    done, calls, failed, root = _run_script(tmp_path)
    assert done.returncode == 0, done.stderr
    assert [c[0] for c in calls] == ["run", "verify-refs", "verify-build"]
    refs = calls[1]
    assert "--from-backend" in refs and _arg(refs, "--out") == str(root / "verify" / "refs.json")
    assert (_arg(refs, "--facility"), _arg(refs, "--face-model"), _arg(refs, "--emb")) == ("5", "facemodel", str(root / "emb"))
    assert _arg(refs, "--day") == "auto" and failed == ""
    assert _arg(calls[2], "--refs") == str(root / "verify" / "refs.json")  # tonight's draw uses the new file


@NEEDS_BOX
def test_without_the_switch_the_references_are_left_alone(tmp_path):
    done, calls, failed, _ = _run_script(tmp_path, rebuild=False, test_line=False)
    assert [c[0] for c in calls] == ["run", "verify-build", "corrections"] and failed == ""


@NEEDS_BOX
def test_a_failed_rebuild_is_recorded_and_the_draw_still_happens(tmp_path):
    done, calls, failed, _ = _run_script(tmp_path, fail="verify-refs")
    assert done.returncode == 0  # the run itself succeeded
    assert [c[0] for c in calls] == ["run", "verify-refs", "verify-build"] and "verify-refs failed" in failed
    done, calls, failed, _ = _run_script(tmp_path / "b", face_model=None)  # switched on without the face model
    assert [c[0] for c in calls] == ["run", "verify-build"] and "VBB_REFS_FACE_MODEL" in failed
    done, calls, failed, _ = _run_script(tmp_path / "c", fail="run")  # a failed run: no rebuild, no draw
    assert [c[0] for c in calls] == ["run"]
    done, calls, failed, _ = _run_script(tmp_path / "d", "--day", "2026-11-02")  # a by-hand run: no rebuild
    assert [c[0] for c in calls] == ["run"]
