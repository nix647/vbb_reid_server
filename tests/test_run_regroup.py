"""The nightly run with the sorter as its namer (docs/DESIGN_nightly_regroup.md, "Wiring", W3, W4, W5, W6): the
production run against the in-memory backend of test_v020, the check page's pool, and the option plumbing."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import FACE_ID, basis, near, write_face_cache
from test_v020 import DAY, NOW, ROSTER, TOKEN, FakeBackend, _night, _probe, _ref, _run, client_for, ms
from vbb_reid_server import kept_answers
from vbb_reid_server.cli import build_parser, cmd_run
from vbb_reid_server.decide import Thresholds
from vbb_reid_server.pipeline import RefPolicy
from vbb_reid_server.quality import QualityPolicy
from vbb_reid_server.regroup import Params
from vbb_reid_server.regroup_inputs import EarlierPolicy
from vbb_reid_server.run import Guards, guard_failures, run_night
from vbb_reid_server.shadow import LABEL_FIELDS
from vbb_reid_server.verify import IMAGE_PREFIX, build_night

PRIOR = "2026-10-19"


def pulled_days(fake):
    """The days the run asked sightings for (a day of several pages counts once)."""
    return sorted({c[1]["day"] for c in fake.calls if c[0] == "worker/sightings/pull"})


# W3: run_night ----------------------------------------------------------------------------------------------------


def test_a_machine_name_that_differs_from_the_boards_is_pushed_as_a_name(tmp_path):
    fake = _night(tmp_path)
    fake.sightings[0].update(board_state="known", board_person_id="pB")  # the board says pB, the face is pA's
    out = _run(tmp_path, fake)
    row = next(r for (sid, _), r in fake.labels.items() if sid == "q1")
    assert (row["state"], row["relation"], row["person_id"]) == ("known", "relabel", "pA")
    counts = fake.runs[out["run_id"]]["counts"]
    assert counts["pushed_relabel"] == 1 and counts["accepted"] == 1


def test_the_run_record_names_the_sorter_and_summarises_its_work(tmp_path):
    fake = _night(tmp_path)
    out = _run(tmp_path, fake)
    record = json.loads(next((tmp_path / "out").glob("run_*.json")).read_text())
    assert record["namer"] == "regroup" and record["dry_run"] is False and record["run_id"] == out["run_id"]
    summary = record["regroup"]
    assert summary["rows"] == 2 and summary["reasons"]["named"] >= 1  # q1 and q2: the file keeps the overlay's row
    assert summary["via"]["face"] >= 1
    assert {"face_groups", "disputes", "dissolved", "displaced", "refuted", "earlier", "rounds"} <= set(summary)
    assert out["regroup"] == summary and set(summary["face_groups"]) == {"pA", "pB"}
    assert all(g["active"] for g in summary["face_groups"].values())
    reg = fake.calls[fake.paths().index("worker/runs/register")][1]
    assert reg["thresholds"]["namer"] == "regroup"


def test_the_local_files_keep_their_columns_and_the_overlay_decision(tmp_path):
    fake = _night(tmp_path)
    out = _run(tmp_path, fake)
    path = next((tmp_path / "out").glob(f"labels_3_{DAY}_{out['run_id'][:8]}.csv"))
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = {r["sighting_id"]: r for r in reader}
    assert reader.fieldnames == LABEL_FIELDS
    assert rows["q2"]["human_labeled"] == "1" and rows["q1"]["human_labeled"] == "0" and rows["q1"]["label_check"] == ""
    assert "q3" not in rows  # an unnamed probe has no row
    assert list((tmp_path / "out").glob("staff_*.csv"))


def test_the_earlier_nights_are_pulled_for_their_overlays(tmp_path):
    fake = _night(tmp_path)
    _run(tmp_path, fake)
    assert pulled_days(fake) == [DAY]  # by default no earlier night is read: only human-checked pictures are examples
    fake = _night(tmp_path)
    _run(tmp_path, fake, earlier=EarlierPolicy(nights=7))
    assert pulled_days(fake) == [f"2026-10-{d}" for d in range(13, 21)]  # the probe night and the 7 nights before


def test_only_checked_pictures_are_examples_by_default_and_the_bar_goes_with_that():
    assert EarlierPolicy().nights == 0
    assert Params().fmr == 0.02


def test_a_night_whose_pull_failed_is_left_out_of_the_look_back(tmp_path):
    from test_v020 import Refused
    fake = _night(tmp_path)
    real = fake._worker_sightings_pull

    def pull(p):
        if p["day"] == PRIOR:
            raise Refused("backend busy")
        return real(p)
    fake._worker_sightings_pull = pull
    out = _run(tmp_path, fake, earlier=EarlierPolicy(nights=7))
    nights = {n["day"]: n["status"] for n in out["regroup"]["earlier"]["nights"]}
    assert nights[PRIOR] == "no_overlays" and nights["2026-10-18"] == "no_run"
    assert fake.runs[out["run_id"]]["status"] == "done"  # one failed pull does not fail the run


def test_the_earlier_nights_names_top_up_a_thin_person_in_the_run(tmp_path):
    fake = _night(tmp_path)
    rng = np.random.default_rng(9)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / f"run_3_{PRIOR}_aaaa1111.json").write_text(json.dumps(
        {"run_id": "aaaa1111", "dry_run": False, "started_at": 1, "namer": "regroup"}))
    with (out_dir / f"labels_3_{PRIOR}_aaaa1111.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sighting_id", "state", "via", "person_id"])
        w.writerows([[f"e{i}", "known", "face", "pA"] for i in range(5)])
    write_face_cache(tmp_path / "emb", "3", PRIOR,
                     [(f"e{i}", 0, near(basis(0), 0.05, rng), 0.9, 80.0) for i in range(5)])
    out = _run(tmp_path, fake, earlier=EarlierPolicy(nights=7, top_up=40))  # pA has 35 confirmed pictures: thin at 40
    rep = out["regroup"]["earlier"]
    assert rep["added"] == {"pA": 5} and rep["nights"][0]["status"] == "used"
    assert fake.runs[out["run_id"]]["counts"]["earlier_added"] == 5


def test_a_dry_run_writes_the_sorters_files_and_pushes_nothing(tmp_path):
    fake = _night(tmp_path)
    out = _run(tmp_path, fake, dry_run=True)
    assert not fake.runs and out["counts"]["pushed_promote"] == 1
    record = json.loads(next((tmp_path / "out").glob("run_*.json")).read_text())
    assert record["namer"] == "regroup" and record["dry_run"] is True


def test_the_guards_still_fire_and_the_thin_references_guard_is_gone(tmp_path):
    fake = _night(tmp_path, reject={"q1": "not_in_roster"})
    out = _run(tmp_path, fake)
    assert out["guard_failures"] == ["1 row(s) rejected as not_in_roster"]
    fake = _night(tmp_path)
    out = _run(tmp_path, fake)
    assert out["guard_failures"] == [], "no 'named person below N references' any more: the sorter has no references"


def test_a_run_on_a_site_where_nobody_checked_anything_finishes_and_pushes_no_names(tmp_path):
    rng = np.random.default_rng(2)
    sids = [f"q{i}" for i in range(30)]  # the board named every picture, and no human has looked at any
    fake = FakeBackend([_probe(s, ms(2026, 10, 20, 9) + i * 1000, board_state="known", board_person_id="pA")
                        for i, s in enumerate(sids)], [], ROSTER)
    write_face_cache(tmp_path / "emb", "3", DAY, [(s, 0, near(basis(0), 0.05, rng), 0.9, 80.0) for s in sids])
    out = _run(tmp_path, fake)
    run = fake.runs[out["run_id"]]
    assert run["status"] == "done" and run["counts"]["labels"] == 0 and not fake.labels
    assert "worker/labels/push" not in fake.paths()
    assert out["guard_failures"] == ["no labels from 30 sightings"]  # the guard as it is: the night is reported
    assert out["regroup"]["reasons"] == {"no_groups": 30}


# W4: the check page -----------------------------------------------------------------------------------------------


def _files(runs: Path, run_id: str, dry: bool, rows, finished=1.0):
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"run_3_2026-11-06_{run_id[:8]}.json").write_text(json.dumps(
        {"run_id": run_id, "finished_at": finished, "dry_run": dry, "model": "m"}))
    with (runs / f"labels_3_2026-11-06_{run_id[:8]}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for sid, relation in rows:
            row = {"sighting_id": sid, "state": "known", "relation": relation, "via": "face", "person_id": "pA3",
                   "human_labeled": 0, "image_url": IMAGE_PREFIX + f"x/{sid}.jpg"}
            w.writerow({k: row.get(k, "") for k in LABEL_FIELDS})


def _refs(tmp_path):
    p = tmp_path / "refs.json"
    p.write_text(json.dumps({"built_at": 1, "people": [{"person_id": "pA3", "key": "H1", "name": "", "photos": []}]}))
    return p


def test_the_check_page_draws_every_new_name_three_corrections_and_the_agreed_name(tmp_path):
    runs = tmp_path / "runs"
    _files(runs, "a" * 32, False,
           [(f"p{i}", "promote") for i in range(10)] + [(f"r{i}", "relabel") for i in range(10)] + [("same", "agree")])
    f = build_night(runs, _refs(tmp_path), tmp_path / "v", "3", "2026-11-06", n=20, log=lambda *_: None)
    data = json.loads(f.read_text())
    by_kind = {}
    for it in data["items"]:
        by_kind.setdefault(it["kind"], set()).add(it["sighting_id"])
    assert data["pool"] == 21 and data["pool_by_kind"]["correction"] == 10
    assert by_kind["fill"] == {f"p{i}" for i in range(10)} and by_kind["agree"] == {"same"}
    assert len(by_kind["correction"]) == 3 and by_kind["correction"] <= {f"r{i}" for i in range(10)}


def test_test_runs_draws_from_the_newest_dry_run_and_otherwise_from_the_real_one(tmp_path):
    runs = tmp_path / "runs"
    _files(runs, "a" * 32, False, [(f"real{i}", "promote") for i in range(5)], finished=5.0)
    _files(runs, "b" * 32, True, [(f"old{i}", "promote") for i in range(5)], finished=6.0)
    _files(runs, "c" * 32, True, [(f"dry{i}", "relabel") for i in range(5)], finished=9.0)
    f = build_night(runs, _refs(tmp_path), tmp_path / "t", "3", "2026-11-06", n=20, test_runs=True,
                    log=lambda *_: None)
    data = json.loads(f.read_text())
    drawn = {it["sighting_id"] for it in data["items"]}  # the dry run's 5 corrections: up to 3 of them are drawn
    assert data["run_id"] == "c" * 32 and len(drawn) == 3 and drawn <= {f"dry{i}" for i in range(5)}
    g = build_night(runs, _refs(tmp_path), tmp_path / "r", "3", "2026-11-06", n=20, log=lambda *_: None)
    assert json.loads(g.read_text())["run_id"] == "a" * 32
    only_real = tmp_path / "runs2"
    _files(only_real, "d" * 32, False, [("x", "promote")])
    assert build_night(only_real, _refs(tmp_path), tmp_path / "n", "3", "2026-11-06", test_runs=True,
                       log=lambda *_: None) is None  # a test line draws only from dry runs


# W6: options ------------------------------------------------------------------------------------------------------


def _run_args(tmp_path, **kw):
    tok = tmp_path / "tok"
    tok.write_text(TOKEN + "\n")
    point = tmp_path / "point.json"
    point.write_text(json.dumps({"thresholds": {}, "quality": {}, "ref_policy": {}}))
    base = dict(backend="https://b.example/api", token_file=str(tok), point=str(point), max_refs=None,
                window_days=None, models=None, emb=str(tmp_path), face_model=None, body_model=None, lan_crops=None,
                cdn_cache=str(tmp_path / "cdn"), day="2026-10-20", tz="Asia/Shanghai", facility="3",
                out=str(tmp_path / "o"), dry_run=False, max_promote_share=None, keep_crops=False)
    return SimpleNamespace(**{**base, **kw})


def _captured(tmp_path, monkeypatch, **kw):
    import vbb_reid_server.run as runmod
    seen = {}
    monkeypatch.setattr(runmod, "run_night", lambda client, facility, day, **k: seen.update(k) or {})
    cmd_run(_run_args(tmp_path, **kw))
    return seen["earlier"]


def test_the_run_options_set_the_earlier_nights_policy(tmp_path, monkeypatch):
    assert _captured(tmp_path, monkeypatch) == EarlierPolicy(nights=0, test_runs=False)  # no options: the defaults
    got = _captured(tmp_path, monkeypatch, earlier_nights=3, earlier_test_runs=True)
    assert (got.nights, got.test_runs) == (3, True)
    assert _captured(tmp_path, monkeypatch, earlier_nights=0).nights == 0


def test_an_answered_picture_is_an_anchor_in_the_run(tmp_path):
    fake = _night(tmp_path)
    root = tmp_path / "verify"
    root.mkdir()
    (root / "refs.json").write_text(json.dumps({  # q3 was answered as pB before the run started
        "facility_id": "3", "built_at": 1,
        "people": [{"person_id": "pB", "photos": [{"sighting_id": "q3", "day": DAY}]}]}))
    out = _run(tmp_path, fake, verify_root=root)
    assert out["regroup"]["reasons"].get("anchor") == 1
    assert "q3" not in {sid for (sid, _), r in fake.labels.items()}  # a human's answer needs no machine row


def test_verify_build_gets_the_test_runs_option(tmp_path, monkeypatch):
    import vbb_reid_server.verify as vmod
    from vbb_reid_server.cli import cmd_verify_build
    seen = []
    monkeypatch.setattr(vmod, "build_night", lambda *a, **k: seen.append(k))
    args = SimpleNamespace(runs=str(tmp_path), refs=str(tmp_path / "r.json"), out=str(tmp_path), facility="3",
                           day="2026-10-20", n=20, run_id=None)
    cmd_verify_build(args)
    cmd_verify_build(SimpleNamespace(**{**vars(args), "test_runs": True}))
    assert [k["test_runs"] for k in seen] == [False, True]


def test_the_parser_knows_the_new_options():
    p = build_parser()
    base = ["run", "--backend", "b", "--token-file", "t", "--facility", "3", "--point", "p", "--emb", "e",
            "--cdn-cache", "c", "--out", "o"]
    a = p.parse_args(base)
    assert (a.earlier_nights, a.earlier_test_runs) == (0, False)
    a = p.parse_args(base + ["--earlier-nights", "0", "--earlier-test-runs"])
    assert (a.earlier_nights, a.earlier_test_runs) == (0, True)
    v = ["verify-build", "--runs", "r", "--refs", "f", "--out", "o", "--facility", "3"]
    assert p.parse_args(v).test_runs is False and p.parse_args(v + ["--test-runs"]).test_runs is True


# W5: scripts/nightly_run.sh ----------------------------------------------------------------------------------------

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nightly_run.sh"


NEEDS_BOX = pytest.mark.skipif(
    not SCRIPT.exists() or sys.platform == "darwin"
    or not (Path("/usr/bin/flock").exists() or Path("/bin/flock").exists()),
    reason="the script needs flock and GNU timeout (the GPU box has them) and is not in every test copy")


def _run_script(tmp_path, *args, test_line=False, strangers_only=False):
    """The real script against a stub `vbb-reid-server` that records its arguments, one line per call."""
    venv, root = tmp_path / "venv", tmp_path / "root"
    (venv / "bin").mkdir(parents=True)
    stub = venv / "bin" / "vbb-reid-server"
    stub.write_text('#!/bin/bash\necho "$@" >> "$STUB_LOG"\n')
    stub.chmod(0o755)
    (root / "verify").mkdir(parents=True)
    (root / "verify" / "refs.json").write_text("{}")
    env = {**os.environ, "VBB_RUN_VENV": str(venv), "VBB_RUN_ROOT": str(root), "STUB_LOG": str(tmp_path / "calls.txt"),
           "HOME": str(tmp_path)}
    env.pop("VBB_RUN_TEST", None)
    env.pop("VBB_RUN_STRANGERS_ONLY", None)
    if test_line:
        env["VBB_RUN_TEST"] = "1"
    if strangers_only:
        env["VBB_RUN_STRANGERS_ONLY"] = "1"
    done = subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls.txt").read_text().splitlines() if (tmp_path / "calls.txt").exists() else []
    return done, [c.split() for c in calls]


@NEEDS_BOX
def test_the_script_runs_the_normal_path_when_not_asked_for_the_test_line(tmp_path):
    done, calls = _run_script(tmp_path)
    assert done.returncode == 0, done.stderr
    assert [c[0] for c in calls] == ["run", "verify-build", "corrections"]
    assert "--dry-run" not in calls[0] and "--earlier-test-runs" not in calls[0] and "--test-runs" not in calls[1]


@NEEDS_BOX
def test_the_test_line_is_a_dry_run_with_earlier_test_runs_a_dry_check_page_and_no_corrections(tmp_path):
    done, calls = _run_script(tmp_path, test_line=True)
    assert done.returncode == 0, done.stderr
    assert [c[0] for c in calls] == ["run", "verify-build"]  # no correction list
    assert "--dry-run" in calls[0] and "--earlier-test-runs" in calls[0]
    assert "--test-runs" in calls[1]
    (tmp_path / "b").mkdir()
    done, calls = _run_script(tmp_path / "b", "--day", "2026-11-02", test_line=True)
    assert [c[0] for c in calls] == ["run"] and calls[0].count("--day") == 2  # an argument run skips the check page


@NEEDS_BOX
def test_the_test_line_with_strangers_only_pushes_only_strangers_and_draws_the_check_page_from_the_real_run(tmp_path):
    done, calls = _run_script(tmp_path, test_line=True, strangers_only=True)
    assert done.returncode == 0, done.stderr
    assert [c[0] for c in calls] == ["run", "verify-build"]  # still no correction list
    assert "--strangers-only" in calls[0] and "--earlier-test-runs" in calls[0] and "--dry-run" not in calls[0]
    # the run is not a dry run, and verify-build --test-runs reads ONLY dry runs: with it the page would never be drawn
    assert "--test-runs" not in calls[1]
    (tmp_path / "b").mkdir()
    done, calls = _run_script(tmp_path / "b", "--day", "2026-11-02", test_line=True, strangers_only=True)
    assert [c[0] for c in calls] == ["run"] and calls[0].count("--day") == 2  # an argument run skips the check page
    assert "--strangers-only" in calls[0] and "--earlier-test-runs" in calls[0]  # the same RUN_ARGS as without it


@NEEDS_BOX
def test_strangers_only_does_nothing_without_the_test_line(tmp_path):
    done, calls = _run_script(tmp_path, strangers_only=True)
    assert done.returncode == 0, done.stderr
    assert [c[0] for c in calls] == ["run", "verify-build", "corrections"]
    assert "--strangers-only" not in calls[0] and "--dry-run" not in calls[0] and "--earlier-test-runs" not in calls[0]
    assert "--test-runs" not in calls[1]


# #175: confirmed strangers in the run -----------------------------------------------------------------------------

MID = "m_0123456789ab"  # a made-up stranger id


def _stranger_row(sid, person_id=MID, score=0.91):
    return {"sighting_id": sid, "state": "stranger", "relation": "promote", "via": "face", "confidence": score,
            "person_id": person_id, "face_sim": score, "margin": None, "body_sim": None,
            "evidence": {"rule": "newpeople", "join_bar": 0.5}}


def _stranger_night(monkeypatch, rows=(), status="ok", summary=None, raises=None, seen=None, unknown=None, urls=None):
    """Replace ``strangers.night`` as run.py reaches it; ``seen`` collects (facility, day, keyword arguments)."""
    import vbb_reid_server.run as runmod

    def night(client, facility, day, **kw):
        if seen is not None:
            seen.append((facility, day, kw))
        if raises is not None:
            raise raises
        return {"status": status, "rows": list(rows), "summary": {} if summary is None else summary,
                "unknown": list(unknown or []), "urls": dict(urls or {})}
    monkeypatch.setattr(runmod.strangers, "night", night)


def _unknown_call(sid, board_state="uncertain"):
    return {"sighting_id": sid, "board_state": board_state, "best": 0.11, "gate": 0.4, "url": f"https://x.test/{sid}"}


def _verify_root(tmp_path, registry=False):
    """The folder of the check pages; ``registry``: with a stranger registry file in it (only its being there matters
    to run.py, ``strangers.night`` is replaced)."""
    root = tmp_path / "verify"
    root.mkdir(exist_ok=True)
    if registry:
        (root / "newpeople").mkdir(exist_ok=True)
        (root / "newpeople" / "strangers.json").write_text("{}")
    return root


def _pushed_rows(fake):
    return [r for path, payload in fake.calls if path == "worker/labels/push" for r in payload["rows"]]


def _sidecars(tmp_path):
    return sorted((tmp_path / "out").glob("newpeople_*"))


def test_stranger_rows_follow_the_names_and_are_counted_apart(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3"), _stranger_row("q4", score=0.8)])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    rows = _pushed_rows(fake)
    assert [(r["sighting_id"], r["state"]) for r in rows] == [("q1", "known"), ("q3", "stranger"), ("q4", "stranger")]
    counts = fake.runs[out["run_id"]]["counts"]
    assert counts["pushed_stranger"] == 2 and counts["pushed_promote"] == 1, "a stranger row is not a promotion"
    assert counts["labels"] == 3 and counts["accepted"] == 3
    assert not {"withheld", "stranger_error", "stranger_dropped"} & set(counts)
    assert fake.runs[out["run_id"]]["status"] == "done" and out["guard_failures"] == []


def test_the_promote_share_guard_does_not_count_stranger_rows(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3"), _stranger_row("q4"), _stranger_row("q5")])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path), guards=Guards(max_promote_share=0.4))
    assert out["counts"]["pushed_promote"] == 1 and out["counts"]["pushed_stranger"] == 3
    assert out["guard_failures"] == [], "1 promotion of 3 sightings is under 40 %; 4 rows would be over"


def test_strangers_only_sends_only_the_stranger_rows_and_keeps_the_names_locally(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3")])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path), strangers_only=True)
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q3"]
    counts = fake.runs[out["run_id"]]["counts"]
    assert counts["withheld"] == 1 and counts["pushed_stranger"] == 1 and counts["labels"] == 1
    assert "pushed_promote" not in counts and ("q1", out["run_id"]) not in fake.labels
    path = next((tmp_path / "out").glob(f"labels_3_{DAY}_{out['run_id'][:8]}.csv"))
    with path.open(newline="", encoding="utf-8") as fh:
        local = {r["sighting_id"]: r for r in csv.DictReader(fh)}
    assert (local["q1"]["state"], local["q1"]["relation"], local["q1"]["person_id"]) == ("known", "promote", "pA")
    assert fake.runs[out["run_id"]]["status"] == "done"


@pytest.mark.parametrize("status", ["ok", "no_registry"])
def test_strangers_only_without_stranger_rows_still_registers_and_finishes(tmp_path, monkeypatch, status):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, status=status)
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path), strangers_only=True)
    assert "worker/runs/register" in fake.paths() and "worker/labels/push" not in fake.paths()
    run = fake.runs[out["run_id"]]
    assert run["status"] == "done" and run["counts"]["labels"] == 0 and run["counts"]["withheld"] == 1
    assert json.loads(next((tmp_path / "out").glob("run_*.json")).read_text())["dry_run"] is False


def test_a_stranger_row_on_a_sighting_that_has_a_name_row_is_dropped_and_counted(tmp_path, monkeypatch):
    fake = _night(tmp_path)  # q1 is named (promote); q2 is human-labeled, so it has a decided row that is never pushed
    _stranger_night(monkeypatch, rows=[_stranger_row("q1"), _stranger_row("q2"), _stranger_row("q3")])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    rows = _pushed_rows(fake)
    assert [(r["sighting_id"], r["state"]) for r in rows] == [("q1", "known"), ("q3", "stranger")]
    counts = fake.runs[out["run_id"]]["counts"]
    assert counts["stranger_dropped"] == 2 and counts["pushed_stranger"] == 1 and counts["labels"] == 2


def test_a_failure_in_the_stranger_step_leaves_the_names_pushed_and_is_reported(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, raises=RuntimeError("registry is damaged"))
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path, registry=True))
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]
    run = fake.runs[out["run_id"]]
    assert run["status"] == "done" and run["counts"]["stranger_error"] == 1 and run["counts"]["pushed_promote"] == 1
    assert out["guard_failures"] == ["stranger labels failed: RuntimeError"]
    assert run["counts"]["guard_failures"] == 1
    side = json.loads(_sidecars(tmp_path)[0].read_text())
    assert (side["status"], side["rows"], side["summary"]) == ("error", [], {})


def test_a_failure_writing_the_nights_stranger_file_leaves_the_names_pushed_and_sends_no_stranger_row(
        tmp_path, monkeypatch):
    import vbb_reid_server.run as runmod

    def full_disk(path, obj):
        raise OSError("no space left on device")
    monkeypatch.setattr(runmod, "_write_stranger_file", full_disk)
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3")], summary={"cards": {}})
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path, registry=True))
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]  # the name went out, the stranger row did not
    run = fake.runs[out["run_id"]]
    assert run["status"] == "done" and run["counts"]["stranger_error"] == 1 and "pushed_stranger" not in run["counts"]
    assert out["guard_failures"] == ["stranger labels failed: OSError"] and out["strangers"] == {"status": "error"}


def test_a_stranger_step_answer_that_is_not_what_it_should_be_leaves_the_names_pushed(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[{"state": "stranger"}])  # a row without its sighting id
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path, registry=True))
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]
    assert out["guard_failures"] == ["stranger labels failed: KeyError"]
    assert fake.runs[out["run_id"]]["counts"]["stranger_error"] == 1


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_an_interrupt_in_the_stranger_step_is_not_swallowed(tmp_path, monkeypatch, stop):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, raises=stop())
    with pytest.raises(stop):
        _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert "worker/runs/register" not in fake.paths() and not fake.runs and not _sidecars(tmp_path)


@pytest.mark.parametrize("reason", ["relation_mismatch", "made_up_reason"])
def test_every_rejection_reason_is_a_guard_failure(tmp_path, reason):
    fake = _night(tmp_path, reject={"q1": reason})
    out = _run(tmp_path, fake)
    assert out["guard_failures"] == [f"1 row(s) rejected as {reason}"]
    assert fake.runs[out["run_id"]]["counts"][f"rejected_{reason}"] == 1


def test_the_five_known_rejection_reasons_keep_their_order_and_the_others_follow_sorted():
    rejected = Counter({"zeta": 1, "human_labeled": 2, "alpha": 4, "not_in_roster": 3, "bad_row": 5})
    got = guard_failures({"labels": 1}, rejected, 3, Guards())
    assert got == ["3 row(s) rejected as not_in_roster", "5 row(s) rejected as bad_row",
                   "2 row(s) rejected as human_labeled", "4 row(s) rejected as alpha", "1 row(s) rejected as zeta"]


def test_a_strangers_only_run_that_withheld_names_is_not_an_empty_run():
    assert guard_failures({"labels": 0}, Counter(), 30, Guards()) == ["no labels from 30 sightings"]
    assert guard_failures({"labels": 0, "withheld": 12}, Counter(), 30, Guards()) == []


def test_a_dry_run_asks_the_stranger_step_not_to_write_and_sends_nothing(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    seen = []
    _stranger_night(monkeypatch, rows=[_stranger_row("q3")], seen=seen)
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path), dry_run=True, strangers_only=True, stranger_nights=3,
               earlier=EarlierPolicy(nights=7))
    assert not fake.runs and set(fake.paths()) == {"worker/sightings/pull", "worker/references/pull"}
    (facility, day, kw), = seen
    assert (facility, day) == (3, DAY) and kw["write"] is False and kw["nights"] == 3 and kw["test_runs"] is False
    assert set(kw["pulled"]) == {f"2026-10-{d}" for d in range(13, 20)}  # the earlier nights the run already pulled
    assert kw["verify_root"] == tmp_path / "verify" and kw["runs_dir"] == tmp_path / "out"
    assert kw["emb_root"] == tmp_path / "emb"
    assert out["counts"]["pushed_stranger"] == 1 and out["counts"]["withheld"] == 1
    assert len(_sidecars(tmp_path)) == 1, "the record of the night is written in a dry run too"


def test_a_real_run_asks_the_stranger_step_to_write_and_passes_the_test_runs_option(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    seen = []
    _stranger_night(monkeypatch, seen=seen)
    _run(tmp_path, fake, verify_root=_verify_root(tmp_path), earlier=EarlierPolicy(test_runs=True))
    (_, _, kw), = seen
    assert kw["write"] is True and kw["nights"] == 7 and kw["test_runs"] is True
    # no earlier night for the names: what the stranger step gets is the recent nights the kept answers read
    assert set(kw["pulled"]) == {f"2026-10-{d}" for d in range(14, 20)}


def test_without_a_verify_root_the_stranger_step_is_never_called(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    seen = []
    _stranger_night(monkeypatch, rows=[_stranger_row("q3")], seen=seen)
    out = _run(tmp_path, fake)
    assert seen == [] and [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]
    assert "pushed_stranger" not in out["counts"] and not _sidecars(tmp_path)


def test_with_no_registry_the_run_pushes_what_it_pushed_before_and_counts_the_unknown_calls(tmp_path, monkeypatch):
    base_fake = _night(tmp_path)
    base = _run(tmp_path, base_fake)
    fake = _night(tmp_path)
    seen = []
    _stranger_night(monkeypatch, status="no_registry", seen=seen, unknown=[_unknown_call("q5"), _unknown_call("q6")])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert len(seen) == 1, "the stub was reached, so this compares a real no_registry answer with the old run"
    assert _pushed_rows(fake) == _pushed_rows(base_fake)
    assert fake.runs[out["run_id"]]["counts"] == {**base_fake.runs[base["run_id"]]["counts"], "unknown": 2}
    assert set(out) == set(base) and out["guard_failures"] == base["guard_failures"] == []  # no "strangers" entry

    def written(run_id):
        return sorted(p.name.replace(run_id[:8], "RID") for p in (tmp_path / "out").iterdir()
                      if run_id[:8] in p.name and not p.name.startswith("newpeople_"))
    assert written(out["run_id"]) == written(base["run_id"]) and len(_sidecars(tmp_path)) == 1


def test_a_run_without_a_registry_writes_the_nights_file_with_its_status_and_the_unknown_calls(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, status="no_registry", unknown=[_unknown_call("q5", "known"), _unknown_call("q6")],
                    summary={"unknown": 2, "unknown_board_named": 1})
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    side = json.loads(_sidecars(tmp_path)[0].read_text())
    assert (side["run_id"], side["day"], side["status"], side["rows"]) == (out["run_id"], DAY, "no_registry", [])
    assert side["unknown"] == [_unknown_call("q5", "known"), _unknown_call("q6")]
    assert side["summary"] == {"unknown": 2, "unknown_board_named": 1}


def test_the_check_page_draws_the_stranger_rows_and_unknown_calls_from_the_file_the_run_wrote(tmp_path, monkeypatch):
    """The night file's writer (run.py) and its reader (verify.build_night) agree on its shape and name."""
    from test_verify import _write_preview, _write_registry  # local: this module has its own _refs / _unknown_call
    fake = _night(tmp_path)  # q1 is named (promote)
    root = _verify_root(tmp_path)
    _write_registry(root, [("a", "active", ["seed1"])])
    _write_preview(root, [("seed1", IMAGE_PREFIX + "x/seed1.jpg", "2026-10-19")])
    call = {"sighting_id": "q5", "board_state": "uncertain", "best": 0.11, "gate": 0.4, "url": IMAGE_PREFIX + "x/q5.jpg"}
    _stranger_night(monkeypatch, rows=[_stranger_row("q3", person_id="m_" + "a" * 12)], unknown=[call],
                    urls={"q3": IMAGE_PREFIX + "x/q3.jpg", "q5": IMAGE_PREFIX + "x/q5.jpg"})
    _run(tmp_path, fake, verify_root=root)
    f = build_night(tmp_path / "out", _refs(tmp_path), root, "3", DAY, n=20, log=lambda *_: None)
    data = json.loads(f.read_text())
    kinds = {it["sighting_id"]: it["kind"] for it in data["items"]}
    assert kinds.get("q3") == "stranger" and kinds.get("q5") == "unknown"
    assert [s["stranger_id"] for s in data["strangers"]] == ["m_" + "a" * 12]


def test_an_unknown_call_on_a_picture_the_run_named_is_left_out_of_the_file_and_the_count(tmp_path, monkeypatch):
    fake = _night(tmp_path)  # q1 is named (promote)
    _stranger_night(monkeypatch, status="no_registry", unknown=[_unknown_call("q1"), _unknown_call("q5")])
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert [c["sighting_id"] for c in json.loads(_sidecars(tmp_path)[0].read_text())["unknown"]] == ["q5"]
    assert fake.runs[out["run_id"]]["counts"]["unknown"] == 1


def test_a_failure_of_the_step_without_a_registry_counts_unknown_error_and_adds_no_guard_line(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, raises=RuntimeError("the pull is down"))
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]  # the names are pushed all the same
    run = fake.runs[out["run_id"]]
    counts = run["counts"]
    assert run["status"] == "done" and counts["unknown_error"] == 1 and counts["pushed_promote"] == 1
    assert "stranger_error" not in counts and "unknown" not in counts
    assert out["guard_failures"] == [] and counts["guard_failures"] == 0
    side = json.loads(_sidecars(tmp_path)[0].read_text())
    assert (side["status"], side["rows"], side["unknown"], side["summary"]) == ("error", [], [], {})


def test_a_failure_of_the_step_with_a_registry_keeps_the_guard_line_and_counts_no_unknown_error(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, raises=RuntimeError("registry is damaged"))
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path, registry=True))
    counts = fake.runs[out["run_id"]]["counts"]
    assert counts["stranger_error"] == 1 and "unknown_error" not in counts
    assert out["guard_failures"] == ["stranger labels failed: RuntimeError"]


def test_the_nights_file_rows_carry_their_link_and_the_rows_pushed_to_the_backend_carry_none(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3"), _stranger_row("q4", score=0.8)],
                    urls={"q3": "https://x.test/q3", "q9": "https://x.test/q9"})
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    side = json.loads(_sidecars(tmp_path)[0].read_text())
    assert [(r["sighting_id"], r["url"]) for r in side["rows"]] == [("q3", "https://x.test/q3"), ("q4", None)]
    pushed = [r for r in _pushed_rows(fake) if r["state"] == "stranger"]
    assert [r["sighting_id"] for r in pushed] == ["q3", "q4"]
    assert all("url" not in r and set(r) == set(_stranger_row("q3")) for r in pushed)
    assert out["strangers"]["status"] == "ok"


def test_the_sidecar_file_holds_the_nights_stranger_rows_and_summary_and_is_written_atomically(tmp_path, monkeypatch):
    import vbb_reid_server.run as runmod
    summary = {"join_bar": 0.5, "nights": [{"day": DAY, "status": "used"}],
               "strangers": [{"id_tail": "89ab", "rows": 2, "window": 5, "clashes": 0}], "retired": []}
    replaced = []
    real_replace = os.replace

    def spy(a, b):
        replaced.append((Path(a).name, Path(b).name))
        real_replace(a, b)
    monkeypatch.setattr(runmod.os, "replace", spy)
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3"), _stranger_row("q4", score=0.8)], summary=summary,
                    unknown=[_unknown_call("q5")], urls={"q3": "https://x.test/q3"})
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    name = f"newpeople_3_{DAY}_{out['run_id'][:8]}.json"
    assert [p.name for p in _sidecars(tmp_path)] == [name], "no temporary file is left"
    assert (name + ".tmp", name) in replaced
    assert json.loads((tmp_path / "out" / name).read_text()) == {
        "run_id": out["run_id"], "day": DAY, "status": "ok", "summary": summary,
        "rows": [{"sighting_id": "q3", "person_id": MID, "score": 0.91, "url": "https://x.test/q3"},
                 {"sighting_id": "q4", "person_id": MID, "score": 0.8, "url": None}],
        "unknown": [_unknown_call("q5")]}
    assert out["strangers"] == {"status": "ok", **summary}


def test_the_report_prints_the_card_counts_from_the_file_the_run_wrote(tmp_path, monkeypatch):
    """The run writes the night's file and ``strangers.report`` reads it: two modules, one shape."""
    from vbb_reid_server import strangers
    cards = {"45": {"classes_before": 3, "loose_before": 1, "classes_after": 2, "loose_after": 0, "machine_cards": 1,
                    "from_uncertain": 4}}
    summary = {"join_bar": 0.5, "nights": [{"day": DAY, "status": "used"}],
               "strangers": [{"id_tail": MID[-4:], "rows": 2, "window": 5, "clashes": 0}], "retired": [], "cards": cards}
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, rows=[_stranger_row("q3"), _stranger_row("q4", score=0.8)], summary=summary)
    _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert strangers.report(tmp_path / "out", "3", [DAY]) == [
        f"{DAY}: ok, 2 row(s)", f"  stranger ..{MID[-4:]}: 2 row(s)", "  nobody we know: 0 (on board-named pictures: 0)",
        "  camera 45: classes 3 -> 2, loose 1 -> 0, 1 machine card(s), 4 from uncertain"]


@pytest.mark.parametrize("status", ["other_facility", "no_active", "other_model", "no_registry"])
def test_the_sidecar_is_written_for_every_status(tmp_path, monkeypatch, status):
    fake = _night(tmp_path)
    _stranger_night(monkeypatch, status=status)
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    side = json.loads(_sidecars(tmp_path)[0].read_text())
    assert (side["status"], side["rows"], side["unknown"], side["summary"]) == (status, [], [], {})
    assert ("strangers" in out) == (status != "no_registry")  # the run's own summary says nothing of a missing registry
    assert "pushed_stranger" not in out["counts"]
    if status != "no_registry":
        assert out["strangers"] == {"status": status}


def test_the_parser_knows_the_stranger_options():
    p = build_parser()
    base = ["run", "--backend", "b", "--token-file", "t", "--facility", "3", "--point", "p", "--emb", "e",
            "--cdn-cache", "c", "--out", "o"]
    a = p.parse_args(base)
    assert (a.strangers_only, a.stranger_nights) == (False, 7)
    a = p.parse_args(base + ["--strangers-only", "--stranger-nights", "3"])
    assert (a.strangers_only, a.stranger_nights) == (True, 3)
    assert p.parse_args(base + ["--stranger-nights", "1"]).stranger_nights == 1
    for bad in ("0", "-2", "x"):
        with pytest.raises(SystemExit):
            p.parse_args(base + ["--stranger-nights", bad])


def test_the_run_command_passes_the_stranger_options_on(tmp_path, monkeypatch):
    import vbb_reid_server.run as runmod
    seen = []
    monkeypatch.setattr(runmod, "run_night", lambda client, facility, day, **k: seen.append(k) or {})
    cmd_run(_run_args(tmp_path))  # a namespace without the options: the defaults
    cmd_run(_run_args(tmp_path, strangers_only=True, stranger_nights=3))
    assert [(k["strangers_only"], k["stranger_nights"]) for k in seen] == [(False, 7), (True, 3)]


# kept answers and "not on the list" marks in the run -------------------------------------------------------------


def _nights_asked(fake):
    """The days the run asked sightings for, in order (the first page of each pull)."""
    return [c[1]["day"] for c in fake.calls if c[0] == "worker/sightings/pull" and not c[1]["cursor"]]


def _run_on(tmp_path, fake, day, *, log=lambda *a: None, **kw):
    """``_run`` for any night and log."""
    th = Thresholds(face_sim=0.40, face_margin=0.05, face_q_min=0.0, min_face_norm=14.0, body_enabled=False)
    start = ms(*map(int, day.split("-")), 23) + 3 * 3_600_000
    return run_night(client_for(fake), 3, day, th=th, quality=QualityPolicy(), policy=RefPolicy(max_refs=50),
                     emb_root=tmp_path / "emb", out_dir=tmp_path / "out", face_id=FACE_ID, worker_id="gpu-ubun",
                     now_ms=lambda: start, log=log, **kw)


def _look_alike_night(tmp_path, marked_day=PRIOR):
    """pA and pB with eight checked pictures each on 10-18. Tonight's q1 is somebody who looks like pA and is not on the
    list (0.85 of pA's direction, 0.45 of their own); three pictures of them are marked so on ``marked_day``. Exact
    vectors, every picture with a direction of its own for the rest. Run it with ``min_impostors=5``."""
    rest = iter(range(4, 32))

    def face(sid, axis, along, own=0.0):
        v = np.zeros(32, dtype=np.float32)
        v[axis], v[2], v[next(rest)] = along, own, np.sqrt(1 - along**2 - own**2)
        return sid, 0, v, 0.9, 80.0

    cosines = [0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81]
    people = (("pA", 0), ("pB", 1))
    write_face_cache(tmp_path / "emb", "3", "2026-10-18",
                     [face(f"r{who}{i}", axis, c) for who, axis in people for i, c in enumerate(cosines)])
    write_face_cache(tmp_path / "emb", "3", marked_day, [face(f"n{i}", 0, 0.85, 0.45) for i in range(3)])
    write_face_cache(tmp_path / "emb", "3", DAY, [face("q1", 0, 0.85, 0.45)])
    refs = [_ref(f"r{who}{i}", who, ms(2026, 10, 18, 9) + i * 1000, reviewed=True)
            for who, _ in people for i in range(len(cosines))]
    marked = ms(*map(int, marked_day.split("-")), 9)
    sightings = [_probe("q1", ms(2026, 10, 20, 9))] + [
        _probe(f"n{i}", marked + i * 1000, _day=marked_day, human_labeled=True, human_state="stranger",
               human_reviewed=True) for i in range(3)]
    return FakeBackend(sightings, refs, ROSTER)


def test_a_later_run_names_a_person_from_the_kept_answers_once_the_backend_no_longer_returns_their_pictures(tmp_path):
    fake = _night(tmp_path)
    root = _verify_root(tmp_path)
    _run(tmp_path, fake, verify_root=root)
    data = json.loads((root / "kept_answers_3.json").read_text())
    assert Counter(r["person_id"] for r in data["answers"].values()) == {"pA": 35, "pB": 35}
    assert {"2026-10-18", DAY} <= set(data["nights"])

    later = "2026-12-25"  # the pictures of 10-18 are older than the 60 days asked for
    fake.sightings.append(_probe("late1", ms(2026, 12, 25, 9), _day=later))
    write_face_cache(tmp_path / "emb", "3", later,
                     [("late1", 0, near(basis(0), 0.02, np.random.default_rng(4)), 0.9, 80.0)])
    fake.calls.clear()
    out = _run_on(tmp_path, fake, later, verify_root=root)
    assert fake.runs[out["run_id"]]["status"] == "done"
    assert [(r["sighting_id"], r["person_id"]) for r in _pushed_rows(fake)] == [("late1", "pA")]

    for f in root.glob("kept_answers_*"):
        f.unlink()
    fake.calls.clear()
    _run_on(tmp_path, fake, later, verify_root=root)
    assert _pushed_rows(fake) == []  # without the kept file there is nobody to compare with


def test_a_not_on_the_list_mark_of_an_earlier_night_takes_a_wrong_name_back(tmp_path):
    fake = _look_alike_night(tmp_path)
    _run(tmp_path, fake, params=Params(min_impostors=5))  # no verify root: the marks are never read
    assert [(r["sighting_id"], r["person_id"]) for r in _pushed_rows(fake)] == [("q1", "pA")]
    fake.calls.clear()
    out = _run(tmp_path, fake, params=Params(min_impostors=5), verify_root=_verify_root(tmp_path))
    assert _pushed_rows(fake) == [] and fake.runs[out["run_id"]]["status"] == "done"
    assert out["regroup"]["reasons"]["not_listed"] == 1 and out["regroup"]["unlisted"] == 3


def test_a_dry_run_reads_the_kept_file_and_the_earlier_nights_and_writes_nothing(tmp_path):
    fake = _look_alike_night(tmp_path, marked_day="2026-10-05")
    root = _verify_root(tmp_path)
    marks = {f"n{i}": kept_answers.Answer("2026-10-05", None, 0) for i in range(3)}
    kept_answers.save(root, "3", kept_answers.Kept(marks, frozenset({"2026-10-05"})))  # read before: not pulled again
    before = (root / "kept_answers_3.json").read_bytes()
    out = _run(tmp_path, fake, params=Params(min_impostors=5), verify_root=root, dry_run=True)
    assert out["regroup"]["reasons"]["not_listed"] == 1  # only the file knows the marks
    assert PRIOR in _nights_asked(fake) and "2026-10-05" not in _nights_asked(fake)
    assert (root / "kept_answers_3.json").read_bytes() == before
    assert not (root / "kept_answers_3.json.prev").exists()


def test_the_first_failed_pull_ends_the_reading_and_the_run_finishes_as_done(tmp_path, monkeypatch):
    from test_v020 import Refused
    fake = _night(tmp_path)
    real = fake._worker_sightings_pull

    def pull(p):
        if p["day"] == "2026-10-18":
            raise Refused("backend busy")
        return real(p)
    fake._worker_sightings_pull = pull
    _stranger_night(monkeypatch)  # replaced: every pull below is the names' or the kept answers'
    root = _verify_root(tmp_path)
    out = _run(tmp_path, fake, verify_root=root)
    assert _nights_asked(fake) == [DAY, PRIOR, "2026-10-18"]  # newest first, nothing after the failure
    assert fake.runs[out["run_id"]]["status"] == "done" and out["guard_failures"] == []
    assert set(json.loads((root / "kept_answers_3.json").read_text())["nights"]) == {PRIOR, DAY}


def test_a_damaged_kept_file_gives_a_guard_line_stays_as_it_was_and_the_names_are_pushed(tmp_path):
    fake = _night(tmp_path)
    root = _verify_root(tmp_path)
    (root / "kept_answers_3.json").write_bytes(b'{"schema": 1, "ans')
    out = _run(tmp_path, fake, verify_root=root)
    assert out["guard_failures"] == ["kept answers: not readable"]
    run = fake.runs[out["run_id"]]
    assert run["status"] == "done" and run["counts"]["guard_failures"] == 1
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]
    assert (root / "kept_answers_3.json").read_bytes() == b'{"schema": 1, "ans'
    assert not (root / "kept_answers_3.json.prev").exists()


def test_a_kept_file_that_cannot_be_saved_gives_a_guard_line_and_the_names_are_pushed(tmp_path, monkeypatch):
    def full_disk(*a):
        raise OSError("no space left on device")
    monkeypatch.setattr(kept_answers, "save", full_disk)
    fake = _night(tmp_path)
    out = _run(tmp_path, fake, verify_root=_verify_root(tmp_path))
    assert out["guard_failures"] == ["kept answers: not saved"]
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]


def test_any_other_failure_of_the_kept_answers_is_a_guard_line_without_the_token_and_the_names_go_on(
        tmp_path, monkeypatch):
    def boom(*a):
        raise RuntimeError(f"boom {TOKEN}")
    monkeypatch.setattr(kept_answers, "updated", boom)
    fake = _night(tmp_path)
    lines = []
    out = _run_on(tmp_path, fake, DAY, log=lines.append, verify_root=_verify_root(tmp_path))
    assert out["guard_failures"] == ["kept answers: failed: RuntimeError"]
    assert [r["sighting_id"] for r in _pushed_rows(fake)] == ["q1"]
    assert any("boom ***" in line for line in lines) and not any(TOKEN in line for line in lines)


def test_the_stranger_step_gets_the_six_recent_nights_rows_and_none_of_those_is_pulled_twice(tmp_path, monkeypatch):
    fake = _night(tmp_path)
    fake.sightings.append(_probe("y1", ms(2026, 10, 19, 9), _day=PRIOR))
    seen = []
    _stranger_night(monkeypatch, seen=seen)
    _run(tmp_path, fake, verify_root=_verify_root(tmp_path), earlier=EarlierPolicy(nights=7))
    (_, _, kw), = seen
    recent = [f"2026-10-{d}" for d in range(19, 13, -1)]
    assert set(kw["pulled"]) == {*recent, "2026-10-13"}  # 10-13: the earlier names look seven nights back
    assert [r["sighting_id"] for r in kw["pulled"][PRIOR]] == ["y1"]
    assert [_nights_asked(fake).count(d) for d in recent] == [1] * 6


def test_without_a_verify_root_no_earlier_night_is_read_and_no_kept_file_is_written(tmp_path):
    fake = _night(tmp_path)
    out = _run(tmp_path, fake)
    assert pulled_days(fake) == [DAY] and out["guard_failures"] == []
    assert not list(tmp_path.rglob("kept_answers*"))


def test_a_run_whose_verify_root_does_not_exist_yet_writes_the_kept_file_and_no_kept_answers_guard_line(tmp_path):
    fake = _night(tmp_path)
    root = tmp_path / "new_site" / "verify"
    out = _run(tmp_path, fake, verify_root=root)
    assert (root / "kept_answers_3.json").is_file()
    assert not [g for g in out["guard_failures"] if g.startswith("kept answers")]
