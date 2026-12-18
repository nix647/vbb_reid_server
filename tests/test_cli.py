"""Command-line wiring: model selection, strict config files, eval -> point.json -> shadow."""

import json

import pytest
from helpers import FACE_ID
from test_data_eval import build
from vbb_reid_server.cli import build_parser, main
from vbb_reid_server.embed import _dir


def test_an_ambiguous_model_name_is_an_error(tmp_path):
    exp, emb = build(tmp_path)
    _dir(emb, "face", "det.onnx|w600k_r50.onnx:sha256:aa:RGB:flip", "3")
    _dir(emb, "face", "det.onnx|w600k_r50.onnx:sha256:aa:RGB", "3")
    with pytest.raises(SystemExit) as e:
        main(["eval", "--export", str(exp), "--emb", str(emb), "--facility", "3", "--face-model", "w600k",
              "--out", str(tmp_path / "o")])
    assert "matches 2" in str(e.value)


def test_unknown_threshold_keys_are_an_error(tmp_path):
    exp, emb = build(tmp_path)
    th = tmp_path / "th.json"
    th.write_text(json.dumps({"face_simm": 0.4}))
    with pytest.raises(SystemExit) as e:
        main(["eval", "--export", str(exp), "--emb", str(emb), "--facility", "3", "--face-model", FACE_ID,
              "--thresholds", str(th), "--out", str(tmp_path / "o")])
    assert "face_simm" in str(e.value)


def test_eval_writes_a_point_that_shadow_reads_back(tmp_path, capsys):
    exp, emb = build(tmp_path)
    aliases = tmp_path / "aliases.csv"
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({"face_sim": [0.5], "face_margin": [0.1], "face_q_min": [0.2], "body_enabled": [False],
                                "min_refs": [3]}))
    out = tmp_path / "o"
    main(["eval", "--export", str(exp), "--aliases", str(aliases), "--emb", str(emb), "--facility", "3",
          "--face-model", FACE_ID, "--refs-mode", "temporal", "--grid", str(grid), "--ref-q-min", "0.3",
          "--min-precision-lo", "0.0", "--max-loo-fa", "1.0", "--min-labeled", "1", "--out", str(out)])
    point = out / "point_3_temporal.json"
    pt = json.loads(point.read_text())
    assert pt["thresholds"]["face_q_min"] == 0.2 and pt["ref_policy"]["ref_q_min"] == 0.3
    main(["shadow", "--export", str(exp), "--aliases", str(aliases), "--emb", str(emb), "--facility", "3",
          "--face-model", FACE_ID, "--point", str(point), "--days", "2026-10-20", "--out", str(tmp_path / "sh")])
    run = json.loads(next((tmp_path / "sh").glob("run_*.json")).read_text())
    assert run["thresholds"] == pt["thresholds"] and run["ref_policy"]["ref_q_min"] == 0.3
    assert run["label_cutoff_ms"] is not None  # production-like by default


def test_shipped_configs_load_and_unknown_grid_keys_are_refused(tmp_path):
    from pathlib import Path
    from vbb_reid_server.evaluate import load_grid
    from vbb_reid_server.quality import QualityPolicy
    root = Path(__file__).resolve().parents[1] / "configs"
    for p in (root / "quality").glob("*.json"):
        QualityPolicy.from_file(p)
    for p in (root / "grids").glob("*.json"):
        load_grid(str(p))
    bad = tmp_path / "g.json"
    bad.write_text(json.dumps({"face_simm": [0.3]}))
    with pytest.raises(ValueError):
        load_grid(str(bad))


def test_inspect_prints_measures_scores_and_decision(tmp_path, capsys):
    exp, emb = build(tmp_path)
    main(["inspect", "--export", str(exp), "--aliases", str(tmp_path / "aliases.csv"), "--emb", str(emb),
          "--facility", "3", "--face-model", FACE_ID, "--sightings", "tA0,unl0,nope"])
    out = capsys.readouterr().out
    assert "tA0" in out and "norm=" in out and "reference-usable=" in out and "face scores:" in out
    assert "decision:" in out and "nope: not a facility 3 sighting" in out


def test_targeted_adjudication_sample_by_machine_name_and_norm(tmp_path):
    import csv as csv_
    exp, emb = build(tmp_path)
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as fh:
        w = csv_.writer(fh)
        w.writerow(["sighting_id", "state", "human_labeled"])
        w.writerow(["unl0", "known", "0"])
    out = tmp_path / "s.csv"
    main(["adjudicate-sample", "--export", str(exp), "--facility", "3", "--n", "10", "--named-by", str(labels),
          "--norm-below", "25", "--emb", str(emb), "--face-model", FACE_ID, "--out", str(out)])
    assert [r["sighting_id"] for r in csv_.DictReader(out.open())] == ["unl0"]
    main(["adjudicate-sample", "--export", str(exp), "--facility", "3", "--n", "10", "--named-by", str(labels),
          "--norm-below", "15", "--emb", str(emb), "--face-model", FACE_ID, "--out", str(out)])
    assert list(csv_.DictReader(out.open())) == []  # the helper's faces all have norm 20



# #175: the confirmed strangers' commands ------------------------------------------------------------------------------


def _confirm_report(**kw):
    """What strangers.confirm answers (counts and id tails only), with made-up tails."""
    return {"built_at": 1700000000, "written": True, "withdrawn": ["f00d"],
            "people": [{"id_tail": "89ab", "groups": [1, 7], "seeds": 5, "left_out": 1, "what": "new"},
                       {"id_tail": "cdef", "groups": [3], "seeds": 4, "left_out": 0, "what": "kept"}],
            "skipped": [{"groups": [5], "why": "not_one_person"}], **kw}


def test_newpeople_confirm_passes_its_options_and_prints_counts_and_id_tails(tmp_path, monkeypatch, capsys):
    import vbb_reid_server.strangers as sm
    seen = []
    monkeypatch.setattr(sm, "confirm", lambda root, **kw: seen.append((root, kw)) or _confirm_report())
    main(["newpeople-confirm", "--verify-root", str(tmp_path / "v"), "--runs", str(tmp_path / "r"), "--emb",
          str(tmp_path / "e"), "--facility", "3"])
    (root, kw), = seen
    assert root == tmp_path / "v" and kw == {"facility": "3", "runs_dir": tmp_path / "r", "emb_root": tmp_path / "e",
                                             "test_runs": False, "dry_run": False}
    out = capsys.readouterr().out
    lines = [x for x in out.splitlines() if x]
    assert lines and all(x.startswith("[newpeople-confirm]") for x in lines)
    assert "...89ab (new): group(s) 1, 7: 5 picture(s), 1 left out" in out and "...cdef (kept)" in out
    assert "skipped group(s) 5: not_one_person" in out and "withdrawn ...f00d" in out
    assert "2 person(s), 1 skipped, 1 withdrawn; written" in out


def test_newpeople_confirm_dry_run_and_test_runs_are_passed_on_and_say_nothing_was_written(tmp_path, monkeypatch, capsys):
    import vbb_reid_server.strangers as sm
    seen = []
    monkeypatch.setattr(sm, "confirm", lambda root, **kw: seen.append(kw) or _confirm_report(written=False))
    main(["newpeople-confirm", "--verify-root", str(tmp_path), "--runs", str(tmp_path), "--emb", str(tmp_path),
          "--facility", "3", "--dry-run", "--test-runs"])
    assert seen[0]["dry_run"] is True and seen[0]["test_runs"] is True
    assert "nothing written (dry run)" in capsys.readouterr().out


def test_newpeople_confirm_a_value_error_is_a_one_line_exit_not_a_traceback(tmp_path, monkeypatch):
    import vbb_reid_server.strangers as sm

    def refuse(root, **kw):
        raise ValueError("strangers.json is damaged")
    monkeypatch.setattr(sm, "confirm", refuse)
    with pytest.raises(SystemExit) as e:
        main(["newpeople-confirm", "--verify-root", str(tmp_path), "--runs", str(tmp_path), "--emb", str(tmp_path),
              "--facility", "3"])
    assert isinstance(e.value.code, str) and e.value.code.startswith("[newpeople-confirm]")
    assert "strangers.json is damaged" in e.value.code and "\n" not in e.value.code  # a message makes exit code 1


def test_newpeople_report_prints_the_reports_lines_for_the_days_ending_at_the_day(tmp_path, monkeypatch, capsys):
    import vbb_reid_server.strangers as sm
    seen = []
    monkeypatch.setattr(sm, "report", lambda runs, facility, days: seen.append((runs, facility, days)) or ["a", "b"])
    main(["newpeople-report", "--runs", str(tmp_path), "--facility", "3", "--day", "2026-12-10", "--days", "3"])
    assert seen == [(tmp_path, "3", ["2026-12-08", "2026-12-09", "2026-12-10"])]
    assert capsys.readouterr().out.splitlines() == ["[newpeople-report] a", "[newpeople-report] b"]
    main(["newpeople-report", "--runs", str(tmp_path), "--facility", "3", "--day", "2026-12-01..2026-12-10"])
    runs, facility, days = seen[1]
    assert len(days) == 7 and days[-1] == "2026-12-10" and days[0] == "2026-12-04" and days == sorted(days)
    main(["newpeople-report", "--runs", str(tmp_path), "--facility", "3", "--days", "2"])  # --day auto
    assert len(seen[2][2]) == 2 and seen[2][2][0] < seen[2][2][1]


def test_the_parser_knows_the_stranger_commands_and_refuses_fewer_than_one_day_or_night(tmp_path):
    p = build_parser()
    a = p.parse_args(["newpeople-confirm", "--verify-root", "v", "--runs", "r", "--emb", "e", "--facility", "3"])
    assert (a.test_runs, a.dry_run) == (False, False)
    a = p.parse_args(["newpeople-report", "--runs", "r", "--facility", "3"])
    assert (a.day, a.days) == ("auto", 7)
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):
            p.parse_args(["newpeople-report", "--runs", "r", "--facility", "3", "--days", bad])
    for missing in (["--runs", "r", "--emb", "e", "--facility", "3"],
                    ["--verify-root", "v", "--emb", "e", "--facility", "3"]):
        with pytest.raises(SystemExit):
            p.parse_args(["newpeople-confirm", *missing])
