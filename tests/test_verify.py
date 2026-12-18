"""Nightly verification page (0.2.3): references, the nightly draw, the server's guards, scoring; and the
correction list's batch review on the same server (0.2.6, plan decision 37)."""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import FACE_ID, sighting, write_export
from vbb_reid_server.data import Export, Person, load_export
from vbb_reid_server.decide import Thresholds
from vbb_reid_server.metrics import cp_lower
from vbb_reid_server.pipeline import Workspace
from vbb_reid_server.shadow import LABEL_FIELDS, shadow_run
from vbb_reid_server.verify import (IMAGE_PREFIX, KIND_QUOTA, NIGHTS_SHOWN, WRONG_PER_PAGE, Store, _wrong_page_number,
                                    build_night, index_html, make_handler, night_html, page_data, pick_references,
                                    score_night)

URL = IMAGE_PREFIX + "x/{}.jpg"


# --- references ---------------------------------------------------------------------------

def _export():
    days = ["2026-10-20", "2026-10-21"]
    ss = []
    for i in range(8):
        s = sighting(f"a{i}", day=days[i % 2])
        ss.append(replace(s, image_url=URL.format(s.sighting_id)))
    ss.append(replace(sighting("lab_ok", day=days[0], human_state="known", human_pid="pA3"), image_url=URL.format("lab_ok")))
    ss.append(replace(sighting("lab_bad", day=days[0], human_state="known", human_pid="pB3"), image_url=URL.format("lab_bad")))
    ss.append(replace(sighting("lab_str", day=days[0], human_state="stranger"), image_url=URL.format("lab_str")))
    ss.append(sighting("cdn_other", day=days[0]))  # https://cdn.example/...: not an uploaded picture
    ss.append(replace(sighting("two", day=days[0]), image_url=URL.format("two")))
    ss.append(replace(sighting("b0", day=days[1]), image_url=URL.format("b0")))
    people = {p: Person(p, "3") for p in ("pA3", "pB3", "pC3")}
    return Export(root=None, sightings=ss, people=people, facility_tz={"3": "Asia/Shanghai"},
                  facility_org={"3": "brand"}, aliases={"pA3": "H1", "pB3": "H2", "pC3": "H3"},
                  names={"H1": "Name One"})


def _answers(tmp_path, rows, name="a.csv"):
    p = tmp_path / name
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sighting_id", "answer", "note"])
        w.writerows(rows)
    return p


def test_references_keep_only_safe_one_at_a_time_answers(tmp_path):
    ex = _export()
    f1 = _answers(tmp_path, [[f"a{i}", "H1", ""] for i in range(8)] + [
        ["lab_ok", "H1", ""], ["lab_bad", "H1", ""], ["lab_str", "H1", ""], ["cdn_other", "H1", ""],
        ["two", "H1", ""], ["b0", "H2", ""], ["a7", "H1", ""], ["zz", "H9", ""]])
    f2 = tmp_path / "marks.json"
    f2.write_text(json.dumps({"answers": {"a7": "H2", "b0": "H2"}}))  # a7 now has two answers
    refs = pick_references(ex, "3", [f1, f2], one_face=lambda s: s.sighting_id != "two",
                           exclude={"a6"}, per_person=5)
    by = {p["key"]: p for p in refs["people"]}
    h1 = [x["sighting_id"] for x in by["H1"]["photos"]]
    assert set(h1) <= {"a0", "a1", "a2", "a3", "a4", "a5", "lab_ok"} and len(h1) == 5
    assert {x["day"] for x in by["H1"]["photos"]} == {"2026-10-20", "2026-10-21"}  # spread over days
    assert [x["sighting_id"] for x in by["H2"]["photos"]] == ["b0"]
    assert by["H3"]["photos"] == [] and by["H1"]["person_id"] == "pA3" and by["H1"]["name"] == "Name One"
    assert refs["dropped"] == {"answers disagree": 1, "disagrees with its human label": 2, "excluded": 1,
                               "no uploaded picture": 1, "not a roster person": 1, "not exactly one face": 1}


# --- nightly draw -------------------------------------------------------------------------

def _run_files(runs: Path, run_id: str, dry: bool | None, rows: list[dict], finished: float = 1.0):
    runs.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "finished_at": finished}
    if dry is not None:
        meta["dry_run"] = dry
    (runs / f"run_3_2026-11-06_{run_id[:8]}.json").write_text(json.dumps(meta))
    with (runs / f"labels_3_2026-11-06_{run_id[:8]}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LABEL_FIELDS})


def _row(sid, state="known", relation="promote", via="face", human=0, pid="pA3"):
    return {"sighting_id": sid, "state": state, "relation": relation, "via": via, "human_labeled": human,
            "person_id": pid, "face_sim": "0.5", "body_sim": "", "image_url": URL.format(sid)}


def _refs(tmp_path):
    p = tmp_path / "refs.json"
    p.write_text(json.dumps({"built_at": 1, "people": [
        {"person_id": "pA3", "key": "H1", "name": "", "photos": [{"sighting_id": "r1", "day": "d", "url": URL.format("r1")}]},
        {"person_id": "pB3", "key": "H2", "name": "", "photos": []}]}))
    return p


def test_the_draw_takes_only_known_names_from_the_real_run_and_never_redraws(tmp_path):
    runs = tmp_path / "runs"
    real = [_row(f"p{i}") for i in range(30)] + [
        _row("agree", relation="agree"), _row("flag", state="flag", relation="relabel"),
        _row("human", human=1), _row("body1", via="body")]
    _run_files(runs, "a" * 32, False, real, finished=2.0)
    _run_files(runs, "b" * 32, True, [_row(f"dry{i}") for i in range(30)], finished=3.0)  # newer, but dry
    _run_files(runs, "c" * 32, None, [_row(f"old{i}") for i in range(30)], finished=4.0)  # no marker: skipped
    out = tmp_path / "verify"
    f = build_night(runs, _refs(tmp_path), out, "3", "2026-11-06", n=20, log=lambda *_: None)
    data = json.loads(f.read_text())
    sids = [it["sighting_id"] for it in data["items"]]
    # pools: 31 new names (p0-p29, body1) and 1 agreed name; "flag" (not known) and "human" (a human label) are in none
    assert data["run_id"] == "a" * 32 and data["pool"] == 32 and len(sids) == 20 == len(set(sids))
    assert set(sids) <= {f"p{i}" for i in range(30)} | {"body1", "agree"} and "agree" in sids
    assert data["pool_by_via"] == {"body": 1, "face": 30}  # the new names only
    assert "disagreements" not in data and {it["kind"] for it in data["items"]} == {"fill", "agree"}
    assert not os.access(f, os.W_OK)
    before = f.read_bytes()
    build_night(runs, _refs(tmp_path), out, "3", "2026-11-06", n=5, log=lambda *_: None)
    assert f.read_bytes() == before  # drawn once; a second call changes nothing
    again = build_night(runs, _refs(tmp_path), tmp_path / "v2", "3", "2026-11-06", n=20, log=lambda *_: None)
    assert [it["sighting_id"] for it in json.loads(again.read_text())["items"]] == sids  # seeded by the run id


def test_no_real_run_means_no_draw(tmp_path):
    runs = tmp_path / "runs"
    _run_files(runs, "b" * 32, True, [_row("x")])
    assert build_night(runs, _refs(tmp_path), tmp_path / "v", "3", "2026-11-06", log=lambda *_: None) is None


def test_production_run_files_carry_the_picture_and_the_dry_run_marker(tmp_path):
    exp = tmp_path / "export"
    write_export(exp, [{"sighting_id": "s1", "facility_id": "3", "capture_ts": 1_792_000_000_000}],
                 [("pA", "3", "visitor")], facilities=(("3", "2"),))
    ws = Workspace(load_export(exp), tmp_path / "emb", FACE_ID, None)
    run = shadow_run(ws, "3", "2026-10-20", Thresholds(min_refs=1, body_enabled=False), tmp_path / "out",
                     extra={"dry_run": False}, log=lambda *_: None)
    assert run["dry_run"] is False
    assert json.loads(next((tmp_path / "out").glob("run_*.json")).read_text())["dry_run"] is False
    with next((tmp_path / "out").glob("labels_*.csv")).open(encoding="utf-8") as fh:
        assert next(csv.reader(fh))[-5:] == ["image_url", "human_state", "human_person_id", "label_check", "human_reviewed"]


# --- page and server ----------------------------------------------------------------------

def _night(tmp_path):
    runs = tmp_path / "runs"
    _run_files(runs, "a" * 32, False, [_row("p0", pid="pA3"), _row("p1", pid="pB3", via="body"), _row("p2", pid="pA3")])
    root = tmp_path / "verify"
    build_night(runs, _refs(tmp_path), root, "3", "2026-11-06", n=3, log=lambda *_: None)
    return root, "3_2026-11-06"


def test_the_reviewers_page_carries_no_machine_output_and_no_links(tmp_path):
    root, night = _night(tmp_path)
    fz = Store(root).frozen(night)
    page = night_html(night, page_data(fz))
    for leak in ("pA3", "pB3", "promote", '"via"', "body_sim", "face_sim", "0.5", IMAGE_PREFIX, "p0", "p1"):
        assert leak not in page, leak


@pytest.fixture
def server(tmp_path):
    root, night = _night(tmp_path)
    fetched = []
    store = Store(root, fetch=lambda url: fetched.append(url) or b"JPEG")
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", night, root, fetched
    httpd.shutdown()


def _req(url, data=None, headers=None, method=None):
    r = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(base, night, body, headers=None):
    h = {"Content-Type": "application/json", "X-Review": "1"} if headers is None else headers
    return _req(f"{base}/n/{night}/marks", json.dumps(body).encode(), h, "POST")


def test_server_saves_only_valid_answers_from_its_own_page(server):
    base, night, root, _ = server
    assert _post(base, night, {"answers": {"0": "H1"}}, headers={"Content-Type": "application/json"})[0] == 403
    assert _post(base, night, {"answers": {"0": "H9"}})[0] == 400
    assert _post(base, night, {"answers": {"7": "H1"}})[0] == 400
    assert _post(base, night, {"answers": {"0": "H1"}}, headers={"Content-Type": "application/json", "X-Review": "1",
                                                                  "Host": "evil.example"})[0] == 403
    assert not (root / night / "marks.json").exists()
    code, body = _post(base, night, {"answers": {"0": "H1", "1": "other", "2": "cant_tell"}, "seen": [0, 1, 2, 9],
                                     "reviewer": "me"})
    assert code == 200
    saved = json.loads((root / night / "marks.json").read_text())
    assert saved["answers"] == {"0": "H1", "1": "other", "2": "cant_tell"} and saved["seen"] == [0, 1, 2]
    assert len((root / night / "marks.log").read_text().splitlines()) == 1


def test_pictures_come_only_from_the_frozen_links(server):
    base, night, root, fetched = server
    assert _req(f"{base}/img/{night}/0") == (200, b"JPEG")
    assert _req(f"{base}/ref/{night}/0/0") == (200, b"JPEG")
    assert _req(f"{base}/img/{night}/3")[0] == 404
    assert _req(f"{base}/ref/{night}/1/0")[0] == 404
    assert _req(f"{base}/img/..%2F..%2Fetc/0")[0] == 404
    assert all(u.startswith(IMAGE_PREFIX) for u in fetched) and len(fetched) == 2


def test_results_show_only_after_done(server):
    base, night, root, _ = server
    items = Store(root).frozen(night)["items"]  # the draw shuffles: find the one pB3 item (wrong for H1) and the pA3 ones
    wrong_i = next(i for i, it in enumerate(items) if it["person_id"] == "pB3")
    right_i, tell_i = [i for i, it in enumerate(items) if it["person_id"] == "pA3"]
    answers = {str(right_i): "H1", str(wrong_i): "H1", str(tell_i): "cant_tell"}
    _post(base, night, {"answers": answers})
    page = _req(f"{base}/")[1].decode()
    assert "shown when done" in page and "<p class=muted>no finished nights yet</p>" in page and "% right" not in page
    _post(base, night, {"answers": answers, "submitted": True})
    page = _req(f"{base}/")[1].decode()
    assert "1 right" in page and "1 wrong" in page and "1 can't tell" in page
    assert "<span class=ok>1 right</span> · <span class=bad>1 wrong</span> · 50.0% right · at least " in page
    assert "no finished nights yet</p>" not in page


def test_scoring():
    fz = {"people": [{"key": "H1", "person_id": "pA3"}, {"key": "H2", "person_id": "pB3"}],
          "items": [{"person_id": "pA3", "via": "face", "face_sim": "", "body_sim": ""},
                    {"person_id": "pA3", "via": "body", "face_sim": "", "body_sim": ""},
                    {"person_id": "pB3", "via": "body", "face_sim": "", "body_sim": ""},
                    {"person_id": "pB3", "via": "face", "face_sim": "", "body_sim": ""}]}
    sc = score_night(fz, {"answers": {"0": "H1", "1": "other", "2": "cant_tell"}})
    assert (sc["right"], sc["wrong"], sc["cant_tell"], sc["unanswered"]) == (1, 1, 1, 1)
    assert sc["per_via"] == {"face": [1, 0], "body": [0, 1]} and sc["wrong_items"][0]["i"] == 1
    # a disagreement item an older worker could add (0.2.4-0.2.5, --n-check) is never scored as the sample
    fz["items"].append({"kind": "check", "person_id": "pA3", "via": "face", "face_sim": "", "body_sim": ""})
    sc = score_night(fz, {"answers": {"0": "H1", "1": "other", "2": "cant_tell", "4": "H2"}})
    assert (sc["right"], sc["wrong"], sc["cant_tell"], sc["unanswered"]) == (1, 1, 1, 1)


def test_a_link_off_the_picture_site_is_never_fetched(tmp_path):
    root, night = _night(tmp_path)
    f = root / night / "frozen.json"
    data = json.loads(f.read_text())
    data["people"][0]["photos"][0]["url"] = "http://169.254.169.254/latest/meta-data"  # a hand-edited refs.json
    os.chmod(f, 0o644)
    f.write_text(json.dumps(data))
    fetched = []
    assert Store(root, fetch=lambda u: fetched.append(u) or b"x").image(night, "ref", 0, 0) is None
    assert fetched == []


def test_pages_refuse_a_foreign_host_name(server):
    base, night, _, fetched = server  # a DNS-rebinding page would arrive with its own Host
    for path in ("/", f"/n/{night}", f"/n/{night}/marks", f"/img/{night}/0"):
        assert _req(base + path, headers={"Host": "evil.example"})[0] == 403, path
    assert fetched == []


def test_people_without_reference_pictures_are_not_offered(tmp_path):
    root, night = _night(tmp_path)  # H2 has no reference pictures in _refs
    data = page_data(Store(root).frozen(night))
    assert [p["key"] for p in data["people"]] == ["H1"]


def test_a_hidden_person_does_not_shift_the_others_reference_pictures(server):
    base, night, root, fetched = server
    f = root / night / "frozen.json"
    data = json.loads(f.read_text())
    data["people"].insert(0, {"person_id": "p0", "key": "H0", "name": "", "photos": []})  # empty, first
    os.chmod(f, 0o644)
    f.write_text(json.dumps(data))
    pd = page_data(Store(root).frozen(night))
    assert [(p["key"], p["ref"]) for p in pd["people"]] == [("H1", 1)]
    assert _req(f"{base}/ref/{night}/1/0") == (200, b"JPEG") and fetched == [URL.format("r1")]


# --- the correction list's batch review --------------------------------------------------

def _listed(root):
    """c1, c2: open, the machine says H1 (pA3); c3: open, H2's; c4: closed; h1: waiting for its check page."""
    from vbb_reid_server.corrections import list_path
    item = {"facility_id": "3", "day": "2026-11-06", "relation": "promote", "via": "face", "board": "uncertain",
            "staff": None, "against": ["board"], "run_id": "a" * 32, "added_at": 1, "status": "open"}
    items = {sid: item | {"sighting_id": sid, "url": URL.format(sid), "machine": pid}
             for sid, pid in (("c1", "pA3"), ("c2", "pA3"), ("c3", "pB3"), ("c4", "pA3"))}
    items["c4"] |= {"status": "closed", "closed_reason": "reviewed"}
    list_path(root).parent.mkdir(parents=True, exist_ok=True)
    list_path(root).write_text(json.dumps({"items": items, "held": {
        "h1": item | {"sighting_id": "h1", "url": URL.format("h1"), "machine": "pA3"}}}))
    (root / "refs.json").write_text(json.dumps({"built_at": 1, "people": [
        {"person_id": "pA3", "key": "H1", "name": "", "photos": [{"sighting_id": "r1", "day": "d", "url": URL.format("r1")}]},
        {"person_id": "pB3", "key": "H2", "name": "", "photos": []}]}))


@pytest.fixture
def list_server(tmp_path):
    root, _ = _night(tmp_path)
    _listed(root)
    fetched = []
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root, fetch=lambda url: fetched.append(url) or b"JPEG")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", root, fetched
    httpd.shutdown()


REVIEW = {"Content-Type": "application/json", "X-Review": "1"}


def test_the_list_page_shows_each_person_with_pictures_left_and_no_links(list_server):
    base, root, _ = list_server
    page = _req(f"{base}/fix")[1].decode()
    assert "/fix/p/pA3" in page and "/fix/p/pB3" in page and IMAGE_PREFIX not in page
    batch = _req(f"{base}/fix/p/pA3")[1].decode()
    assert '"c1"' in batch and '"c2"' in batch  # this person's open pictures, by id only
    for leak in ('"c3"', '"c4"', '"h1"', IMAGE_PREFIX, "promote", "uncertain", "face_sim"):
        assert leak not in batch, leak
    assert _req(f"{base}/fix/p/..%2Fx")[0] == 404


def test_a_batch_saves_only_from_its_own_page(list_server):
    from vbb_reid_server.corrections import answers_path
    base, root, _ = list_server
    body = json.dumps({"seen": ["c1"], "marks": {}}).encode()
    assert _req(f"{base}/fix/p/pA3", body, {"Content-Type": "application/json"}, "POST")[0] == 403
    assert _req(f"{base}/fix/p/pA3", body, REVIEW | {"Host": "evil.example"}, "POST")[0] == 403
    assert _req(f"{base}/fix/p/pA3", json.dumps({"seen": ["c3"]}).encode(), REVIEW, "POST")[0] == 400  # H2's
    assert _req(f"{base}/fix/p/pA3", json.dumps({"seen": ["h1"]}).encode(), REVIEW, "POST")[0] == 400  # held
    assert not answers_path(root).exists()
    code, out = _req(f"{base}/fix/p/pA3", body, REVIEW, "POST")
    assert code == 200 and json.loads(out)["right"] == 1
    assert '"c1"' not in _req(f"{base}/fix/p/pA3")[1].decode()  # answered: never shown again


def test_list_pictures_come_only_from_open_list_items(list_server):
    base, root, fetched = list_server
    assert _req(f"{base}/fiximg/c1") == (200, b"JPEG")
    for sid in ("c4", "h1", "zz"):  # closed, waiting for the check page, not on the list
        assert _req(f"{base}/fiximg/{sid}")[0] == 404, sid
    assert _req(f"{base}/fixref/0/0") == (200, b"JPEG")
    assert _req(f"{base}/fixref/1/0")[0] == 404
    assert fetched == [URL.format("c1"), URL.format("r1")]
    for path in ("/fix", "/fix/p/pA3", "/fiximg/c1", "/fixref/0/0"):
        assert _req(base + path, headers={"Host": "evil.example"})[0] == 403, path


def test_the_check_page_links_the_list_and_has_no_disagreement_section(list_server):
    base, _, _ = list_server
    page = _req(f"{base}/")[1].decode()
    assert "Disagreements decided" not in page and "href='/fix'" in page


def test_a_page_on_an_office_address_answers_to_that_address_and_loopback_only(tmp_path):
    root, night = _night(tmp_path)  # owner 2026-11-23: colleagues open the page at the box's office address
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root, fetch=lambda u: b"JPEG"),
                                                               bind="192.168.0.107"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        office = {"Host": f"192.168.0.107:{httpd.server_address[1]}"}
        assert _req(base + "/", headers=office)[0] == 200
        assert _req(base + "/", headers={"Host": "localhost"})[0] == 200  # a tunnel to that address still works
        assert _post(base, night, {"answers": {"0": "H1"}},
                     headers={"Content-Type": "application/json", "X-Review": "1"} | office)[0] == 200
        for host in ("evil.example", "192.168.0.108", "192.168.0.1070"):  # DNS rebinding, or another machine
            assert _req(base + "/", headers={"Host": host})[0] == 403, host
            assert _post(base, night, {"answers": {"0": "H1"}},
                         headers={"Content-Type": "application/json", "X-Review": "1", "Host": host})[0] == 403, host
    finally:
        httpd.shutdown()


def test_a_page_on_loopback_still_refuses_the_office_address(server):
    base, night, _, _ = server  # the default stays loopback-only: nothing opens unless asked for
    assert _req(base + "/", headers={"Host": "192.168.0.107"})[0] == 403


def test_a_page_never_listens_on_every_address(tmp_path):
    root, _ = _night(tmp_path)  # the box's VPN and VM links would see it: name the one office address
    for bind in ("0.0.0.0", "", "::"):
        with pytest.raises(ValueError, match="one address"):
            make_handler(Store(root), bind=bind)


def test_verify_serve_passes_the_bind_address(tmp_path, monkeypatch):
    import vbb_reid_server.verify as V
    from vbb_reid_server.cli import main
    calls = []
    monkeypatch.setattr(V, "serve", lambda root, port, **k: calls.append((root, port, k)))
    main(["verify-serve", "--root", str(tmp_path), "--port", "8771", "--bind", "192.168.0.107"])
    main(["verify-serve", "--root", str(tmp_path)])
    assert calls == [(tmp_path, 8771, {"bind": "192.168.0.107"}), (tmp_path, 8770, {"bind": "127.0.0.1"})]


# --- the list page's layout (owner 2026-12-17): to-do cards, one results line, older nights folded, wrong names paged ---

def _listed_night(root, night, answers, done=True):
    """A night drawn from made-up ids: one picture per answer, each one the machine's pA ('H1'), so the answer "H1" is
    right, "H2" is wrong and "cant_tell" is neither. ``done=False`` leaves it unsubmitted."""
    d = Path(root) / night
    d.mkdir(parents=True)
    items = [{"sighting_id": f"{night}-{i}", "url": URL.format(f"{night}-{i}"), "person_id": "pA", "via": "face",
              "face_sim": "0.9", "body_sim": ""} for i in range(len(answers))]
    people = [{"person_id": "pA", "key": "H1", "name": "", "photos": []}, {"person_id": "pB", "key": "H2", "name": "", "photos": []}]
    (d / "frozen.json").write_text(json.dumps({"facility_id": "3", "day": night.split("_", 1)[1], "pool": len(items),
                                               "items": items, "people": people}))
    (d / "marks.json").write_text(json.dumps({"answers": {str(i): a for i, a in enumerate(answers)}, "submitted": done,
                                              "reviewer": ""}))


def _served_list(root):
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _wrong_pictures(page):
    """The (night, picture number) of each wrong-name row on the page, in the order shown."""
    return [(n, int(i)) for n, i in re.findall(r"<img class=zoomable[^>]* src='/img/([^/]+)/(\d+)'", page)]


@pytest.fixture
def wrong_45(tmp_path):
    """45 wrong names over two finished nights: 25 on the newer night, 20 on the older one."""
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-05", ["H2"] * 20)
    _listed_night(root, "3_2026-11-06", ["H2"] * 25)
    httpd, base = _served_list(root)
    yield root, base
    httpd.shutdown()


def _all_wrong_in_order():
    return [("3_2026-11-06", i) for i in range(25)] + [("3_2026-11-05", i) for i in range(20)]


def test_45_wrong_names_page_1_has_20_rows_the_newest_first_and_no_newer_link(wrong_45):
    root, _ = wrong_45
    page = index_html(Store(root))
    assert _wrong_pictures(page) == _all_wrong_in_order()[:20]
    assert "← newer" not in page and "older →" in page and "href='/?wrong=2#wrong'" in page
    assert page.count("page 1 of 3") == 2  # a pager above the table and one below


def test_45_wrong_names_page_3_has_the_last_5_rows_and_no_older_link(wrong_45):
    root, _ = wrong_45
    page = index_html(Store(root), wrong_page=3)
    assert _wrong_pictures(page) == _all_wrong_in_order()[40:]
    assert "older →" not in page and "← newer" in page and "href='/?wrong=2#wrong'" in page
    assert page.count("page 3 of 3") == 2


def test_45_wrong_names_page_2_has_rows_21_to_40_in_the_order_of_the_list(wrong_45):
    root, base = wrong_45
    for page in (index_html(Store(root), wrong_page=2), _req(f"{base}/?wrong=2")[1].decode()):
        assert _wrong_pictures(page) == _all_wrong_in_order()[20:40]
        assert "href='/?wrong=1#wrong'" in page and "href='/?wrong=3#wrong'" in page


@pytest.mark.parametrize("query,page_no", [("wrong=abc", 1), ("wrong=0", 1), ("wrong=-3", 1), ("wrong=", 1), ("wrong=1_0", 1),
                                           ("wrong=%2B2", 1), ("wrong=2.0", 1), ("wrong=99", 3), ("wrong=" + "9" * 5000, 3),
                                           ("wrong=2&wrong=3", 2), ("x=1&wrong=3&y=2", 3), ("x=1", 1)])
def test_the_wrong_query_picks_the_page_and_anything_that_is_not_a_page_number_gives_page_1(wrong_45, query, page_no):
    _, base = wrong_45
    code, body = _req(f"{base}/?{query}")
    page = body.decode()
    assert code == 200 and page.count(f"page {page_no} of 3") == 2
    assert _wrong_pictures(page) == _all_wrong_in_order()[(page_no - 1) * 20:page_no * 20]


@pytest.mark.parametrize("text,number", [("", 1), ("abc", 1), ("0", 1), ("-3", 1), ("-0", 1), ("1_0", 1), (" 2", 1), ("２", 1),
                                         ("2", 2), ("007", 7), ("0" * 5000 + "5", 5), ("9" * 5000, 10 ** 12 - 1)])
def test_the_wrong_page_number_is_plain_digits_or_1(text, number):
    assert _wrong_page_number(text) == number


def test_the_wrong_names_heading_shows_the_total_of_all_pages(wrong_45):
    root, _ = wrong_45
    for k in (1, 2, 3):
        assert "<h3 id=wrong>Wrong names (45)</h3>" in index_html(Store(root), wrong_page=k)


def test_wrong_names_that_fit_on_one_page_have_no_pager_and_one_more_makes_a_second_page(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["H2"] * WRONG_PER_PAGE)
    page = index_html(Store(root), wrong_page=7)  # a page number past the end of a one-page list is page 1
    assert len(_wrong_pictures(page)) == WRONG_PER_PAGE and "<h3 id=wrong>Wrong names (20)</h3>" in page
    tail = page.split("<h3 id=wrong>")[1]
    assert "newer" not in tail and "older" not in tail and " of " not in tail
    root2 = tmp_path / "verify2"
    _listed_night(root2, "3_2026-11-06", ["H2"] * (WRONG_PER_PAGE + 1))
    page = index_html(Store(root2))
    assert len(_wrong_pictures(page)) == WRONG_PER_PAGE and page.count("page 1 of 2") == 2


def test_no_wrong_names_shows_the_none_row_and_no_pager(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["H1", "cant_tell"])
    page = index_html(Store(root))
    assert "<h3 id=wrong>Wrong names (0)</h3>" in page and "<tr><td class=muted>none</td></tr>" in page
    tail = page.split("<h3 id=wrong>")[1]
    assert _wrong_pictures(page) == [] and "page 1 of" not in tail and "newer" not in tail and "older" not in tail


def test_a_wrong_name_row_links_its_day_to_the_night_and_loads_its_picture_lazily(wrong_45):
    root, _ = wrong_45
    page = index_html(Store(root))
    assert "<td><a href='/n/3_2026-11-06'>2026-11-06</a></td><td><img class=zoomable loading=lazy alt='2026-11-06' " \
           "src='/img/3_2026-11-06/0' " in page


def test_every_picture_of_the_list_page_but_the_enlarged_view_loads_lazily(wrong_45):
    root, _ = wrong_45
    imgs = [t for t in re.findall(r"<img [^>]*>", index_html(Store(root))) if 'id="zimg"' not in t]
    assert len(imgs) == WRONG_PER_PAGE and all("loading=lazy" in t for t in imgs)


def test_16_nights_show_14_in_the_main_table_and_the_2_oldest_under_older_nights(tmp_path):
    root = tmp_path / "verify"
    for d in range(1, 17):
        _listed_night(root, f"3_2026-11-{d:02d}", ["H1"], done=False)
    assert NIGHTS_SHOWN == 14
    page = index_html(Store(root))
    main, rest = page.split("<details><summary>2 older night(s)</summary>")
    main = main.split("<h3>Nights</h3>")[1]
    older = rest.split("</details>")[0]
    row = r"<tr><td><a href='/n/3_2026-11-(\d\d)'>"
    assert re.findall(row, main) == [f"{d:02d}" for d in range(16, 2, -1)]  # 16 .. 03, newest first
    assert re.findall(row, older) == ["02", "01"] and "<th>night</th>" in older and "<th>reviewer</th>" in older


def test_14_nights_or_fewer_have_no_older_nights_fold(tmp_path):
    root = tmp_path / "verify"
    for d in range(1, 15):
        _listed_night(root, f"3_2026-11-{d:02d}", ["H1"], done=False)
    page = index_html(Store(root))
    assert "older night(s)" not in page and len(re.findall(r"<tr><td><a href='/n/3_2026-11-", page)) == 14


def test_the_nights_card_counts_the_unfinished_nights_and_links_the_newest_of_them(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["H1"])
    _listed_night(root, "3_2026-11-05", ["H1"], done=False)
    _listed_night(root, "3_2026-11-04", ["H1"], done=False)
    _listed_night(root, "3_2026-11-03", ["H1"])
    page = index_html(Store(root))
    assert "<a class=card href='/n/3_2026-11-05'><b class=num>2</b> night(s) to check</a>" in page
    assert "nights to check: all done" not in page


def test_the_nights_card_says_all_done_without_a_link_when_every_night_is_submitted(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["H1"])
    _listed_night(root, "3_2026-11-05", ["H1"])
    page = index_html(Store(root))
    assert "<div class=card><b class=num>0</b> nights to check: all done</div>" in page
    assert "<a class=card href='/n/" not in page


def test_with_no_nights_there_is_no_nights_card_but_the_correction_list_card_stays(tmp_path):
    (tmp_path / "verify").mkdir()
    page = index_html(Store(tmp_path / "verify"))
    assert "night(s) to check" not in page and "nights to check" not in page and "<a class=card href='/fix'><b class=num>0</b> picture(s) to review</a>" in page


def test_the_results_line_adds_up_right_and_wrong_over_every_finished_night(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-04", ["H1", "H1", "H1", "H2"])  # 3 right 1 wrong
    _listed_night(root, "3_2026-11-05", ["H1", "H2", "H2", "cant_tell"])  # 1 right 2 wrong, 1 can't tell
    _listed_night(root, "3_2026-11-06", ["H1", "H1", "H1", "H1"], done=False)  # not finished: not counted
    page = index_html(Store(root))
    assert (f"<p>New names: <span class=ok>4 right</span> · <span class=bad>3 wrong</span> · {4 / 7:.1%} right · "
            f"at least {cp_lower(4, 7):.1%}</p>") in page


def test_the_results_line_with_only_cant_tell_answers_has_no_percentages(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["cant_tell"])
    page = index_html(Store(root))
    assert "<p>New names: <span class=ok>0 right</span> · <span class=bad>0 wrong</span></p>" in page
    assert "no finished nights yet</p>" not in page


def test_the_list_page_keeps_its_parts_in_order_and_the_footnote_moves_into_how_it_works(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["H1", "H2"])
    page = index_html(Store(root))
    marks = ["<h2>Nightly name check</h2>", "<summary>How it works</summary>", '"At least" is the one-sided 97.5 %',
             "</details>", "<h3>To do</h3>", "<h3>Results</h3>", "<summary>By how the name was made, and by person</summary>",
             "<h4>All finished nights, by how the name was made</h4>", "<h4>By the person the machine named</h4>",
             "<h3>Nights</h3>", "<h3 id=wrong>Wrong names (1)</h3>"]
    at = [page.index(m) for m in marks]
    assert at == sorted(at)
    assert page.count('"At least" is the one-sided') == 1  # the footnote left the bottom


# --- every kind of machine decision (owner 2026-12-18, #205) -------------------------------

RUN_ID = "a" * 32
SA, SB, SC = ("m_" + c * 12 for c in "abc")  # made-up confirmed-stranger ids
NIGHT_DAY = "2026-11-06"


def _write_night_file(runs, *, rows=(), unknown=(), status="ok", raw=None):
    """The run's ``newpeople_<facility>_<day>_<run>.json`` (the interface to the run): ``raw`` writes that text instead."""
    runs.mkdir(parents=True, exist_ok=True)
    f = runs / f"newpeople_3_{NIGHT_DAY}_{RUN_ID[:8]}.json"
    f.write_text(raw if raw is not None else json.dumps(
        {"run_id": RUN_ID, "day": NIGHT_DAY, "status": status, "rows": list(rows), "unknown": list(unknown),
         "summary": {}}))


def _unknown_call(sid, board_state="stranger", url=None):
    return {"sighting_id": sid, "board_state": board_state, "best": 0.31234, "gate": 0.40123,
            "url": URL.format(sid) if url is None else url}


def _stranger_row(sid, person_id=SA, score=0.71234):
    return {"sighting_id": sid, "person_id": person_id, "score": score, "url": URL.format(sid)}


def _write_registry(root, people, facility="3"):
    """``people``: (tag, status, seed sighting ids); a registry exactly as strangers.load reads it."""
    from vbb_reid_server import strangers
    reg = {"version": 1, "facility_id": facility, "face_model_id": "fm", "dim": 4, "strangers": [
        {"id": "m_" + tag * 12, "created_at": 100, "status": status, "retired_at": None, "named_as": None,
         "sources": [{"built_at": 1000, "groups": [0], "vectors": strangers._encode([[1, 0, 0, 0]] * len(seeds)),
                      "seeds": [{"sighting_id": sid, "day": "2026-11-05"} for sid in seeds]}]}
        for tag, status, seeds in people]}
    (root / "newpeople").mkdir(parents=True, exist_ok=True)
    (root / "newpeople" / "strangers.json").write_text(json.dumps(reg))


def _write_preview(root, pictures, name="preview.json"):
    """``pictures``: (sighting id, link, day) in one group, as the new-people preview writes them."""
    (root / "newpeople").mkdir(parents=True, exist_ok=True)
    (root / "newpeople" / name).write_text(json.dumps({"built_at": 1, "groups": [{"pictures": [
        {"sighting_id": sid, "day": day, "url": url, "seed": True} for sid, url, day in pictures]}]}))


def _decision_night(tmp_path, *, fills=10, corrections=5, agrees=5, unknown=5, stranger=5, n=20, name="v",
                    night_file=True, registry=True, log=None):
    """A night with ``fills`` new names, ``corrections``, ``agrees``, and (in the night file) ``unknown`` calls and
    ``stranger`` rows of one registered stranger SA whose two seed pictures are in the preview. -> (root, frozen dict)."""
    runs, root = tmp_path / "runs", tmp_path / name
    rows = ([_row(f"pic-fill-{i}") for i in range(fills)]
            + [_row(f"pic-corr-{i}", relation="relabel") for i in range(corrections)]
            + [_row(f"pic-agree-{i}", relation="agree") for i in range(agrees)])
    _run_files(runs, RUN_ID, False, rows)
    if night_file:
        _write_night_file(runs, rows=[_stranger_row(f"pic-str-{i}") for i in range(stranger)],
                          unknown=[_unknown_call(f"pic-unk-{i}") for i in range(unknown)])
    if registry:
        _write_registry(root, [("a", "active", ["s1", "s2"])])
        _write_preview(root, [("s1", URL.format("s1"), "2026-11-04"), ("s2", URL.format("s2"), "2026-11-05")])
    f = build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, n=n, log=log or (lambda *_: None))
    return root, json.loads(f.read_text())


def _item_kinds(data):
    return Counter(it["kind"] for it in data["items"])


def test_the_draw_takes_the_quota_of_each_kind_and_new_names_fill_the_rest(tmp_path):
    assert KIND_QUOTA == {"correction": 3, "agree": 3, "unknown": 3, "stranger": 3}
    _, data = _decision_night(tmp_path)
    assert _item_kinds(data) == {"correction": 3, "agree": 3, "unknown": 3, "stranger": 3, "fill": 8}
    assert data["pool_by_kind"] == {"fill": 10, "correction": 5, "agree": 5, "unknown": 5, "stranger": 5}
    assert data["pool"] == 30 and data["quota"] == {**KIND_QUOTA, "fill": 8}
    sids = [it["sighting_id"] for it in data["items"]]
    assert len(sids) == len(set(sids))


def test_a_night_with_few_new_names_simply_has_fewer_items(tmp_path):
    _, data = _decision_night(tmp_path, fills=2)
    assert _item_kinds(data) == {"correction": 3, "agree": 3, "unknown": 3, "stranger": 3, "fill": 2} and len(data["items"]) == 14


def test_a_kind_with_too_few_pictures_gives_what_it_has_and_new_names_take_its_place(tmp_path):
    _, data = _decision_night(tmp_path, fills=30, corrections=1, agrees=0, unknown=0, stranger=0)
    assert _item_kinds(data) == {"correction": 1, "fill": 19}


def test_the_draw_never_gives_more_than_n_items(tmp_path):
    _, data = _decision_night(tmp_path, n=5)
    assert len(data["items"]) == 5 and _item_kinds(data) == {"correction": 3, "agree": 2}


def test_a_night_with_no_night_file_draws_only_the_kinds_of_the_labels_file(tmp_path):
    lines = []
    _, data = _decision_night(tmp_path, night_file=False, log=lines.append)
    assert set(_item_kinds(data)) == {"correction", "agree", "fill"} and data["pool_by_kind"]["unknown"] == 0
    assert data["pool_by_kind"]["stranger"] == 0
    assert sum("no newpeople file" in x for x in lines) == 1


@pytest.mark.parametrize("raw,says", [("{not json", "cannot be read"), ("[1, 2]", "not an object"),
                                      (json.dumps({"status": "error", "rows": [_stranger_row("t0")],
                                                   "unknown": [_unknown_call("u0")]}), "status error")])
def test_a_night_file_that_is_damaged_or_marks_an_error_gives_no_unknown_and_no_stranger_items(tmp_path, raw, says):
    runs, root, lines = tmp_path / "runs", tmp_path / "v", []
    _run_files(runs, RUN_ID, False, [_row(f"f{i}") for i in range(5)])
    _write_night_file(runs, raw=raw)
    _write_registry(root, [("a", "active", ["s1"])])
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04")])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lines.append).read_text())
    assert _item_kinds(data) == {"fill": 5} and sum(says in x for x in lines) == 1


def test_a_night_file_written_before_unknown_calls_existed_draws_no_unknown_or_stranger_items(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row(f"f{i}") for i in range(5)])
    _write_night_file(runs, raw=json.dumps({"run_id": RUN_ID, "day": NIGHT_DAY, "status": "ok", "summary": {},
                                            "rows": [{"sighting_id": "t0", "person_id": SA, "score": 0.7}]}))  # no url
    _write_registry(root, [("a", "active", ["s1"])])
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04")])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lambda *_: None).read_text())
    assert _item_kinds(data) == {"fill": 5} and data["pool_by_kind"]["unknown"] == 0 == data["pool_by_kind"]["stranger"]


def test_a_damaged_registry_offers_no_stranger_but_the_draw_goes_on(tmp_path):
    lines = []
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row(f"f{i}") for i in range(5)])
    _write_night_file(runs, rows=[_stranger_row("t0")], unknown=[_unknown_call("u0")])
    (root / "newpeople").mkdir(parents=True)
    (root / "newpeople" / "strangers.json").write_text("{nope")
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lines.append).read_text())
    assert _item_kinds(data) == {"fill": 5, "unknown": 1} and data["strangers"] == []
    assert sum("stranger registry cannot be read" in x for x in lines) == 1


def test_stranger_pictures_come_from_the_current_and_older_previews_in_registry_order(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row("f0")])
    _write_night_file(runs, rows=[_stranger_row("t0")])
    _write_registry(root, [("a", "active", ["s1", "s2", "s3", "s4"])])
    _write_preview(root, [("s2", URL.format("s2"), "2026-11-05")])
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04"), ("s2", URL.format("old2"), "2026-10-01"),
                          ("s3", "http://169.254.169.254/x", "2026-11-03")], name="preview_900.json")  # s3: not our picture site
    (root / "newpeople" / "preview_bad.json").write_text("{nope")  # an older preview that cannot be read: skipped
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lambda *_: None).read_text())
    assert data["strangers"] == [{"key": "stranger-1", "stranger_id": SA, "photos": [
        {"sighting_id": "s1", "url": URL.format("s1"), "day": "2026-11-04"},
        {"sighting_id": "s2", "url": URL.format("s2"), "day": "2026-11-05"}]}]  # s2 from the current preview, s4 nowhere


def test_a_stranger_shows_at_most_eight_pictures(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row("f0")])
    seeds = [f"s{i}" for i in range(12)]
    _write_registry(root, [("a", "active", seeds)])
    _write_preview(root, [(sid, URL.format(sid), "2026-11-05") for sid in seeds])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lambda *_: None).read_text())
    assert [p["sighting_id"] for p in data["strangers"][0]["photos"]] == seeds[:8]


def test_a_stranger_without_pictures_is_not_offered_and_its_items_are_not_drawn(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row("f0")])
    _write_night_file(runs, rows=[_stranger_row("a0", SA), _stranger_row("b0", SB), _stranger_row("c0", SC)])
    # SA has a picture; SB has none in any preview; SC has one but is retired: not an active stranger
    _write_registry(root, [("a", "active", ["s1"]), ("b", "active", ["nowhere"]), ("c", "retired", ["s2"])])
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04"), ("s2", URL.format("s2"), "2026-11-04")])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lambda *_: None).read_text())
    assert [(s["key"], s["stranger_id"]) for s in data["strangers"]] == [("stranger-1", SA)]
    assert [it["sighting_id"] for it in data["items"] if it["kind"] == "stranger"] == ["a0"]
    assert data["pool_by_kind"]["stranger"] == 1


def test_a_registry_of_another_facility_offers_no_stranger(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row("f0")])
    _write_night_file(runs, rows=[_stranger_row("a0")])
    _write_registry(root, [("a", "active", ["s1"])], facility="5")
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04")])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, log=lambda *_: None).read_text())
    assert data["strangers"] == [] and _item_kinds(data) == {"fill": 1}


def test_every_item_has_the_common_keys_and_its_kinds_own(tmp_path):
    _, data = _decision_night(tmp_path)
    common = {"sighting_id", "url", "kind", "person_id", "via", "face_sim", "body_sim"}
    for it in data["items"]:
        assert common <= set(it), it["kind"]
        assert it["url"].startswith(IMAGE_PREFIX)
        if it["kind"] == "unknown":
            assert (it["person_id"], it["via"], it["face_sim"], it["body_sim"]) == (None, "face", None, None)
            assert (it["best"], it["gate"], it["board_state"]) == (0.31234, 0.40123, "stranger")
        elif it["kind"] == "stranger":
            assert (it["person_id"], it["via"], it["face_sim"], it["stranger_key"]) == (SA, "face", 0.71234, "stranger-1")
        else:
            assert it["relation"] == {"fill": "promote", "correction": "relabel", "agree": "agree"}[it["kind"]]
            assert it["person_id"] == "pA3" and it["face_sim"] == "0.5"
    assert set(_item_kinds(data)) == {"fill", "correction", "agree", "unknown", "stranger"}


def test_the_same_night_draws_the_same_items_in_the_same_order_twice(tmp_path):
    _, one = _decision_night(tmp_path, name="v1")
    _, two = _decision_night(tmp_path, name="v2")
    assert [(it["sighting_id"], it["kind"]) for it in one["items"]] == [(it["sighting_id"], it["kind"]) for it in two["items"]]


def test_the_order_of_the_items_is_shuffled_and_not_grouped_by_kind(tmp_path):
    _, data = _decision_night(tmp_path)
    kinds = [it["kind"] for it in data["items"]]
    runs = 1 + sum(a != b for a, b in zip(kinds, kinds[1:]))  # stretches of one kind; grouped by kind would be 5
    assert runs > 5, kinds


# --- scoring each kind -----------------------------------------------------------------------

def _kinded_frozen():
    people = [{"key": "H1", "person_id": "pA3"}, {"key": "H2", "person_id": "pB3"}]
    named = lambda kind, pid: {"kind": kind, "person_id": pid, "via": "face", "face_sim": "0.9", "body_sim": ""}  # noqa: E731
    unknown = {"kind": "unknown", "person_id": None, "via": "face", "face_sim": None, "body_sim": None}
    stranger = {"kind": "stranger", "person_id": SA, "via": "face", "face_sim": 0.7, "body_sim": None,
                "stranger_key": "stranger-1"}
    return {"people": people, "strangers": [{"key": "stranger-1", "stranger_id": SA}],
            "items": [named("fill", "pA3"), named("correction", "pB3"), named("agree", "pA3"), unknown, stranger,
                      unknown, stranger, named("fill", "pA3"), unknown]}


def test_scoring_counts_each_kind_by_its_own_right_answer():
    fz = _kinded_frozen()
    answers = {"0": "H1", "1": "H1", "2": "H1", "3": "other", "4": "stranger-1", "5": "H1", "6": "other",
               "7": "stranger-1", "8": "cant_tell"}
    sc = score_night(fz, {"answers": answers})
    # right: fill 0, agree 2, unknown "other" 3, stranger its own key 4. wrong: a correction answered with another
    # person (1), a person for "nobody we know" (5), "other" for a confirmed stranger (6), a stranger key for a new name (7)
    assert (sc["right"], sc["wrong"], sc["cant_tell"], sc["unanswered"]) == (4, 4, 1, 0)
    assert sc["per_kind"] == {"fill": [1, 1], "correction": [0, 1], "agree": [1, 0], "unknown": [1, 1], "stranger": [1, 1]}
    assert sc["per_via"] == {"face": [2, 2]} and sc["per_person"] == {"pA3": [2, 1], "pB3": [0, 1]}  # named kinds only
    assert [(x["i"], x["kind"], x["machine"], x["answer"]) for x in sc["wrong_items"]] == [
        (1, "correction", "pB3", "H1"), (5, "unknown", None, "H1"), (6, "stranger", SA, "other"), (7, "fill", "pA3", "stranger-1")]


def test_scoring_follows_merges_for_a_named_kind_and_leaves_the_others_alone():
    fz = _kinded_frozen()
    sc = score_night(fz, {"answers": {"1": "H1", "3": "other", "4": "stranger-1"}}, {"pB3": "pA3"})  # pB3 merged into pA3
    assert sc["per_kind"] == {"correction": [1, 0], "unknown": [1, 0], "stranger": [1, 0]} and sc["per_person"] == {"pA3": [1, 0]}


def test_a_stranger_item_answered_with_another_confirmed_stranger_is_wrong():
    fz = _kinded_frozen()
    fz["strangers"].append({"key": "stranger-2", "stranger_id": SB})
    sc = score_night(fz, {"answers": {"4": "stranger-2"}})
    assert sc["per_kind"] == {"stranger": [0, 1]} and sc["wrong_items"][0]["answer"] == "stranger-2"


def test_a_night_file_entry_whose_link_is_not_on_the_picture_site_is_never_drawn(tmp_path):
    runs, root = tmp_path / "runs", tmp_path / "v"
    _run_files(runs, RUN_ID, False, [_row("pic-fill-0")])
    _write_night_file(runs, rows=[_stranger_row("pic-str-0") | {"url": "https://elsewhere.example/a.jpg"}],
                      unknown=[_unknown_call("pic-unk-0", url="https://elsewhere.example/b.jpg"),
                               _unknown_call("pic-unk-1")])
    _write_registry(root, [("a", "active", ["s1"])])
    _write_preview(root, [("s1", URL.format("s1"), "2026-11-04")])
    data = json.loads(build_night(runs, _refs(tmp_path), root, "3", NIGHT_DAY, n=20, log=lambda *_: None).read_text())
    assert sorted(it["sighting_id"] for it in data["items"]) == ["pic-fill-0", "pic-unk-1"]
    assert data["pool_by_kind"]["unknown"] == 1 and data["pool_by_kind"]["stranger"] == 0


def test_a_night_drawn_before_kinds_scores_as_it_did_and_reports_its_items_as_names():
    fz = {"people": [{"key": "H1", "person_id": "pA3"}, {"key": "H2", "person_id": "pB3"}],
          "items": [{"person_id": "pA3", "via": "face", "face_sim": "", "body_sim": ""},
                    {"person_id": "pA3", "via": "body", "face_sim": "", "body_sim": ""},
                    {"person_id": "pB3", "via": "body", "face_sim": "", "body_sim": ""}]}
    sc = score_night(fz, {"answers": {"0": "H1", "1": "other", "2": "cant_tell"}})
    assert (sc["right"], sc["wrong"], sc["cant_tell"], sc["unanswered"]) == (1, 1, 1, 0)
    assert sc["per_via"] == {"face": [1, 0], "body": [0, 1]} and sc["per_kind"] == {"name": [1, 1]}
    assert sc["wrong_items"] == [{"i": 1, "answer": "other", "kind": "name", "machine": "pA3", "via": "body",
                                  "face_sim": "", "body_sim": ""}]


# --- saving answers, pictures and the page ----------------------------------------------------

@pytest.fixture
def decision_server(tmp_path):
    root, _ = _decision_night(tmp_path)
    fetched = []
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(root, fetch=lambda url: fetched.append(url) or b"JPEG")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", f"3_{NIGHT_DAY}", root, fetched
    httpd.shutdown()


def test_saving_accepts_a_confirmed_stranger_key_and_refuses_one_the_night_does_not_offer(decision_server):
    base, night, root, _ = decision_server
    assert _post(base, night, {"answers": {"0": "stranger-1"}})[0] == 200
    assert json.loads((root / night / "marks.json").read_text())["answers"] == {"0": "stranger-1"}
    assert _post(base, night, {"answers": {"1": "stranger-2"}})[0] == 400
    assert json.loads((root / night / "marks.json").read_text())["answers"] == {"0": "stranger-1"}


def test_a_night_without_strangers_refuses_a_stranger_key(server):
    base, night, _, _ = server  # drawn with no registry: frozen.json has no strangers
    assert _post(base, night, {"answers": {"0": "stranger-1"}})[0] == 400


def test_a_confirmed_strangers_picture_is_served_through_the_same_checks_as_a_reference(decision_server):
    base, night, root, fetched = decision_server
    assert _req(f"{base}/sref/{night}/0/0") == (200, b"JPEG") and _req(f"{base}/sref/{night}/0/1") == (200, b"JPEG")
    assert fetched == [URL.format("s1"), URL.format("s2")]
    for bad in ("0/2", "1/0", "0/99", "99/0"):  # no such photo, no such stranger
        assert _req(f"{base}/sref/{night}/{bad}")[0] == 404, bad
    assert _req(f"{base}/sref/{night}/0/0", headers={"Host": "evil.example"})[0] == 403
    assert all(u.startswith(IMAGE_PREFIX) for u in fetched)


def test_a_night_without_strangers_serves_no_stranger_picture(server):
    base, night, _, fetched = server
    assert _req(f"{base}/sref/{night}/0/0")[0] == 404 and fetched == []


def test_a_link_off_the_picture_site_is_never_fetched_for_a_stranger_either(tmp_path):
    root, _ = _decision_night(tmp_path)
    f = root / f"3_{NIGHT_DAY}" / "frozen.json"
    data = json.loads(f.read_text())
    data["strangers"][0]["photos"][0]["url"] = "http://169.254.169.254/latest/meta-data"
    os.chmod(f, 0o644)
    f.write_text(json.dumps(data))
    fetched = []
    assert Store(root, fetch=lambda u: fetched.append(u) or b"x").image(f"3_{NIGHT_DAY}", "sref", 0, 0) is None
    assert fetched == []


def test_the_page_data_lists_the_strangers_by_key_and_label_and_nothing_of_the_machine(decision_server):
    base, night, root, _ = decision_server
    fz = Store(root).frozen(night)
    assert page_data(fz)["strangers"] == [{"key": "stranger-1", "label": "Confirmed stranger 1", "photos": 2, "sref": 0,
                                           "days": ["2026-11-04", "2026-11-05"]}]
    page = _req(f"{base}/n/{night}")[1].decode()
    secrets = [SA, "stranger_id", "stranger_key", '"kind"', '"best"', '"gate"', "board_state", "face_sim", "pA3",
               IMAGE_PREFIX, *[it["sighting_id"] for it in fz["items"]]]
    for leak in secrets:
        assert leak not in page, leak
    assert "Confirmed stranger 1" in page


def test_a_night_without_strangers_has_an_empty_stranger_list_in_its_page_data(server):
    _, night, root, _ = server
    assert page_data(Store(root).frozen(night))["strangers"] == []
    assert page_data({"day": "d", "items": [], "people": []})["strangers"] == []  # a night drawn before strangers


def test_the_other_button_reads_by_whether_the_night_offers_strangers():
    page = night_html("3_2026-11-06", {"day": "d", "n": 1, "people": [], "strangers": []})
    assert 'STR.length ? "o. Someone else (none of these)" : "o. Stranger or someone else"' in page
    assert "const STR = D.strangers || [];" in page  # an older night's data has no strangers: the button keeps its text
    assert 'p.key, label: p.label})).concat(STR.map(s => ({v: s.key, label: s.label})))' in page  # people, then strangers
    assert "entries()[+k - 1]" in page  # keys 1-9 pick over that combined list


# --- the list page -----------------------------------------------------------------------------

def _kinded_night(root, night, answered, done=True):
    """A night of made-up items, one per ``(kind, answer)``: fill/correction/agree are the machine's pA ('H1'), unknown
    is nobody, stranger is the confirmed stranger SA ('stranger-1')."""
    d = Path(root) / night
    d.mkdir(parents=True)
    make = {"unknown": {"person_id": None, "face_sim": None, "body_sim": None},
            "stranger": {"person_id": SA, "face_sim": 0.7, "body_sim": None, "stranger_key": "stranger-1"}}
    items = [{"sighting_id": f"{night}-{i}", "url": URL.format(f"{night}-{i}"), "kind": kind, "via": "face",
              **({"person_id": "pA", "face_sim": "0.9", "body_sim": ""} | make.get(kind, {}))}
             for i, (kind, _) in enumerate(answered)]
    people = [{"person_id": "pA", "key": "H1", "name": "", "photos": []}, {"person_id": "pB", "key": "H2", "name": "", "photos": []}]
    strangers = [{"key": "stranger-1", "stranger_id": SA, "photos": [{"sighting_id": "s1", "url": URL.format("s1"), "day": "d"}]}]
    (d / "frozen.json").write_text(json.dumps({"facility_id": "3", "day": night.split("_", 1)[1], "pool": len(items) + 5,
                                               "items": items, "people": people, "strangers": strangers}))
    (d / "marks.json").write_text(json.dumps({"answers": {str(i): a for i, (_, a) in enumerate(answered)},
                                              "submitted": done, "reviewer": ""}))


def test_the_new_names_line_counts_only_new_names_and_the_nights_table_says_decisions(tmp_path):
    root = tmp_path / "verify"
    _kinded_night(root, "3_2026-11-06", [("fill", "H1"), ("fill", "H1"), ("fill", "H2"), ("correction", "H1"),
                                         ("agree", "H2"), ("unknown", "other"), ("stranger", "other")])
    page = index_html(Store(root))
    assert (f"<p>New names: <span class=ok>2 right</span> · <span class=bad>1 wrong</span> · {2 / 3:.1%} right · "
            f"at least {cp_lower(2, 3):.1%}</p>") in page
    assert "<th>decisions</th>" in page and "<th>new names</th>" not in page
    assert "<td>12</td>" in page  # the night's pool: 7 items and 5 more in the pool


def test_the_kinds_table_has_one_row_per_kind_in_order_and_says_so_when_a_kind_has_no_answers(tmp_path):
    root = tmp_path / "verify"
    _kinded_night(root, "3_2026-11-06", [("fill", "H1"), ("fill", "H2"), ("correction", "H1"), ("correction", "H1"),
                                         ("unknown", "other"), ("unknown", "H1"), ("unknown", "cant_tell"),
                                         ("stranger", "other")])
    page = index_html(Store(root))
    row = lambda label, r, w: (f"<tr><td>{label}</td><td>{r}</td><td>{w}</td><td>{r / (r + w):.1%}</td>"  # noqa: E731
                               f"<td>{cp_lower(r, r + w):.1%}</td></tr>")
    rows = [row("New names (board left them unnamed)", 1, 1), row("Corrections of the board's name", 2, 0),
            "<tr><td>Board names the machine agreed with</td><td colspan=4 class=muted>no answers yet</td></tr>",
            row("Confirmed strangers", 0, 1), row("Nobody we know", 1, 1)]
    assert all(r in page for r in rows)
    at = [page.index(r) for r in rows]
    assert at == sorted(at) and page.index("<h4>By kind of decision</h4>") < at[0]
    assert page.index("<h3>Results</h3>") < page.index("<h4>By kind of decision</h4>") < page.index("<summary>By how")
    assert "<th>kind of decision</th><th>right</th><th>wrong</th><th>share right</th><th>at least (97.5 %)</th>" in page


def test_the_kinds_table_is_there_with_no_answers_before_any_night_is_finished(tmp_path):
    root = tmp_path / "verify"
    _kinded_night(root, "3_2026-11-06", [("fill", "H1")], done=False)
    page = index_html(Store(root))
    assert page.count("colspan=4 class=muted>no answers yet</td>") == 5 and "<p class=muted>no finished nights yet</p>" in page


def test_the_by_person_and_by_how_tables_count_the_named_kinds_only(tmp_path):
    root = tmp_path / "verify"
    _kinded_night(root, "3_2026-11-06", [("fill", "H1"), ("correction", "H1"), ("unknown", "other"), ("stranger", "stranger-1")])
    page = index_html(Store(root))
    via = page.split("<h4>All finished nights, by how the name was made</h4>")[1].split("</table>")[0]
    assert "<tr><td>face</td><td>2</td><td>0</td>" in via  # the unknown and stranger items are not a "how the name was made"
    person = page.split("<h4>By the person the machine named</h4>")[1].split("</table>")[0]
    assert "<tr><td>H1</td><td>2</td><td>0</td>" in person
    assert person.count("<tr><td>") == 1


def test_the_wrong_list_says_what_the_machine_said_for_each_kind(tmp_path):
    root = tmp_path / "verify"
    _kinded_night(root, "3_2026-11-06", [("stranger", "other"), ("unknown", "stranger-1"), ("fill", "stranger-1"),
                                         ("correction", "other"), ("unknown", "H1")])
    page = index_html(Store(root))
    assert "machine: confirmed stranger 1<br>answer: other</td>" in page
    assert "machine: nobody we know<br>answer: confirmed stranger 1</td>" in page
    assert "machine: H1<br>answer: confirmed stranger 1</td>" in page
    assert "machine: H1<br>answer: other</td>" in page
    assert "machine: nobody we know<br>answer: H1</td>" in page
    assert "<h3 id=wrong>Wrong names (5)</h3>" in page and "None" not in page.split("<h3 id=wrong>")[1]


def test_the_intro_says_the_sample_covers_every_kind_of_decision_without_telling_per_picture(tmp_path):
    (tmp_path / "verify").mkdir()
    page = index_html(Store(tmp_path / "verify"))
    intro, how = page.split("<details><summary>How it works</summary>")
    assert "every kind" in intro and '"nobody we know"' in intro  # the line under the title
    assert "every kind of decision" in how and "confirmed strangers" in how and '"nobody we know"' in how
    assert "does not say which kind a picture is" in how
