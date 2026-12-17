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
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import FACE_ID, sighting, write_export
from vbb_reid_server.data import Export, Person, load_export
from vbb_reid_server.decide import Thresholds
from vbb_reid_server.metrics import cp_lower
from vbb_reid_server.pipeline import Workspace
from vbb_reid_server.shadow import LABEL_FIELDS, shadow_run
from vbb_reid_server.verify import (IMAGE_PREFIX, NIGHTS_SHOWN, WRONG_PER_PAGE, Store, _wrong_page_number, build_night,
                                    index_html, make_handler, night_html, page_data, pick_references, score_night)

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


def test_the_draw_takes_only_pushed_new_names_from_the_real_run_and_never_redraws(tmp_path):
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
    assert data["run_id"] == "a" * 32 and data["pool"] == 31 and len(sids) == 20 == len(set(sids))
    assert set(sids) <= {f"p{i}" for i in range(30)} | {"body1"}
    assert data["pool_by_via"] == {"body": 1, "face": 30}
    assert "disagreements" not in data and not any("kind" in it for it in data["items"])  # the sample only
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
    _post(base, night, {"answers": {"0": "H1", "1": "H1", "2": "cant_tell"}})
    page = _req(f"{base}/")[1].decode()
    assert "shown when done" in page and "<p class=muted>no finished nights yet</p>" in page and "% right" not in page
    _post(base, night, {"answers": {"0": "H1", "1": "H1", "2": "cant_tell"}, "submitted": True})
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
    assert (f"<p><span class=ok>4 right</span> · <span class=bad>3 wrong</span> · {4 / 7:.1%} right · "
            f"at least {cp_lower(4, 7):.1%}</p>") in page


def test_the_results_line_with_only_cant_tell_answers_has_no_percentages(tmp_path):
    root = tmp_path / "verify"
    _listed_night(root, "3_2026-11-06", ["cant_tell"])
    page = index_html(Store(root))
    assert "<p><span class=ok>0 right</span> · <span class=bad>0 wrong</span></p>" in page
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
