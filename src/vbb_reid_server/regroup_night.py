"""The sorter's inputs and rows for one facility-night (docs/DESIGN_nightly_regroup.md, "Wiring", W2).

``regroup_night`` is what the nightly run calls: it builds the items the sorter works on from the export, the face
cache, the check-page answers and the earlier nights, runs ``regroup.regroup``, and turns each probe the sorter
names into a machine row. ``build_items`` is the item building alone, so the same items can be rebuilt elsewhere (the
evaluation harness). Files only: no network, the caller passes everything it pulled from the backend.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping

from .decide import MachineLabel
from .embed import FaceTable, load_face
from .pipeline import RefPolicy, Workspace
from .regroup import Item, Params, regroup
from .regroup_inputs import EarlierPolicy, earlier_items, usable_faces
from .vetting import VetPolicy


def _human_check(sid, s, ex, roster, trusted, info, cutoff_ms):
    """The human check that existed before the cutoff: ("person", key), ("nobody", None) for an answer that says
    the picture is not one of the roster, or (None, None) when nobody had checked it yet."""
    if trusted is not None and sid in trusted:
        at = (info.get(sid) or (None, None, None))[2]
        if at is not None and at < cutoff_ms:  # an answer saved after the run started is not known to it
            person = trusted[sid]
            k = ex.key(person) if person is not None else None
            return ("person", k) if k is not None and k in roster else ("nobody", None)
    if s is not None and s.human_state == "known" and s.human_reviewed \
            and s.corrected_ts is not None and s.corrected_ts < cutoff_ms:
        k = ex.key(s.human_person_id)
        if k in roster:
            return "person", k
    return None, None


def _answered(sid, trusted, cutoff_ms) -> bool:
    """``trusted`` holds an answer about the picture saved before the cutoff (as ``_human_check`` reads it)."""
    if trusted is None or sid not in trusted:
        return False
    at = (getattr(trusted, "info", {}).get(sid) or (None, None, None))[2]
    return at is not None and at < cutoff_ms


def _says_unlisted(sid, s, trusted, cutoff_ms) -> bool:
    """A human who looked at the picture said, before the cutoff, that it shows nobody on the list. An answer in
    ``trusted`` settles it: one that names anybody is never that (the id may be a listed person registered twice), nor
    is a removed reference picture (``not_them``). Without an answer, the app's own reviewed mark."""
    if _answered(sid, trusted, cutoff_ms):
        return trusted[sid] is None and sid not in getattr(trusted, "not_them", ())
    return s is not None and s.human_state == "stranger" and s.human_reviewed


class _Faces:
    """sid -> (vector, norm) of one night's usable faces. Only the night read last is held (and not through the
    workspace, which keeps every table): answers never expire, so a run may go through any number of nights."""

    def __init__(self, ws: Workspace, facility: str, ref_policy: RefPolicy, vet: VetPolicy):
        self.ws, self.facility, self.ref_policy, self.vet = ws, facility, ref_policy, vet
        self.day, self.faces = None, {}

    def night(self, day: str) -> dict:
        if day != self.day:
            ws = self.ws
            try:
                table = load_face(ws.emb_root, ws.face_id, self.facility, day, ws.quality) if ws.face_id \
                    else FaceTable.empty()
                self.faces = usable_faces(table, self.ref_policy, self.vet)
            except Exception:  # one damaged file of an old night must not stop every night after it
                self.faces = {}
            self.day = day
        return self.faces


def build_items(ws: Workspace, facility: str, day: str, *, label_cutoff_ms: int, ref_policy: RefPolicy,
                vet: VetPolicy | None = None, trusted=None, kept=None):
    """The sorter's items for the night: every probe (anchor, face, body) and the earlier confirmed pictures of the
    facility, however old, plus the earlier ones a human said show nobody on the list (``unlisted``). ``kept``: the
    answers this machine kept (``kept_answers.as_trusted``), for what the backend no longer returns; the export and the
    check page overrule it. No item gets a weak name: the board's name and a staff name without the reviewed mark were
    checked by nobody, so only human-checked pictures are examples. -> (items, nobody) where ``nobody`` holds the probes
    a human answered "not on the list" (they get no machine row)."""
    ex, vet = ws.export, vet or VetPolicy()
    roster = ex.roster(facility)
    info = getattr(trusted, "info", {})
    faces = _Faces(ws, facility, ref_policy, vet)
    probes = ex.by_facility_day(facility, day)
    body = ws.probe_inputs(facility, day)[1]
    tonight = faces.night(day)
    items: list[Item] = []
    nobody: set[str] = set()
    for s in probes:
        kind, anchor = _human_check(s.sighting_id, s, ex, roster, trusted, info, label_cutoff_ms)
        if kind == "nobody":
            nobody.add(s.sighting_id)
        face = tonight.get(s.sighting_id)
        items.append(Item(s.sighting_id, True, None, anchor, None if face is None else face[0],
                          body.get(s.sighting_id), None if face is None else face[1],
                          unlisted=_says_unlisted(s.sighting_id, s, trusted, label_cutoff_ms)))
    # earlier checked pictures: the export's, the check page's answers (Trusted.info), then the kept ones
    seen = {s.sighting_id for s in probes}
    earlier: dict[str, tuple[str, str | None]] = {}  # sid -> (day, anchor; None = said to be not on the list)

    def checked(sid, d, s, answers):
        kind, anchor = _human_check(sid, s, ex, roster, answers, getattr(answers, "info", {}), label_cutoff_ms)
        if kind == "person":
            earlier[sid] = (d, anchor)
        elif _says_unlisted(sid, s, answers, label_cutoff_ms):
            earlier[sid] = (d, None)

    for s in ex.sightings:
        if s.sighting_id in seen or s.facility_id != facility or not s.day < day:
            continue
        checked(s.sighting_id, s.day, s, trusted)
    for sid in sorted(trusted or ()):
        inf = info.get(sid)
        if sid in seen or sid in earlier or inf is None or inf[0] != facility or not inf[1] < day:
            continue
        checked(sid, inf[1], None, trusted)
    exported = {s.sighting_id for s in ex.sightings}
    for sid in sorted(kept or ()):
        inf = kept.info.get(sid)
        if sid in exported or _answered(sid, trusted, label_cutoff_ms) \
                or inf is None or inf[0] != facility or not inf[1] < day:
            continue
        checked(sid, inf[1], None, kept)
    for sid, (d, anchor) in sorted(earlier.items(), key=lambda kv: (kv[1][0], kv[0])):  # night by night: one read each
        face = faces.night(d).get(sid)
        if face is not None:
            items.append(Item(sid, False, None, anchor, face[0], None, face[1], unlisted=anchor is None))
    return items, nobody


def _earlier_inputs(ws, facility, day, trusted, overlays, earlier: EarlierPolicy):
    """confirmed / touched / capture_ts / skip_days for ``earlier_items`` (E3, E5 and the fail-closed rule)."""
    ex = ws.export
    info = getattr(trusted, "info", {})
    confirmed: dict[str, str | None] = {}
    for s in ex.sightings:
        if s.facility_id == facility and s.human_state == "known" and s.human_reviewed:
            confirmed[s.sighting_id] = ex.key(s.human_person_id)
    for sid, person in (trusted or {}).items():  # an answer settles the picture it covers
        if (info.get(sid) or (facility,))[0] == facility:
            confirmed[sid] = ex.key(person) if person is not None else None
    d0 = date.fromisoformat(day)
    nights = [(d0 - timedelta(days=k)).isoformat() for k in range(1, earlier.nights + 1)]
    touched = set(getattr(trusted, "cant_tell", ()))  # "can't tell" is a human check too
    skip_days, capture_ts = set(), {}
    for d in nights:
        rows = overlays.get(d)
        if rows is None:  # the pull failed (or was never made): its overlays are unknown
            skip_days.add(d)
            continue
        for r in rows:
            sid = str(r["sighting_id"])
            capture_ts[sid] = int(r.get("capture_ts") or 0)
            if r.get("human_labeled"):
                touched.add(sid)
    return confirmed, touched, capture_ts, skip_days


def _row(s, name, ex, roster) -> MachineLabel:
    person = name.person
    board = ex.key(s.board_person_id) if s.board_state == "known" else None
    relation = "agree" if board == person else "relabel" if s.board_state == "known" else "promote"
    score = None if name.score is None else float(name.score)
    evidence = {"reason": name.reason, "floor": None if name.floor is None else float(name.floor),
                "others": list(name.others)}
    if name.lead is not None:
        evidence["lead"] = float(name.lead)
    return MachineLabel(
        s.sighting_id, "known", relation, person, roster[person], name.via, 0.0 if score is None else score, None,
        score if name.via == "face" else None, score if name.via == "body" else None, evidence)


def _summary(result, report, n_rows: int) -> dict:
    names = result.names.values()
    return {
        "reasons": dict(sorted(Counter(n.reason for n in names).items())),
        "via": dict(sorted(Counter(str(n.via) for n in names).items())),
        "rows": n_rows,
        "face_groups": {k: {"members": g.n_members, "anchors": g.n_anchor, "floor": g.floor,
                            "floor_hard": g.floor_hard, "own_bar": g.own_bar, "own_bar_hard": g.own_bar_hard,
                            "active": g.active, "anchor_seeded": g.anchor_seeded, "lead_bar": g.lead_bar}
                        for k, g in sorted(result.face_groups.items())},
        "body_groups": {k: {"members": g.n_members, "floor": g.floor, "active": g.active}
                        for k, g in sorted(result.body_groups.items())},
        "disputes": [[a, b] for a, b, _, _ in result.disputes],
        "dissolved": [[w, list(p)] for w, p in result.dissolved],
        "displaced": [list(x) for x in result.displaced],
        "refuted": list(result.refuted),
        "rounds": result.rounds,
        "unlisted": result.n_unlisted,
        "earlier": {
            "nights": [{"day": n.day, "status": n.status, "face_names": n.face_names, "added": n.added}
                       for n in report.nights],
            "added": dict(sorted(report.added.items())),
            "checked": {k: list(v) for k, v in sorted(report.checked.items())},
            "dropped": list(report.dropped),
        },
    }


def regroup_night(ws: Workspace, facility: str, day: str, *, label_cutoff_ms: int, ref_policy: RefPolicy,
                  vet: VetPolicy | None = None, trusted=None, runs_dir: str | Path,
                  overlays: Mapping[str, list[dict] | None], earlier: EarlierPolicy = EarlierPolicy(),
                  params: Params = Params(), kept=None) -> dict:
    """Sort one facility-night. ``overlays``: earlier night -> that night's pulled sighting rows (``None`` = the pull
    failed). -> {"labels", "sightings" (the probes), "result", "earlier" (the report), "summary"}."""
    ex = ws.export
    roster = ex.roster(facility)
    vet = vet or VetPolicy()
    items, nobody = build_items(ws, facility, day, label_cutoff_ms=label_cutoff_ms, ref_policy=ref_policy, vet=vet,
                                trusted=trusted, kept=kept)
    confirmed, touched, capture_ts, skip_days = _earlier_inputs(ws, facility, day, trusted, overlays, earlier)
    extra, report = earlier_items(facility=facility, day=day, runs_dir=runs_dir, face_table=ws.face_table, key=ex.key,
                                  roster=set(roster), tonight=items, confirmed=confirmed, touched=touched,
                                  capture_ts=capture_ts, skip_days=skip_days, policy=earlier, ref_policy=ref_policy,
                                  vet=vet)
    result = regroup([*items, *extra], params)
    probes = ex.by_facility_day(facility, day)
    labels = []
    for s in probes:
        name = result.names.get(s.sighting_id)
        if name is None or name.person is None or name.via not in ("face", "body") or s.sighting_id in nobody:
            continue  # an unnamed probe, an anchor (a human's own answer), or a picture a human said is nobody
        labels.append(_row(s, name, ex, roster))
    return {"labels": labels, "sightings": probes, "result": result, "earlier": report,
            "summary": _summary(result, report, len(labels))}
