"""The production run for one facility-day (Phase B): pull → embed → sort → register → push → finish.

The nightly namer is the sorter (``regroup_night``, plan decision 38): it starts from the human confirmations that
exist when the run starts and names each picture only when it clearly fits one person; a machine name that differs from
the board's goes out as a name (relation ``relabel``). What differs from the offline tools is where the data comes from
(the ``/worker/*`` API, ``api.export_from_backend``) and where the labels go (the backend, inactive until activated).
The local CSV/JSON of every run are written as the offline shadow writes them, so a run can be audited and scored with
the same tools; ``decide.py`` and ``shadow.decide_night`` stay for those offline tools and no longer name anything here.

Rules this module owns:
- The human checks are the ones that exist when the run starts (``label_cutoff_ms`` = start time) and, as in
  production's references/pull, only those of this facility's roster.
- A sighting with ANY human overlay (known, stranger, or reset to pending) is sorted for the local
  file but never pushed.
- Register comes after the decision, so the lease covers only push and finish (minutes), not the
  embedding of a cold cache. Once register has been attempted the run is always finished: ``done`` on
  success, ``failed`` with the error otherwise (also on SIGTERM / Ctrl-C). The contract makes
  register and finish idempotent, so a lost answer is safe to replay.
- The worker never activates. Activation lives on the app host (owner 2026-11-05: manual through the
  trial, automatic with guards after the Phase B gate); the guards are computed here and reported in
  the run's ``counts`` (``guard_failures``) for that step to read.
- A staff name counts as a human check only with the reviewed mark (owner 2026-11-11/12); your check-page
  answers under ``verify_root`` settle the pictures they cover. ``vet`` supplies the clear-face rule.
- The run record carries ``"namer": "regroup"`` and a ``"regroup"`` summary; the earlier nights are read back from
  such records (``regroup_inputs``).
- Confirmed strangers (#175): when ``verify_root`` holds a stranger registry, ``strangers.night`` adds rows that give
  pictures the names left alone a confirmed new person's fixed id (state ``stranger``). ``strangers_only`` sends only
  those rows (the names are still decided and written locally); a failure there never fails the run or costs the names.
  The same step makes the night's "nobody we know" calls (``unknown``), registry or not. Each night with a
  ``verify_root`` leaves ``newpeople_<facility>_<day>_<run>.json`` beside the labels file (rows with their links and
  the calls) for the report and the check page. Without a registry a failure there only counts ``unknown_error``: those
  calls are for measuring and never make the night's names suspect.
- Human answers outlive the 60 days the backend is asked for (``kept_answers``, a file under ``verify_root``), brought
  up to date every run from the export and the earlier nights' "not on the list" marks; a dry run writes nothing.
  Trouble there is listed in ``guard_failures`` and the names are made with what the backend's window holds.
- Embedding: only what the cache lacks, face only for references (their body vectors are never read),
  never days after the probe day.
- Crops downloaded for the run are deleted when it ends, and leftovers older than a day (from a run
  that was killed) with them (decision 14), unless asked to keep them. ``--cdn-cache`` is the run's
  own folder; never point it at the Phase A cache.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

from . import __version__, kept_answers, strangers
from .api import PAGE, BackendClient, BackendError, export_from_backend
from .decide import MachineLabel, Thresholds
from .pipeline import RefPolicy, Refs, Workspace
from .quality import QualityPolicy
from .regroup import Params
from .regroup_inputs import EarlierPolicy
from .regroup_night import regroup_night
from .shadow import shadow_run
from .vetting import load_trusted


@dataclass(frozen=True)
class Guards:
    """Checks a run must pass to be activated.

    ``max_promote_share``: promotions as a share of the day's sightings (None = not checked; the owner
    sets the number before automatic activation). ``max_crop_fail_share``: crops that could not be
    downloaded, as a share of crops looked up. ``empty_run_min_sightings``: a run that names nobody out
    of at least this many sightings is suspect (a CDN outage, a broken model), and activating it would
    supersede a good earlier run of the same day."""
    max_promote_share: float | None = None
    max_crop_fail_share: float = 0.05
    empty_run_min_sightings: int = 20


def model_id_of(face_id: str | None, body_id: str | None) -> str:
    mid = f"{face_id or 'none'}|{body_id or 'none'}|vbb-reid-server {__version__}"
    if len(mid) > 256:
        raise ValueError(f"model_id is {len(mid)} characters; the contract allows 256: {mid}")
    return mid


def _clean(v):
    """JSON-safe: numpy scalars to Python, non-finite floats to None (the API refuses NaN)."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def label_row(l: MachineLabel) -> dict:
    row = {"sighting_id": l.sighting_id, "state": l.state, "relation": l.relation, "via": l.via,
           "confidence": float(l.confidence), "evidence": _clean(l.evidence or {})}
    if l.person_id is not None:
        row["person_id"] = l.person_id
    for k in ("margin", "face_sim", "body_sim"):
        v = getattr(l, k)
        row[k] = None if v is None or not math.isfinite(float(v)) else float(v)
    return row


def guard_failures(counts: dict[str, int], rejected: Counter, n_sightings: int, guards: Guards, *,
                   thin_people: dict[str, int] | None = None, min_refs: int = 0,
                   crop_stats: dict[str, int] | None = None) -> list[str]:
    out = []
    known = ("not_in_roster", "not_in_run_scope", "bad_row", "run_not_running", "human_labeled")
    others = sorted(r for r in rejected if r not in known)  # any other reason the backend gives counts too
    for reason in (*known, *others):
        if rejected.get(reason):
            out.append(f"{rejected[reason]} row(s) rejected as {reason}")
    if guards.max_promote_share is not None and n_sightings:
        share = counts.get("pushed_promote", 0) / n_sightings
        if share > guards.max_promote_share:
            out.append(f"promotions are {share:.1%} of the day's sightings (limit {guards.max_promote_share:.1%})")
    if thin_people:
        out.append(f"{len(thin_people)} named person(s) below {min_refs} face references: "
                   + ", ".join(f"{k} ({n})" for k, n in sorted(thin_people.items())))
    if crop_stats:
        looked = sum(crop_stats.get(k, 0) for k in ("lan", "cdn_hit", "cdn_fetched", "cdn_failed"))
        failed = crop_stats.get("cdn_failed", 0)
        if looked and failed / looked > guards.max_crop_fail_share:
            out.append(f"{failed} of {looked} crops could not be downloaded")
    if n_sightings >= guards.empty_run_min_sightings and counts.get("labels", 0) + counts.get("withheld", 0) == 0:
        out.append(f"no labels from {n_sightings} sightings")
    return out


def _write_stranger_file(path: Path, obj: dict) -> None:
    """The night's stranger record, whole or not at all (temporary file, then replace)."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(_clean(obj), fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _processed_sids(emb_root, face_id, body_id, facility: str, day: str) -> set[str] | None:
    """Sighting ids the cache already holds for every model in use; None = unknown (embed all)."""
    from .embed import StaleCache, load_body, load_face, load_processed
    try:
        if face_id:
            load_face(Path(emb_root), face_id, facility, day)  # raises StaleCache for an old format: embed all
        done = {k.split(":")[0] for k in load_processed(Path(emb_root), face_id, facility, day)} if face_id else None
    except (StaleCache, FileNotFoundError, OSError, KeyError, ValueError):
        return None
    if body_id:
        try:
            b = {str(x) for x in load_body(Path(emb_root), body_id, facility, day).sighting_id}
        except (FileNotFoundError, OSError, KeyError, ValueError):
            return None
        done = b if done is None else done & b
    return done or set()


def embed_missing(ex, facility: str, day: str, models, store, emb_root, log=print) -> dict[str, int]:
    """Embed what the cache lacks: the probe day with every model, reference days face only, no day
    after the probe day. Returns how many sightings were sent to the models."""
    from .embed import embed_day
    face_only = replace(models, body=None)
    sent = 0
    for (f, d) in sorted({(s.facility_id, s.day) for s in ex.sightings}):
        if d > day:
            continue
        probe = (f, d) == (facility, day)
        m = models if probe else face_only
        ss = ex.by_facility_day(f, d)
        done = _processed_sids(emb_root, m.face_id, m.body_id, f, d)
        todo = ss if done is None else [s for s in ss if s.sighting_id not in done]
        if todo:
            embed_day(todo, store, m, emb_root, f, d, log=log)
            sent += len(todo)
    return {"embedded_sightings": sent}


def _kept_answers(client, ex, facility_id: int, day: str, *, verify_root, window_days: int, write: bool, log):
    """The answers this machine keeps about the facility's pictures, brought up to date with tonight's export and the
    "not on the list" marks of earlier nights. -> (them as a ``Trusted`` or None, {day: pulled rows} of the recent
    nights, what went wrong or None). Nothing here may cost the night its names."""
    fac = str(facility_id)
    try:
        wrong = None
        try:
            kept = kept_answers.load(verify_root, fac)
        except ValueError as e:  # the files stay as they are, for repair
            log(f"[run] {fac} {day}: kept answers not readable: {client.redact(str(e))}")
            kept, write, wrong = kept_answers.Kept({}, frozenset()), False, "not readable"
        recent = {(date.fromisoformat(day) - timedelta(days=k)).isoformat() for k in range(1, kept_answers.NIGHTS)}
        rows, marks = {}, {}
        for d in kept_answers.nights_to_read(kept, day, window_days):
            try:
                pulled = client.pull_sightings(facility_id, d)[0]
            except (BackendError, OSError, ValueError) as e:
                # a backend in trouble can hold each further try for minutes; a later run reads the rest
                log(f"[run] {fac} {day}: could not pull {d} for the kept answers: {client.redact(str(e))}")
                break
            marks[d] = kept_answers.marked_unlisted(pulled)
            if d in recent:  # the stranger step reads these nights too
                rows[d] = pulled
        kept = kept_answers.updated(kept, ex, fac, day, window_days, marks)
        if write:
            try:
                kept_answers.save(verify_root, fac, kept)
            except OSError as e:
                log(f"[run] {fac} {day}: kept answers not saved: {client.redact(str(e))}")
                wrong = "not saved"
        unlisted = sum(a.person is None for a in kept.answers.values())
        log(f"[run] {fac} {day}: kept answers: {len(kept.answers)}, {len(kept.answers) - unlisted} name a person, "
            f"{unlisted} say not on the list, {len(marks)} earlier night(s) read")
        return kept_answers.as_trusted(kept, fac), rows, wrong
    except Exception as e:
        log(f"[run] {fac} {day}: kept answers failed: {client.redact(f'{e.__class__.__name__}: {e}')}")
        return None, {}, f"failed: {e.__class__.__name__}"


def run_night(client: BackendClient, facility_id: int, day: str, *, th: Thresholds, quality: QualityPolicy,
              policy: RefPolicy, emb_root: str | Path, out_dir: str | Path, models=None,
              face_id: str | None = None, body_id: str | None = None, store=None,
              tz_name: str = "Asia/Shanghai", dry_run: bool = False, guards: Guards = Guards(),
              keep_crops: bool = False, worker_id: str | None = None, vet=None, verify_root=None,
              earlier: EarlierPolicy = EarlierPolicy(), params: Params = Params(),
              strangers_only: bool = False, stranger_nights: int = 7,
              now_ms=lambda: int(time.time() * 1000), log=print) -> dict:
    """``models``: a loaded model set (embeds what the cache lacks); ``None`` = use the cache only,
    with ``face_id`` / ``body_id`` naming the cached models (tests, re-runs).

    ``strangers_only``: send only the confirmed strangers' rows; the names are still decided and written to the
    local files (a dry run still sends nothing). ``stranger_nights``: how many nights up to ``day`` it reads."""
    if models is not None:
        face_id, body_id = models.face_id, models.body_id
    if not face_id:
        raise ValueError("no face model: pass a model set or a cached face_id")
    policy = replace(policy, include_same_day=True, roster_only=True)
    fac = str(facility_id)
    run_id = uuid.uuid4().hex
    started = now_ms()
    model_id = model_id_of(face_id, body_id)
    worker_id = worker_id or socket.gethostname()[:64]
    thresholds = _clean({**th.as_dict(), "ref_policy": asdict(policy), "quality": asdict(quality),
                         "namer": "regroup", "regroup": asdict(params), "earlier": asdict(earlier),
                         **({"label_check": asdict(vet)} if vet is not None else {})})
    attempted = False
    summary: dict = {"run_id": run_id, "facility_id": fac, "day": day, "dry_run": dry_run, "model_id": model_id}
    try:
        ex = export_from_backend(client, facility_id, day, window_days=policy.window_days, tz_name=tz_name)
        n_probe = len(ex.by_facility_day(fac, day))
        log(f"[run] {fac} {day}: {n_probe} sightings, {sum(1 for s in ex.sightings if s.human_state == 'known')} "
            f"human-labeled pictures in the window, roster {len(ex.roster_ids(fac))}")
        counts: dict[str, int] = {"sightings": n_probe}
        if models is not None:
            counts.update(embed_missing(ex, fac, day, models, store, emb_root, log=log))
        ws = Workspace(ex, emb_root, face_id, body_id, quality)
        trusted = load_trusted(verify_root) if verify_root is not None else None
        kept, recent, kept_failure = None, {}, None
        if verify_root is not None:
            kept, recent, kept_failure = _kept_answers(client, ex, facility_id, day, verify_root=verify_root,
                                                       window_days=policy.window_days, write=not dry_run, log=log)
        overlays = {}  # the earlier nights' current overlays; a failed pull is None and that night is left out
        d0 = date.fromisoformat(day)
        for back in range(1, earlier.nights + 1):
            d = (d0 - timedelta(days=back)).isoformat()
            try:
                overlays[d] = recent[d] if d in recent else client.pull_sightings(facility_id, d)[0]
            except (BackendError, OSError, ValueError) as e:
                log(f"[run] {fac} {day}: could not pull {d} for the earlier nights: {client.redact(str(e))}")
                overlays[d] = None
        sorted_ = regroup_night(ws, fac, day, label_cutoff_ms=started, ref_policy=policy, vet=vet, trusted=trusted,
                                runs_dir=out_dir, overlays=overlays, earlier=earlier, params=params, kept=kept)
        decided = {"labels": sorted_["labels"], "sightings": sorted_["sightings"], "refs": Refs({}), "seeds": {},
                   "vetting": None}
        summary_regroup = _clean(sorted_["summary"])
        local = shadow_run(ws, fac, day, th, out_dir, policy=policy, label_cutoff_ms=started,
                           model_name=model_id, run_id=run_id, decided=decided,
                           extra={"dry_run": dry_run, "namer": "regroup", "regroup": summary_regroup}, vet=vet, log=log)
        by_sid = {s.sighting_id: s for s in decided["sightings"]}
        keep = [l for l in decided["labels"] if not by_sid[l.sighting_id].has_overlay]
        name_rows = [label_row(l) for l in keep]
        sres, stranger_failure, status, stranger_rows, dropped = {}, None, None, [], 0
        found_unknown, unknown_failure = None, False  # the night's "nobody we know" calls (None: the step did not run)
        if verify_root is not None:
            # Everything about the strangers happens inside this try (the step, reading its answer, the night's file):
            # whatever goes wrong there, the names go on alone. KeyboardInterrupt / SystemExit are not caught.
            stranger_file = Path(out_dir) / f"newpeople_{fac}_{day}_{run_id[:8]}.json"
            named = {l.sighting_id for l in decided["labels"]}  # one sighting, one row per run
            try:  # with confirmed strangers a failure marks the night's names suspect; without, only the calls are lost
                guarded = (Path(verify_root) / strangers.DIR_NAME / strangers.REGISTRY_FILE).exists()
            except OSError:
                guarded = True
            try:
                sres = strangers.night(client, facility_id, day, verify_root=verify_root, runs_dir=out_dir,
                                       emb_root=emb_root, nights=stranger_nights, test_runs=earlier.test_runs,
                                       pulled={**recent, **overlays}, write=not dry_run, log=log) or {}
                status = sres.get("status")
                got = sres.get("rows") or []
                stranger_rows = [_clean(r) for r in got if r["sighting_id"] not in named]
                dropped = len(got) - len(stranger_rows)
                calls = [_clean(c) for c in sres.get("unknown") or [] if c["sighting_id"] not in named]
                urls = sres.get("urls") or {}
                if status is not None:
                    _write_stranger_file(stranger_file, {
                        "run_id": run_id, "day": day, "status": status,
                        "rows": [{"sighting_id": r["sighting_id"], "person_id": r["person_id"],
                                  "score": r["confidence"], "url": urls.get(r["sighting_id"])} for r in stranger_rows],
                        "unknown": calls, "summary": sres.get("summary") or {}})
                found_unknown = calls
            except Exception as e:
                log(f"[run] {fac} {day}: stranger labels failed: {client.redact(f'{e.__class__.__name__}: {e}')}")
                if guarded:
                    stranger_failure = e.__class__.__name__
                else:
                    unknown_failure = True
                sres, status, stranger_rows, dropped, found_unknown = {}, "error", [], 0, None
                try:
                    _write_stranger_file(stranger_file, {"run_id": run_id, "day": day, "status": "error", "rows": [],
                                                         "unknown": [], "summary": {}})
                except OSError:
                    pass  # the night's file is only for the report; the failure is already counted
        sent_names = [] if strangers_only else name_rows
        rows = sent_names + stranger_rows
        counts.update(labels=len(rows), earlier_added=sum(sorted_["earlier"].added.values()))
        for r in sent_names:
            k = f"pushed_{r['relation']}"
            counts[k] = counts.get(k, 0) + 1
        if stranger_rows:
            counts["pushed_stranger"] = len(stranger_rows)
        if dropped:
            counts["stranger_dropped"] = dropped
        if strangers_only:
            counts["withheld"] = len(name_rows)
        if stranger_failure:
            counts["stranger_error"] = 1
        if unknown_failure:
            counts["unknown_error"] = 1
        if found_unknown is not None:
            counts["unknown"] = len(found_unknown)
        rejected: Counter = Counter()
        accepted = 0
        if not dry_run:
            attempted = True  # from here on the run is always finished, even if register's answer was lost
            client.register(run_id, facility_id, day, model_id, worker_id, thresholds)
            log(f"[run] {fac} {day}: registered run {run_id}")
            for i in range(0, len(rows), PAGE):
                res = client.push_labels(run_id, rows[i:i + PAGE]) or {}
                accepted += int(res.get("accepted", 0))
                rejected.update(str(x.get("reason")) for x in res.get("rejected") or [])
        counts["accepted"] = accepted
        for reason, n in rejected.items():
            counts[f"rejected_{reason}"] = n
        crop_stats = dict(store.stats) if store is not None and getattr(store, "stats", None) else None
        failures = guard_failures(counts, rejected, n_probe, guards, crop_stats=crop_stats)
        if stranger_failure:
            failures.append(f"stranger labels failed: {stranger_failure}")
        if kept_failure:
            failures.append(f"kept answers: {kept_failure}")
        counts["guard_failures"] = len(failures)
        summary.update(counts=counts, guard_failures=failures, local=local, regroup=summary_regroup)
        if status is not None and status != "no_registry":
            summary["strangers"] = {"status": status, **(sres.get("summary") or {})}
        if dry_run:
            log(f"[run] {fac} {day}: dry run, nothing pushed: {counts}")
            return summary
        client.finish(run_id, "done", counts)
        attempted = False  # finished
        log(f"[run] {fac} {day}: done {counts}" + (" GUARDS: " + "; ".join(failures) if failures else ""))
        return summary
    except BaseException as e:  # also SIGTERM (raised as SystemExit by the CLI) and Ctrl-C
        if attempted:
            try:
                client.finish(run_id, "failed", {}, client.redact(f"{e.__class__.__name__}: {e}")[:255])
            except BackendError as e2:
                log(f"[run] {fac} {day}: could not mark run {run_id} failed: {e2}")
        raise
    finally:
        if store is not None and not keep_crops:
            n = store.delete_fetched() + store.prune_cdn(1.0)
            if n:
                log(f"[run] deleted {n} downloaded crop(s)")
