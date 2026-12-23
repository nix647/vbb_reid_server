"""Command line: ``vbb-reid-server <command> ...`` (or ``python -m vbb_reid_server``).

  summary            what the export contains (per facility / day / person)
  embed              crops -> embedding cache, for one model set
  eval               threshold curves on human labels (+ leave-one-person-out)
  shadow             production-shaped labels for facility-days, written to files
  adjudicate-sample  draw the stratified adjudication sample
  adjudicate-page    build the HTML page for a sample
  adjudicate-score   score a shadow run against exported answers
  prune              delete cached crops / embeddings older than N days
  quality-report     which face-quality measures predict a reliable match (on human labels)
  inspect            every measure, reference status and face score of given sightings
  doctor             check GPU, ONNX Runtime providers, torch, and (optionally) load a model set
  run                production run for facility-days against the backend's /worker API (Phase B)
  newpeople-confirm  fix an id for each new person a reviewer confirmed on the /new page (#175; by hand)
  newpeople-report   what the nightly run gave the confirmed strangers over the last nights (counts only)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

from .data import load_export
from .decide import Thresholds
from .pipeline import RefPolicy, Workspace
from .quality import QualityPolicy


def strict_replace(obj, spec: dict, what: str):
    """dataclasses.replace that refuses unknown keys (a typo must not silently mean 'default').
    Keys starting with '_' are comments."""
    known = {f.name for f in fields(obj)}
    unknown = sorted(k for k in spec if k not in known and not k.startswith("_"))
    if unknown:
        raise SystemExit(f"unknown {what} key(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    return replace(obj, **{k: v for k, v in spec.items() if k in known})


def _thresholds(args) -> Thresholds:
    if not getattr(args, "thresholds", None):
        return Thresholds()
    spec = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    return strict_replace(Thresholds(), spec, "Thresholds")


def _ids(models_cfg: str | None):
    """Model ids from a model config, without loading heavy weights twice."""
    if not models_cfg:
        return None, None, None
    from .models import load_model_set
    ms = load_model_set(models_cfg)
    return ms, ms.face_id, ms.body_id


def _ids_from_cache(emb_root: str, kind: str, name: str | None) -> str | None:
    """Pick a cached model id (eval/shadow need no GPU): an exact slug or exact id wins;
    otherwise the substring must match exactly ONE cached model."""
    if not name:
        return None
    base = Path(emb_root) / kind
    cached = [(meta.parent.name, json.loads(meta.read_text())["model_id"]) for meta in sorted(base.glob("*/model.json"))]
    exact = [mid for sl, mid in cached if name in (sl, mid)]
    if exact:
        return exact[0]
    hits = [(sl, mid) for sl, mid in cached if name in mid]
    if len(hits) == 1:
        return hits[0][1]
    if not hits:
        raise SystemExit(f"no cached {kind} model matching {name!r} under {base}")
    listing = "\n".join(f"  {sl}  {mid}" for sl, mid in hits)
    raise SystemExit(f"{name!r} matches {len(hits)} cached {kind} models; pass a slug or a longer substring:\n{listing}")


def cmd_summary(args) -> None:
    ex = load_export(args.export, args.aliases)
    for fac in sorted({s.facility_id for s in ex.sightings}):
        ss = [s for s in ex.sightings if s.facility_id == fac]
        print(f"facility {fac} (org {ex.facility_org.get(fac)}): {len(ss)} sightings, "
              f"days {ex.days(fac)[0]}..{ex.days(fac)[-1]}, roster {sorted(ex.roster(fac))}")
        lab = Counter(ex.key(s.human_person_id) for s in ss if s.human_state == "known")
        print(f"   human-labeled known per identity: {dict(lab)}")
        print(f"   board states: {dict(Counter(s.board_state for s in ss))}")


def cmd_embed(args) -> None:
    from .crops import CropStore
    from .embed import embed_day
    ex = load_export(args.export, args.aliases)
    ms, _, _ = _ids(args.models)
    store = CropStore(args.lan_crops, args.cdn_cache, fetch=not args.no_fetch)
    days = args.days.split(",") if args.days else None
    for fac in args.facility:
        for day in ex.days(fac):
            if days and day not in days:
                continue
            embed_day(ex.by_facility_day(fac, day), store, ms, args.emb, fac, day, refresh=args.refresh)
    print(f"[embed] crop sources: {store.stats}")
    print(f"[embed] face model: {ms.face_id}\n[embed] body model: {ms.body_id}")


def cmd_eval(args) -> None:
    from .evaluate import (curve_rows, evaluate_facility, load_grid, operating_point, per_sighting_wrongs,
                           summarize, verdict, write_curve, write_point)
    ex = load_export(args.export, args.aliases)
    face_id = _ids_from_cache(args.emb, "face", args.face_model)
    body_id = _ids_from_cache(args.emb, "body", args.body_model)
    quality = QualityPolicy.from_file(args.quality)
    ws = Workspace(ex, args.emb, face_id, body_id, quality)
    base = _thresholds(args)
    policy = RefPolicy(window_days=args.window_days, ref_q_min=args.ref_q_min, max_refs=args.max_refs,
                       ref_min_norm=args.ref_min_norm, ref_two_face_ratio=args.ref_two_face_ratio)
    grid = load_grid(args.grid)
    if not body_id:
        grid["body_enabled"] = [False]
    fixed = _parse_fix(args.fix)
    out = Path(args.out)
    setup = args.setup or f"{(face_id or '-').split('|')[-1]} + {body_id or '-'}"
    for fac in args.facility:
        for mode in args.refs_mode:
            results = evaluate_facility(ws, fac, refs_mode=mode, grid=grid, base=base, policy=policy,
                                        loo=not args.no_loo)
            rows = curve_rows(results, setup, mode, fac)
            write_curve(rows, out / "curve.csv")
            gate = dict(min_precision_lo=args.min_precision_lo, max_loo_fa=args.max_loo_fa,
                        min_labeled=args.min_labeled, gate=args.gate)
            point = operating_point([r for r in rows if _matches(r, fixed)], **gate)
            text = summarize(rows, point)
            if point is None and rows:
                verdicts = [(r, *verdict(r, **gate)) for r in rows]
                insuff = [(r, why, nd) for r, v, why, nd in verdicts if v == "insufficient"]
                if insuff:
                    def cost(t):
                        nd = t[2]
                        lab = nd.get("labeled_promotions")
                        loo = nd.get("loo_trials")
                        need = max((lab or 10**9) - t[0]["promote_labeled"], (loo or 10**9) - int(t[0]["loo_n"] or 0), 0)
                        return (need, -(float(t[0]["promote_coverage"] or 0)))
                    r, why, nd = min(insuff, key=cost)
                    text += (f"\nVERDICT: NOT ENOUGH EVIDENCE YET ({len(insuff)} of {len(rows)} rows; none contradicts the "
                             f"targets). Closest: combo {r['combo']} (face_sim={r['face_sim']}, margin={r['face_margin']}, "
                             f"face_q_min={r['face_q_min']}): {r['promote_labeled']} labeled promotions at precision "
                             f"{r['promote_precision']}, coverage {r['promote_coverage']}, "
                             f"loo {r['loo_false_accepts']}/{r['loo_n']}."
                             f"\n  needs about {nd.get('labeled_promotions')} labeled promotions and "
                             f"{nd.get('loo_trials')} leave-one-out trials at the current error rates "
                             f"(None = the current rate itself is on the wrong side)\n  why: " + "; ".join(why))
                else:
                    text += "\nVERDICT: FAIL - every row is contradicted by the data:\n" + "\n".join(
                        f"  combo {r['combo']}: " + "; ".join(why) for r, v, why, nd in
                        sorted(verdicts, key=lambda t: -(float(t[0]["promote_coverage"] or 0)))[:3])
            else:
                text += "\nVERDICT: PASS"
            print(f"[eval] facility {fac} refs={mode}\n{text}")
            with (out / "report.md").open("a", encoding="utf-8") as fh:
                fh.write(f"## {setup} · facility {fac} · refs {mode}\n\n```\n{text}\n```\n")
                wrongs = per_sighting_wrongs(results, point)
                if wrongs:
                    fh.write(f"Wrong at the operating point ({len(wrongs)}): {', '.join(wrongs[:50])}\n\n")
            if point is not None:
                pth = out / f"point_{fac}_{mode}.json"
                write_point(point, pth, ref_policy=policy, quality=quality)
                print(f"[eval] operating point written to {pth}")


def _parse_fix(items: list[str] | None) -> dict:
    """``--fix key=value``: the operating point is chosen only among rows with these settings
    (the sweep still runs and is written in full). Values are JSON (null, 0.25, true)."""
    known = {f.name for f in fields(Thresholds)}
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--fix wants key=value, got {it!r}")
        k, v = it.split("=", 1)
        if k not in known:
            raise SystemExit(f"unknown --fix key {k!r}; known: {', '.join(sorted(known))}")
        out[k] = json.loads(v)
    return out


def _matches(row: dict, fixed: dict) -> bool:
    if not fixed:
        return True
    th = json.loads(row["thresholds"])
    return all(th.get(k) == v for k, v in fixed.items())


def cmd_shadow(args) -> None:
    from .shadow import shadow_run
    ex = load_export(args.export, args.aliases)
    face_id = _ids_from_cache(args.emb, "face", args.face_model)
    body_id = _ids_from_cache(args.emb, "body", args.body_model)
    th, quality = _thresholds(args), QualityPolicy.from_file(args.quality)
    policy = RefPolicy(include_same_day=True)
    if args.point:
        pt = json.loads(Path(args.point).read_text(encoding="utf-8"))
        if args.thresholds or args.quality:
            raise SystemExit("--point already carries thresholds and quality; do not combine it with --thresholds/--quality")
        th = strict_replace(Thresholds(), pt["thresholds"], "Thresholds")
        quality = strict_replace(QualityPolicy(), pt.get("quality", {}), "QualityPolicy")
        policy = strict_replace(policy, pt.get("ref_policy", {}), "RefPolicy")
    for name in ("window_days", "ref_q_min", "max_refs", "ref_min_norm", "ref_two_face_ratio"):
        if getattr(args, name) is not None:
            policy = replace(policy, **{name: getattr(args, name)})
    report_key = None
    if args.roster_only_refs:
        # Production has no alias file: decide with person ids folded through merges only, and report
        # the alias key in the labels file so adjudicate-score still matches the answers.
        policy = replace(policy, roster_only=True)
        report_key = ex.key
        ex = replace(ex, aliases={})
    ws = Workspace(ex, args.emb, face_id, body_id, quality)
    days = args.days.split(",") if args.days else ex.days(args.facility)
    cutoff = "run" if args.labels_until == "run" else None
    vet = _vet(args)
    trusted = None
    if vet is not None:
        from .vetting import load_trusted
        trusted = load_trusted(args.verify_root)
    for day in days:
        shadow_run(ws, args.facility, day, th, args.out, policy=policy, label_cutoff_ms=cutoff,
                   model_name=args.setup or "", report_key=report_key, vet=vet, trusted=trusted)


def _vet(args):
    """--label-check [JSON overrides] -> VetPolicy, or None when not asked."""
    if getattr(args, "label_check", None) is None:
        return None
    from .vetting import VetPolicy
    if args.label_check == "default":
        return VetPolicy()
    return strict_replace(VetPolicy(), json.loads(Path(args.label_check).read_text(encoding="utf-8")), "VetPolicy")


def _point(path: str) -> tuple[Thresholds, QualityPolicy, RefPolicy]:
    pt = json.loads(Path(path).read_text(encoding="utf-8"))
    return (strict_replace(Thresholds(), pt["thresholds"], "Thresholds"),
            strict_replace(QualityPolicy(), pt.get("quality", {}), "QualityPolicy"),
            strict_replace(RefPolicy(include_same_day=True), pt.get("ref_policy", {}), "RefPolicy"))


def _run_days(args) -> list[str]:
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo
    if args.day == "auto":
        return [(datetime.now(ZoneInfo(args.tz)).date() - timedelta(days=1)).isoformat()]
    if ".." in args.day:
        a, b = (date.fromisoformat(x) for x in args.day.split(".."))
        if b < a:
            raise SystemExit("--day A..B needs A <= B")
        return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
    return [date.fromisoformat(args.day).isoformat()]


def _at_least_one(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _read_token(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SystemExit(f"cannot read token file {path}: {e.strerror}") from None


def cmd_run(args) -> None:
    import signal
    from .api import BackendClient
    from .crops import CropStore
    from .regroup_inputs import EarlierPolicy
    from .run import Guards, run_night
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    th, quality, policy = _point(args.point)
    if args.max_refs is not None:
        policy = replace(policy, max_refs=args.max_refs)
    if args.window_days is not None:
        policy = replace(policy, window_days=args.window_days)
    models = face_id = body_id = None
    if args.models:
        from .models import load_model_set
        models = load_model_set(args.models)
    else:
        face_id = _ids_from_cache(args.emb, "face", args.face_model)
        body_id = _ids_from_cache(args.emb, "body", args.body_model)
    store = CropStore(args.lan_crops, args.cdn_cache)

    def _term(signum, frame):  # systemd stops a unit with SIGTERM: finish the run as failed, then exit
        raise SystemExit(f"stopped by signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    failed = []
    for day in _run_days(args):
        try:
            run_night(client, int(args.facility), day, th=th, quality=quality, policy=policy, emb_root=args.emb,
                      out_dir=args.out, models=models, face_id=face_id, body_id=body_id, store=store,
                      tz_name=args.tz, dry_run=args.dry_run, guards=Guards(max_promote_share=args.max_promote_share),
                      keep_crops=args.keep_crops, vet=_vet(args), verify_root=getattr(args, "verify_root", None),
                      earlier=EarlierPolicy(nights=getattr(args, "earlier_nights", 0),
                                            test_runs=getattr(args, "earlier_test_runs", False)),
                      strangers_only=getattr(args, "strangers_only", False),
                      stranger_nights=getattr(args, "stranger_nights", 7))
        except Exception as e:  # one bad day must not stop the rest of a range; never echo the token
            print(f"[run] {args.facility} {day}: FAILED: {client.redact(f'{e.__class__.__name__}: {e}')}",
                  file=sys.stderr)
            failed.append(day)
    if failed:
        raise SystemExit(f"[run] failed day(s): {', '.join(failed)}")


def cmd_adj_sample(args) -> None:
    from .adjudicate import sample, write_sample
    ex = load_export(args.export, args.aliases)
    exclude = set()
    for p in args.exclude or []:
        with open(p, newline="", encoding="utf-8") as fh:
            exclude |= {r["sighting_id"] for r in csv.DictReader(fh)}
    days = args.days.split(",") if args.days else None
    only = None
    if args.named_by:
        named: set[str] = set()
        for p in args.named_by:
            with open(p, newline="", encoding="utf-8") as fh:
                named |= {r["sighting_id"] for r in csv.DictReader(fh)
                          if r.get("state") == "known" and str(r.get("human_labeled", "0")) in ("0", "")
                          and (args.relation is None or r.get("relation") == args.relation)}
        only = named
    elif args.relation:
        raise SystemExit("--relation needs --named-by")
    if args.norm_below is not None or args.norm_at_least is not None:
        if not (args.emb and args.face_model):
            raise SystemExit("--norm-below / --norm-at-least need --emb and --face-model")
        face_id = _ids_from_cache(args.emb, "face", args.face_model)
        ws = Workspace(ex, args.emb, face_id, None)
        lo = args.norm_at_least if args.norm_at_least is not None else float("-inf")
        hi = args.norm_below if args.norm_below is not None else float("inf")
        best: dict[str, float] = {}
        for d in (days or ex.days(args.facility)):
            ft = ws.face_table(args.facility, d)
            for sid, nrm in zip(ft.sighting_id, ft.norm):
                best[str(sid)] = max(best.get(str(sid), float("-inf")), float(nrm))
        band = {sid for sid, nrm in best.items() if lo <= nrm < hi}
        only = band if only is None else (only & band)
    rows = sample(ex, args.facility, args.n, seed=args.seed, days=days, exclude=exclude, only=only,
                  strata=args.strata)
    write_sample(rows, Path(args.out))
    print(f"[adjudicate] {len(rows)} sightings -> {args.out}; strata {dict(Counter(r.board_state + '/' + ('face' if r.crop_is_face else 'noface') for r in rows))}")


def cmd_adj_page(args) -> None:
    from .adjudicate import read_sample, write_page
    ex = load_export(args.export, args.aliases)
    ids = read_sample(Path(args.sample))
    write_page(ex, args.facility, ids, Path(args.out), set_id=Path(args.sample).stem,
               lan_root=Path(args.lan_crops) if args.lan_crops else None, copy_crops=args.copy_crops)
    print(f"[adjudicate] page with {len(ids)} items -> {args.out}")


def cmd_adj_score(args) -> None:
    from .adjudicate import read_answers, score
    ex = load_export(args.export, args.aliases)
    answers = read_answers(Path(args.answers))
    labels: dict[str, dict] = {}
    for p in args.labels:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                labels[r["sighting_id"]] = r
    res = score(ex, answers, labels)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_prune(args) -> None:
    from .crops import CropStore
    from .embed import prune
    n_c = CropStore(None, args.cdn_cache, fetch=False).prune_cdn(args.days) if args.cdn_cache else 0
    n_e = prune(args.emb, args.days) if args.emb else 0
    print(f"[prune] removed {n_c} cached crops, {n_e} embedding files older than {args.days} days")


def _refs_export(args):  # -> (export, answers given directly, backend context or None)
    """The export the reference pictures are picked from: the offline SQL export, or (``--from-backend``) the backend's
    own references over the reference window, with its staff labels that carry the reviewed mark as the answers."""
    if not args.from_backend:
        if not args.export or not args.answers:
            raise SystemExit("verify-refs needs --export and --answers, or --from-backend")
        return load_export(args.export, args.aliases), {}, None
    from .api import BackendClient, BackendError, export_from_backend
    from .pipeline import RefPolicy
    from .verify import reviewed_staff_answers
    if not args.backend or not args.token_file:
        raise SystemExit("--from-backend needs --backend and --token-file")
    days = _run_days(args)
    if len(days) != 1:
        raise SystemExit("--from-backend takes one --day")
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    window = args.window_days if args.window_days is not None else RefPolicy().window_days
    try:
        ex = export_from_backend(client, int(args.facility), days[0], window_days=window, tz_name=args.tz)
    except BackendError as e:
        raise SystemExit(client.redact(f"{e.__class__.__name__}: {e}")) from None
    return ex, reviewed_staff_answers(ex, str(args.facility)), (client, days[0])


def cmd_verify_refs(args) -> None:
    import numpy as np

    from .embed import load_face
    from .verify import add_board_references, load_removed, pick_references, write_refs
    ex, given, backend = _refs_export(args)
    removed = load_removed(Path(args.out).parent)  # pictures a reviewer removed (beside refs.json): never again
    exclude = set(args.exclude or []) | set(removed)
    face_id = _ids_from_cache(args.emb, "face", args.face_model)
    tables: dict = {}

    def one_face(s) -> bool:  # the uploaded picture (crop 0) shows exactly one face
        k = (s.facility_id, s.day)
        if k not in tables:
            tables[k] = load_face(Path(args.emb), face_id, *k)
        t = tables[k]
        rows = np.flatnonzero((t.sighting_id == s.sighting_id) & (t.crop_idx == 0))
        return len(rows) > 0 and all(t.n_faces[i] == 1 and t.second_ratio[i] == 0 for i in rows)

    def face_norm(sid: str, day: str):  # the cached face's raw feature norm: how good the face is
        k = (str(args.facility), day)
        if k not in tables:
            tables[k] = load_face(Path(args.emb), face_id, *k)
        t = tables[k]
        rows = np.flatnonzero((t.sighting_id == sid) & (t.crop_idx == 0))
        return float(t.norm[rows[0]]) if len(rows) else None

    refs = pick_references(ex, args.facility, [Path(f) for f in args.answers or []], one_face=one_face,
                           exclude=exclude, per_person=args.per_person, answers=given, quality=face_norm)
    if backend is not None:  # people nobody confirmed get pictures under the board's name, marked unconfirmed
        from datetime import date, timedelta

        from .api import BackendError
        client, day = backend
        pulled = {}
        for k in range(args.board_days):
            d = (date.fromisoformat(day) - timedelta(days=k)).isoformat()
            try:
                pulled[d] = client.pull_sightings(int(args.facility), d)[0]
            except (BackendError, OSError, ValueError) as e:
                print(f"[verify-refs] skipped {d}: could not pull it ({client.redact(str(e))})")
        add_board_references(refs, ex, str(args.facility), pulled, one_face=one_face, quality=face_norm,
                             per_person=args.per_person, exclude=exclude)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_refs(out, refs)  # whole or not at all; a much thinner rebuild keeps the old file
    except ValueError as e:
        raise SystemExit(f"[verify-refs] {e}") from None
    for p in refs["people"]:
        board = sum(1 for x in p["photos"] if not x.get("confirmed", True))
        print(f"[verify-refs] {p['key']}: {len(p['photos'])} picture(s) over {len({x['day'] for x in p['photos']})} day(s)"
              + (", all the board's name, not confirmed" if board else ""))
    print(f"[verify-refs] dropped: {refs['dropped']} ({len(removed)} picture(s) a reviewer removed are never picked)"
          f"\n[verify-refs] {len(refs.get('merged') or {})} merged id(s) count as the person they were merged into, "
          f"on every night's results\n[verify-refs] written to {out}")


def cmd_verify_build(args) -> None:
    from .verify import build_night
    for day in _run_days(args):
        build_night(Path(args.runs), Path(args.refs), Path(args.out), str(args.facility), day, n=args.n,
                    run_id=args.run_id, test_runs=getattr(args, "test_runs", False))


def cmd_act_build(args) -> None:
    from . import act
    from .api import BackendClient
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    failed = []
    days = _run_days(args)
    if args.back:  # yesterday and the days before it, newest first: a board waits for its footage, so a day is tried again
        from datetime import date, timedelta
        if args.day != "auto":
            raise SystemExit("--back goes with --day auto")
        days = [(date.fromisoformat(days[0]) - timedelta(days=k)).isoformat() for k in range(args.back + 1)]
    for day in days:
        try:
            act.build(client, Path(args.root), int(args.facility), day, n_per_board=args.n_per_board, tz_name=args.tz)
        except Exception as e:  # one bad day must not stop the rest of a range; never echo the token
            print(f"[act-build] {args.facility} {day}: FAILED: {client.redact(f'{e.__class__.__name__}: {e}')}",
                  file=sys.stderr)
            failed.append(day)
    if failed:
        raise SystemExit(f"[act-build] failed day(s): {', '.join(failed)}")


def cmd_follow_build(args, make_follower=None, busy=None) -> None:
    """``make_follower`` and ``busy`` (tests only) stand in for SAM 3 and the GPU check."""
    import signal
    from . import follow
    from .api import BackendClient
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    days = _run_days(args)
    if args.back:
        from datetime import date, timedelta
        if args.day != "auto":
            raise SystemExit("--back goes with --day auto")
        days = [(date.fromisoformat(days[0]) - timedelta(days=k)).isoformat() for k in range(args.back + 1)]
    if make_follower is None:
        def make_follower(scratch):
            from .follow_trial import Sam3Follower
            return Sam3Follower(args.weights, args.imgsz, True, scratch)
    if busy is None:
        def busy():
            others = follow.gpu_others(args.busy_mib)
            return others is None or others[0] > 0   # cannot tell = do not risk running beside another job

    def on_term(*_):
        raise follow.Stop()

    for sig in (signal.SIGTERM, signal.SIGHUP):   # `timeout`, and a terminal that closed: the scratch folder is cleaned up
        signal.signal(sig, on_term)
    try:
        follow.build(client, Path(args.root), int(args.facility), days, make_follower, scratch=Path(args.scratch),
                     minutes=args.minutes, max_file_bytes=int(args.max_file_gb * 2 ** 30),
                     max_total_bytes=args.max_total_gb * 2 ** 30, imgsz=args.imgsz, busy=busy)
    except follow.Stop:
        raise SystemExit("[follow-build] stopped by a signal; units not finished are tried again on the next run") from None
    except Exception as e:  # never echo the token
        raise SystemExit(f"[follow-build] FAILED: {client.redact(f'{e.__class__.__name__}: {e}')}") from None


def cmd_corrections(args) -> None:
    from .corrections import update_list
    for day in _run_days(args):
        update_list(Path(args.runs), Path(args.verify_root), str(args.facility), day)


def cmd_verify_serve(args) -> None:
    from .verify import serve
    kw = {"bind": args.bind}
    if args.follow_dir:
        kw["follow_dir"] = Path(args.follow_dir)
    try:
        serve(Path(args.root), args.port, **kw)
    except ValueError as e:  # the gap check's folder is not private, or lies inside the root
        raise SystemExit(f"[verify-serve] {e}") from None


def cmd_follow_check_build(args) -> None:
    from . import follow_check
    from .api import BackendClient
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    try:
        follow_check.build(client, Path(args.dir), int(args.facility), seed=args.seed,
                           root=Path(args.root) if args.root else None, final=args.final_reading)
    except ValueError as e:
        raise SystemExit(f"[follow-check-build] nothing written: {e}") from None
    except Exception as e:  # never echo the token
        raise SystemExit(f"[follow-check-build] FAILED, nothing written: {client.redact(f'{e.__class__.__name__}: {e}')}") from None


def cmd_newpeople_build(args) -> None:
    from . import newpeople_page
    from .api import BackendClient
    try:
        client = BackendClient(args.backend, _read_token(args.token_file))
    except ValueError as e:  # the message never contains the token
        raise SystemExit(str(e)) from None
    day = _run_days(args)[-1]
    try:
        preview = newpeople_page.build_preview(client, str(args.facility), day, nights=args.nights, runs_dir=Path(args.runs),
                                               emb_root=Path(args.emb), tz_name=args.tz, test_runs=args.test_runs)
        out = newpeople_page.write_preview(Path(args.verify_root), preview)
    except Exception as e:  # never echo the token
        raise SystemExit(f"[newpeople-build] FAILED: {client.redact(f'{e.__class__.__name__}: {e}')}") from None
    for r in preview["night_reports"]:
        print(f"[newpeople-build] {r['day']}: {r['status']}, {r['candidates']} candidate(s)")
    pictures = sum(g["n_seeds"] + g["n_grown"] for g in preview["groups"])
    print(f"[newpeople-build] {len(preview['groups'])} group(s) holding {pictures} picture(s); staff-confirmed listed "
          f"pictures tested {preview['leak'][0]}, of which {preview['leak'][1]} would join a group\n"
          f"[newpeople-build] written to {out}")


def cmd_newpeople_confirm(args) -> None:
    from . import strangers
    try:
        rep = strangers.confirm(Path(args.verify_root), facility=str(args.facility), runs_dir=Path(args.runs),
                                emb_root=Path(args.emb), test_runs=args.test_runs, dry_run=args.dry_run)
    except ValueError as e:
        raise SystemExit(f"[newpeople-confirm] FAILED, nothing written: {e}") from None
    for p in rep["people"]:  # ids are shown as their last 4 characters
        print(f"[newpeople-confirm] ...{p['id_tail']} ({p['what']}): group(s) {', '.join(str(g) for g in p['groups'])}: "
              f"{p['seeds']} picture(s), {p['left_out']} left out")
    for x in rep["skipped"]:
        print(f"[newpeople-confirm] skipped group(s) {', '.join(str(g) for g in x['groups'])}: {x['why']}")
    for t in rep["withdrawn"]:
        print(f"[newpeople-confirm] withdrawn ...{t}")
    print(f"[newpeople-confirm] build {rep['built_at']}: {len(rep['people'])} person(s), {len(rep['skipped'])} skipped, "
          f"{len(rep['withdrawn'])} withdrawn; "
          + ("written" if rep["written"] else "nothing written" + (" (dry run)" if args.dry_run else "")))


def cmd_newpeople_report(args) -> None:
    from datetime import date, timedelta

    from . import strangers
    last = date.fromisoformat(_run_days(args)[-1])
    days = [(last - timedelta(days=k)).isoformat() for k in range(args.days - 1, -1, -1)]
    for line in strangers.report(Path(args.runs), str(args.facility), days):
        print(f"[newpeople-report] {line}")


def cmd_quality_report(args) -> None:
    from .quality_report import report
    ex = load_export(args.export, args.aliases)
    face_id = _ids_from_cache(args.emb, "face", args.face_model)
    ws = Workspace(ex, args.emb, face_id, None, QualityPolicy.from_file(args.quality))
    days = args.days.split(",") if args.days else ex.days(args.facility)
    report(ws, args.facility, days, bins=args.bins, far=args.far, max_faces=args.max_faces,
           out_csv=Path(args.out) if args.out else None)


def cmd_inspect(args) -> None:
    from .inspect_tool import inspect
    ex = load_export(args.export, args.aliases)
    face_id = _ids_from_cache(args.emb, "face", args.face_model)
    th, quality, policy = _thresholds(args), QualityPolicy.from_file(args.quality), RefPolicy()
    if args.point:
        pt = json.loads(Path(args.point).read_text(encoding="utf-8"))
        th = strict_replace(Thresholds(), pt["thresholds"], "Thresholds")
        quality = strict_replace(QualityPolicy(), pt.get("quality", {}), "QualityPolicy")
        policy = strict_replace(policy, pt.get("ref_policy", {}), "RefPolicy")
    ws = Workspace(ex, args.emb, face_id, None, quality)
    inspect(ws, args.facility, [x.strip() for x in args.sightings.split(",") if x.strip()], th, policy,
            refs_mode=args.refs_mode)


def cmd_doctor(args) -> None:
    import platform
    print(f"python {platform.python_version()} on {platform.platform()}")
    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:
                print(f"onnxruntime preload_dlls: {e}")
        prov = ort.get_available_providers()
        print(f"onnxruntime {ort.__version__}: providers {prov}")
        if "CUDAExecutionProvider" not in prov:
            print("  WARNING: no CUDAExecutionProvider - ONNX models will run on CPU (install onnxruntime-gpu)")
    except ImportError:
        print("onnxruntime: not installed (pip install -e '.[onnx]')")
    try:
        import torch
        print(f"torch {torch.__version__}: cuda available={torch.cuda.is_available()}"
              + (f", device {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except ImportError:
        print("torch: not installed (only needed for hf_vision body models: pip install -e '.[hf]')")
    import os
    print(f"HF_HOME={os.environ.get('HF_HOME', '(unset: models download to ~/.cache/huggingface)')}")
    if args.models:
        from .models import load_model_set
        ms = load_model_set(args.models)
        for part in ("face_detector", "face", "body"):
            m = getattr(ms, part)
            if m is None:
                print(f"{part}: -")
                continue
            sess = getattr(m, "session", None)
            where = sess.get_providers()[0] if sess is not None else getattr(m, "device", "?")
            print(f"{part}: {m.model_id}  [{where}]")
        print(f"face model id: {ms.face_id}\nbody model id: {ms.body_id}")
        import numpy as np
        rng = np.random.default_rng(0)
        if ms.face is not None:
            faces = [(rng.random((112, 112, 3)) * 255).astype(np.uint8) for _ in range(5)]
            batched = ms.face.embed(faces)
            single = np.concatenate([ms.face.embed([f]) for f in faces])
            print(f"face batched vs one-by-one: max |diff| = {float(np.abs(batched - single).max()):.2e}, "
                  f"min cosine = {float((batched * single).sum(1).min()):.6f}  (fine: max |diff| below 1e-3 and min "
                  f"cosine >= 0.9999; GPU kernels differ by batch size, measured 1.7e-4 on gpu-ubun 2026-11-04)")
        if ms.body is not None:
            crops = [(rng.random((256, 128, 3)) * 255).astype(np.uint8) for _ in range(5)]
            batched = ms.body.embed(crops)
            single = np.concatenate([ms.body.embed([c]) for c in crops])
            print(f"body batched vs one-by-one: min cosine = {float((batched * single).sum(1).min()):.6f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vbb-reid-server", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, emb=True, export_required=True):
        sp.add_argument("--export", required=export_required, help="folder with the export CSVs")
        sp.add_argument("--aliases", help="person_id,human[,name] CSV (same human across facilities)")
        if emb:
            sp.add_argument("--emb", required=True, help="embedding cache root")

    sp = sub.add_parser("summary")
    common(sp, emb=False)
    sp.set_defaults(fn=cmd_summary)

    sp = sub.add_parser("embed")
    common(sp)
    sp.add_argument("--models", required=True, help="model config JSON")
    sp.add_argument("--facility", nargs="+", required=True)
    sp.add_argument("--days", help="comma list; default every day in the export")
    sp.add_argument("--lan-crops", help="root of rsynced board crops (<did>/<day>/<sid>/<idx>.jpg)")
    sp.add_argument("--cdn-cache", help="where CDN crops are cached")
    sp.add_argument("--no-fetch", action="store_true", help="never download; use caches only")
    sp.add_argument("--refresh", action="store_true", help="re-embed days already in the cache")
    sp.set_defaults(fn=cmd_embed)

    sp = sub.add_parser("eval")
    common(sp)
    sp.add_argument("--facility", nargs="+", required=True)
    sp.add_argument("--face-model", help="cached face model (slug or substring of its id)")
    sp.add_argument("--body-model", help="cached body model (slug or substring)")
    sp.add_argument("--setup", help="name for this setup in the curve file")
    sp.add_argument("--refs-mode", nargs="+", default=["temporal", "lodo"], choices=["temporal", "lodo"])
    sp.add_argument("--grid", help="'quick' or a JSON file {param: [values]}")
    sp.add_argument("--thresholds", help="JSON with base Thresholds overrides")
    sp.add_argument("--quality", help="JSON QualityPolicy overrides (applied when the cache is read)")
    sp.add_argument("--window-days", type=int, default=60)
    sp.add_argument("--ref-q-min", type=float, default=0.40)
    sp.add_argument("--max-refs", type=int, default=300)
    sp.add_argument("--ref-min-norm", type=float, default=0.0, help="reference faces need this raw feature norm")
    sp.add_argument("--ref-two-face-ratio", type=float, default=None,
                    help="skip reference crops with a second face at least this share of the chosen one")
    sp.add_argument("--min-precision-lo", type=float, default=0.99,
                    help="gate: lower bound (day bootstrap AND exact binomial) on precision")
    sp.add_argument("--max-loo-fa", type=float, default=0.005,
                    help="gate: upper bound on the leave-one-person-out false-accept rate")
    sp.add_argument("--min-labeled", type=int, default=50, help="gate: minimum labels the machine gave")
    sp.add_argument("--fix", action="append", metavar="KEY=VALUE",
                    help="choose the operating point only among rows with this setting (repeatable), "
                         "e.g. --fix two_face_ratio=0.25 --fix min_face_norm=14")
    sp.add_argument("--gate", choices=["promote", "all"], default="promote",
                    help="gate on promotions (what v1 shows) or on every labeled target")
    sp.add_argument("--no-loo", action="store_true")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("shadow")
    common(sp)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--days")
    sp.add_argument("--face-model")
    sp.add_argument("--body-model")
    sp.add_argument("--point", help="point_<facility>_<mode>.json written by eval (thresholds, quality, reference policy)")
    sp.add_argument("--thresholds", help="JSON with Thresholds (instead of --point)")
    sp.add_argument("--quality", help="JSON QualityPolicy overrides (instead of --point)")
    sp.add_argument("--window-days", type=int)
    sp.add_argument("--ref-q-min", type=float)
    sp.add_argument("--max-refs", type=int)
    sp.add_argument("--ref-min-norm", type=float)
    sp.add_argument("--ref-two-face-ratio", type=float)
    sp.add_argument("--labels-until", choices=["run", "all"], default="run",
                    help="run (default): only labels that existed at that night's run; all: every label in the "
                         "export (debugging only - it leaks the future)")
    sp.add_argument("--roster-only-refs", action="store_true",
                    help="decide as production does: no alias file (ids folded through merges only) and only labels "
                         "of this facility's own roster; the labels file still reports alias keys for scoring")
    sp.add_argument("--setup")
    sp.add_argument("--label-check", nargs="?", const="default", default="default",
                    help="learn only from renamed pictures someone looked at (vetting.py, owner 2026-11-11/12): on by "
                         "default; optional JSON of VetPolicy overrides")
    sp.add_argument("--no-label-check", dest="label_check", action="store_const", const=None,
                    help="learn from every renamed picture, as before 0.2.4 (the comparison arm of a replay)")
    sp.add_argument("--verify-root", help="check page root: refs.json and each finished night's answers settle the "
                                          "pictures they cover")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_shadow)

    sp = sub.add_parser("run", help="production run against the backend's /worker API (Phase B)")
    sp.add_argument("--backend", required=True, help="device backend base URL, e.g. https://host/api")
    sp.add_argument("--token-file", required=True,
                    help="file holding the worker token (mode 600); never pass the token on the command line")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="auto (yesterday, facility time), YYYY-MM-DD, or A..B")
    sp.add_argument("--tz", default="Asia/Shanghai", help="the facility's time zone; the backend's must match")
    sp.add_argument("--point", required=True, help="operating point JSON (thresholds, quality, reference policy)")
    sp.add_argument("--models", help="model config JSON; embeds what the cache lacks (omit to use the cache only)")
    sp.add_argument("--face-model", help="cached face model (without --models)")
    sp.add_argument("--body-model", help="cached body model (without --models)")
    sp.add_argument("--emb", required=True, help="embedding cache root")
    sp.add_argument("--cdn-cache", required=True,
                    help="the run's OWN crop folder (crops are deleted afterwards; never the Phase A cache)")
    sp.add_argument("--lan-crops", help="LAN crop copies from the test boards")
    sp.add_argument("--out", required=True, help="folder for the run's local CSV/JSON")
    sp.add_argument("--max-refs", type=int)
    sp.add_argument("--window-days", type=int)
    sp.add_argument("--dry-run", action="store_true",
                    help="pull and decide, write the local files, register and push nothing")
    sp.add_argument("--max-promote-share", type=float,
                    help="guard: promotions / sightings above this are reported as a guard failure (the worker never "
                         "activates; activation is on the app host)")
    sp.add_argument("--keep-crops", action="store_true", help="keep the downloaded crops (debugging)")
    sp.add_argument("--earlier-nights", type=int, default=0,
                    help="top up people with few pictures tonight from the earlier nights' names of the nightly job "
                         "(look back this many nights; default 0 = off: only human-checked pictures are examples)")
    sp.add_argument("--earlier-test-runs", action="store_true",
                    help="also read dry runs as earlier nights (DHW's test line, where every run is a dry run)")
    sp.add_argument("--label-check", nargs="?", const="default", default="default",
                    help="learn only from renamed pictures someone looked at (vetting.py, owner 2026-11-11/12): on by "
                         "default; optional JSON of VetPolicy overrides")
    sp.add_argument("--no-label-check", dest="label_check", action="store_const", const=None,
                    help="learn from every renamed picture, as before 0.2.4 (the comparison arm of a replay)")
    sp.add_argument("--verify-root", help="check page root: refs.json and each finished night's answers settle the "
                                          "pictures they cover; its newpeople/strangers.json (newpeople-confirm) turns "
                                          "on the confirmed strangers' labels")
    sp.add_argument("--strangers-only", action="store_true",
                    help="push only the confirmed strangers' rows; the names are still decided and written to the local "
                         "files but stay on this box (a dry run still pushes nothing)")
    sp.add_argument("--stranger-nights", type=_at_least_one, default=7,
                    help="how many nights up to --day the strangers' labels read (default 7, at least 1)")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("adjudicate-sample")
    common(sp, emb=False)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--n", type=int, default=300)
    sp.add_argument("--days")
    sp.add_argument("--seed", type=int, default=20261103)
    sp.add_argument("--exclude", nargs="*", help="earlier sample CSVs to skip")
    sp.add_argument("--named-by", nargs="*", help="only sightings these shadow labels CSVs named (state=known)")
    sp.add_argument("--relation", choices=["promote", "agree"], help="with --named-by: only new names / only agreements")
    sp.add_argument("--strata", choices=["board", "none"], default="board",
                    help="board: equal share per board state x face/no-face; none: uniform over the pool")
    sp.add_argument("--norm-below", type=float, help="only sightings whose best face has a raw norm below this")
    sp.add_argument("--norm-at-least", type=float, help="only sightings whose best face has a raw norm at least this")
    sp.add_argument("--emb", help="embedding cache (for the norm filters)")
    sp.add_argument("--face-model", help="cached face model (for the norm filters)")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_adj_sample)

    sp = sub.add_parser("adjudicate-page")
    common(sp, emb=False)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--sample", required=True)
    sp.add_argument("--lan-crops")
    sp.add_argument("--copy-crops", action="store_true",
                    help="copy the LAN crops next to the page (relative links; the folder can be moved)")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_adj_page)

    sp = sub.add_parser("adjudicate-score")
    common(sp, emb=False)
    sp.add_argument("--answers", required=True)
    sp.add_argument("--labels", nargs="+", required=True, help="shadow labels CSV(s)")
    sp.set_defaults(fn=cmd_adj_score)

    sp = sub.add_parser("quality-report")
    common(sp)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--days", help="comma list; default every day in the export")
    sp.add_argument("--face-model", required=True, help="cached face model (slug or substring)")
    sp.add_argument("--quality", help="JSON QualityPolicy overrides for the qf rows")
    sp.add_argument("--bins", type=int, default=5)
    sp.add_argument("--far", type=float, default=1e-3)
    sp.add_argument("--max-faces", type=int, default=4000)
    sp.add_argument("--out", help="CSV of the table")
    sp.set_defaults(fn=cmd_quality_report)

    sp = sub.add_parser("inspect", help="every measure, reference status and face score of given sightings")
    common(sp)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--sightings", required=True, help="comma list of sighting ids")
    sp.add_argument("--face-model", required=True)
    sp.add_argument("--point")
    sp.add_argument("--thresholds")
    sp.add_argument("--quality")
    sp.add_argument("--refs-mode", choices=["temporal", "lodo"], default="temporal")
    sp.set_defaults(fn=cmd_inspect)

    sp = sub.add_parser("verify-refs", help="reference pictures per person for the verification page (once)")
    common(sp, export_required=False)
    sp.add_argument("--facility", required=True)
    sp.add_argument("--face-model", required=True, help="cached face model (slug or substring), for the one-face check")
    sp.add_argument("--answers", nargs="+",
                    help="answers given one picture at a time: adjudication CSVs or a review page's marks.json "
                         "(needed with --export, not with --from-backend)")
    sp.add_argument("--from-backend", action="store_true",
                    help="pick from the backend instead of --export/--answers: its staff labels with the reviewed mark "
                         "are the answers (DHW has no offline export)")
    sp.add_argument("--backend", help="with --from-backend: device backend base URL")
    sp.add_argument("--token-file", help="with --from-backend: the worker token file (mode 600)")
    sp.add_argument("--day", default="auto", help="with --from-backend: the day the reference window ends on")
    sp.add_argument("--tz", default="Asia/Shanghai", help="with --from-backend: the facility's time zone")
    sp.add_argument("--window-days", type=int,
                    help="with --from-backend: how far back to look (default: the run's reference window, 60)")
    sp.add_argument("--board-days", type=int, default=14,
                    help="with --from-backend: a person with no confirmed picture gets the board's own pictures of "
                         "them from this many days up to --day (default 14: the face cache's retention)")
    sp.add_argument("--exclude", nargs="*", help="sighting ids never to show as a reference")
    sp.add_argument("--per-person", type=int, default=6)
    sp.add_argument("--out", required=True, help="refs.json")
    sp.set_defaults(fn=cmd_verify_refs)

    sp = sub.add_parser("verify-build", help="draw a night's sample for the verification page (nightly, after run)")
    sp.add_argument("--runs", required=True, help="the run's --out folder")
    sp.add_argument("--refs", required=True, help="refs.json from verify-refs")
    sp.add_argument("--out", required=True, help="verification root (one folder per night)")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="auto (yesterday, facility time), YYYY-MM-DD, or A..B")
    sp.add_argument("--tz", default="Asia/Shanghai")
    sp.add_argument("--n", type=int, default=20)
    sp.add_argument("--run-id", help="this run instead of the newest non-dry one (one day only)")
    sp.add_argument("--test-runs", action="store_true",
                    help="draw from the newest DRY run of the night (DHW's test line) instead of the newest real one")
    sp.set_defaults(fn=cmd_verify_build)

    sp = sub.add_parser("act-build", help="draw a day's sample of camera-seen activities, one unit per board, for the "
                                          "activity check page (every morning, after the boards' night uploads)")
    sp.add_argument("--backend", required=True, help="device backend base URL, e.g. https://host/api")
    sp.add_argument("--token-file", required=True,
                    help="file holding the worker token (mode 600); never pass the token on the command line")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="auto (yesterday, facility time), YYYY-MM-DD, or A..B")
    sp.add_argument("--tz", default="Asia/Shanghai", help="the facility's time zone")
    sp.add_argument("--n-per-board", type=int, default=20, help="activities drawn per board (default 20)")
    sp.add_argument("--back", type=int, default=0,
                    help="with --day auto: also the N days before yesterday (a board whose footage is not up is drawn on a later run)")
    sp.add_argument("--root", default=os.path.join(os.environ.get("VBB_RUN_ROOT", "/vmdata/vbb_eval/vbb_run"), "verify"),
                    help="verification root (the one verify-serve serves); the night goes to <root>/act/<facility>_<day>")
    sp.set_defaults(fn=cmd_act_build)

    sp = sub.add_parser("follow-build", help="blue boxes for the activity check (#80): SAM 3 follows the person across the "
                                             "red box's gaps in each unit not answered yet (every morning, after act-build)")
    sp.add_argument("--backend", required=True, help="device backend base URL, e.g. https://host/api")
    sp.add_argument("--token-file", required=True,
                    help="file holding the worker token (mode 600); never pass the token on the command line")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="auto (yesterday, facility time), YYYY-MM-DD, or A..B")
    sp.add_argument("--tz", default="Asia/Shanghai", help="the facility's time zone")
    sp.add_argument("--back", type=int, default=0, help="with --day auto: also the N days before yesterday")
    sp.add_argument("--root", default=os.path.join(os.environ.get("VBB_RUN_ROOT", "/vmdata/vbb_eval/vbb_run"), "verify"),
                    help="verification root (the one verify-serve serves)")
    sp.add_argument("--minutes", type=float, default=60, help="no new unit or recording is begun after this long")
    sp.add_argument("--max-total-gb", type=float, default=8.0, help="no recording is fetched once this much was downloaded")
    sp.add_argument("--max-file-gb", type=float, default=4.0, help="a recording larger than this is left out")
    sp.add_argument("--busy-mib", type=int, default=500, help="another program holding this much GPU memory is using it")
    sp.add_argument("--weights", default="/home/dosomi/dev/ReID/models/sam3/sam3.pt")
    sp.add_argument("--imgsz", type=int, default=1008, help="the follower's picture size (1008, as hand-checked)")
    sp.add_argument("--scratch", default="/tmp/act_follow", help="where each recording is kept while it is followed")
    sp.set_defaults(fn=cmd_follow_build)

    sp = sub.add_parser("corrections", help="add a night to the correction list (nightly, after verify-build)")
    sp.add_argument("--runs", required=True, help="the run's --out folder")
    sp.add_argument("--verify-root", required=True, help="verification root; the list is <root>/corrections/list.json")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="auto (yesterday, facility time), YYYY-MM-DD, or A..B")
    sp.add_argument("--tz", default="Asia/Shanghai")
    sp.set_defaults(fn=cmd_corrections)

    sp = sub.add_parser("verify-serve", help="the verification page, the correction list's batch review and the activity "
                                             "check (/act) on 127.0.0.1, for an ssh tunnel")
    sp.add_argument("--root", required=True, help="verification root")
    sp.add_argument("--port", type=int, default=8770)
    sp.add_argument("--bind", default="127.0.0.1", help="the address to listen on: 127.0.0.1 (ssh tunnel), or the box's "
                    "office address for anyone on that network, with no login (owner 2026-11-23)")
    sp.add_argument("--follow-dir", help="also serve the gap check (/follow) from this private folder (mode 700, outside "
                    "--root), where follow-check-build wrote its list")
    sp.set_defaults(fn=cmd_verify_serve)

    sp = sub.add_parser("follow-check-build", help="the gap check's list (#69): picks gaps from follow_trial's saved boxes "
                                                   "in the private folder and finds their recordings; once")
    sp.add_argument("--backend", required=True, help="device backend base URL, e.g. https://host/api")
    sp.add_argument("--token-file", required=True,
                    help="file holding the worker token (mode 600); never pass the token on the command line")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--dir", required=True, help="the private folder (mode 700) holding follow_boxes_*.json")
    sp.add_argument("--seed", default="1", help="the random draw's and the order's seed (default 1)")
    sp.add_argument("--root", default=os.path.join(os.environ.get("VBB_RUN_ROOT", "/vmdata/vbb_eval/vbb_run"), "verify"),
                    help="the page's root: the folder must not lie inside it")
    sp.add_argument("--final-reading", action="store_true",
                    help="the final reading's list (#78): only the days kept for it, 4 gaps per length at random, only the "
                         "boxes the activity check would draw")
    sp.set_defaults(fn=cmd_follow_check_build)

    sp = sub.add_parser("newpeople-build", help="a preview of possible unregistered people (#149): groups of clear unnamed "
                                                "faces that look like nobody on the list, for the /new page; by hand")
    sp.add_argument("--backend", required=True, help="device backend base URL, e.g. https://host/api")
    sp.add_argument("--token-file", required=True,
                    help="file holding the worker token (mode 600); never pass the token on the command line")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--emb", required=True, help="embedding cache root")
    sp.add_argument("--runs", required=True, help="the nightly run's --out folder (run and label files)")
    sp.add_argument("--verify-root", required=True, help="verification root; the preview goes to <root>/newpeople/")
    sp.add_argument("--day", default="auto", help="the last night: auto (yesterday, facility time) or YYYY-MM-DD (a range "
                                                  "A..B gives its last day)")
    sp.add_argument("--tz", default="Asia/Shanghai", help="the facility's time zone")
    sp.add_argument("--nights", type=int, default=7, help="how many nights up to --day are read (default 7)")
    sp.add_argument("--test-runs", action="store_true",
                    help="read dry runs as the nights' runs (DHW's test line, where every run is a dry run)")
    sp.set_defaults(fn=cmd_newpeople_build)

    sp = sub.add_parser("newpeople-confirm", help="fix an id for each new person a reviewer confirmed on the /new page "
                                                  "(#175): writes <verify root>/newpeople/strangers.json; by hand")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--emb", required=True, help="embedding cache root")
    sp.add_argument("--runs", required=True, help="the nightly run's --out folder (run and label files)")
    sp.add_argument("--verify-root", required=True,
                    help="verification root; reads <root>/newpeople/preview.json and marks.json")
    sp.add_argument("--test-runs", action="store_true",
                    help="read dry runs as the nights' runs (DHW's test line, where every run is a dry run)")
    sp.add_argument("--dry-run", action="store_true", help="work it out and print it, write nothing")
    sp.set_defaults(fn=cmd_newpeople_confirm)

    sp = sub.add_parser("newpeople-report", help="what the nightly run gave the confirmed strangers over the last nights "
                                                 "(#175): counts only")
    sp.add_argument("--runs", required=True, help="the nightly run's --out folder")
    sp.add_argument("--facility", required=True)
    sp.add_argument("--day", default="auto", help="the last night: auto (yesterday, facility time) or YYYY-MM-DD (a range "
                                                  "A..B gives its last day)")
    sp.add_argument("--tz", default="Asia/Shanghai", help="the facility's time zone")
    sp.add_argument("--days", type=_at_least_one, default=7, help="how many nights ending at --day (default 7)")
    sp.set_defaults(fn=cmd_newpeople_report)

    sp = sub.add_parser("doctor")
    sp.add_argument("--models", help="model config JSON to load as a test")
    sp.set_defaults(fn=cmd_doctor)

    sp = sub.add_parser("prune")
    sp.add_argument("--emb")
    sp.add_argument("--cdn-cache")
    sp.add_argument("--days", type=float, default=14.0)
    sp.set_defaults(fn=cmd_prune)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
