#!/bin/bash
# Nightly machine-label run on gpu-ubun (owner 2026-11-05: 01:00, facility time).
# Labels stay inactive: the worker never activates. Extra arguments go to `run`, so
#   scripts/nightly_run.sh --day 2026-11-02 --dry-run
# tests the same path the nightly job uses. On failure it appends a line to $ROOT/FAILED.
#
# VBB_RUN_TEST=1 is DHW's test line (plan decision 38, W5): a dry run that reads earlier test runs
# (--dry-run --earlier-test-runs), then the check page drawn from that dry run (verify-build --test-runs),
# and no correction list. Nothing is pushed. Install it, with its own ROOT/token/facility, only on the owner's say.
# VBB_RUN_STRANGERS_ONLY=1, together with VBB_RUN_TEST=1 (and only then), makes that test line run
# `--strangers-only --earlier-test-runs` instead: it pushes just the confirmed strangers' rows (#175), the names stay
# on the box. That run is not a dry run, so its check page is drawn without --test-runs (verify-build takes either the
# dry runs or the others, never both). Without VBB_RUN_TEST=1 the variable changes nothing.
set -u

CODE="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VBB_RUN_VENV:-/home/dosomi/dev/ReID/.venv}"
ROOT="${VBB_RUN_ROOT:-/vmdata/vbb_eval/vbb_run}"
MAX_TIME="${VBB_RUN_MAX_TIME:-3h}"  # a hung run must not hold the lock for every later night
FACILITY="${VBB_RUN_FACILITY:-3}"
BACKEND="${VBB_RUN_BACKEND:-https://vbb.yuexingren.cn}"
TOKEN_FILE="${VBB_RUN_TOKEN_FILE:-$HOME/.config/vbb_reid_server/worker.token}"
POINT="${VBB_RUN_POINT:-/vmdata/vbb_eval/out/v015/eval_v4_refs50/point_3_temporal.json}"
MODELS="${VBB_RUN_MODELS:-/vmdata/vbb_eval/models/buffalo_l_face.json}"
TEST_LINE="${VBB_RUN_TEST:-0}"
STRANGERS_ONLY="${VBB_RUN_STRANGERS_ONLY:-0}"  # 1 (with VBB_RUN_TEST=1): the test line pushes only the confirmed strangers
REFS_REBUILD="${VBB_RUN_REFS_REBUILD:-0}"   # 1: rebuild the check page's reference pictures every night (DHW)
REFS_FACE_MODEL="${VBB_REFS_FACE_MODEL:-}"  # the cached face model those pictures are checked with (verify-refs)
RUN_ARGS=()
VERIFY_ARGS=()
if [ "$TEST_LINE" = "1" ]; then
  if [ "$STRANGERS_ONLY" = "1" ]; then
    RUN_ARGS=(--strangers-only --earlier-test-runs)
  else
    RUN_ARGS=(--dry-run --earlier-test-runs)
    VERIFY_ARGS=(--test-runs)
  fi
fi

# Keep the token, the labels and customers' crops off any proxy the login shell configures.
BYPASS="vbb.yuexingren.cn,upvbbv.yuexingren.cn"
export no_proxy="$BYPASS${no_proxy:+,$no_proxy}"
export NO_PROXY="$BYPASS${NO_PROXY:+,$NO_PROXY}"
export HF_HOME="${HF_HOME:-/vmdata/vbb_eval/hf}"

# $ROOT is unusable here, so the failure is recorded in the home folder instead.
if ! mkdir -p "$ROOT/logs" "$ROOT/emb" "$ROOT/cdn" "$ROOT/runs"; then
  echo "$(date -Iseconds) cannot create $ROOT" >> "$HOME/vbb_run_FAILED"
  exit 73
fi

exec 9>"$ROOT/nightly.lock"
if ! flock -n 9; then
  echo "$(date -Iseconds) another run holds the lock" >> "$ROOT/FAILED"
  exit 75
fi

LOG="$ROOT/logs/$(date +%Y%m%d-%H%M%S).log"
cd "$CODE" || exit 1
timeout --kill-after=5m "$MAX_TIME" "$VENV/bin/vbb-reid-server" run \
  --backend "$BACKEND" --token-file "$TOKEN_FILE" --facility "$FACILITY" --day auto \
  --point "$POINT" --models "$MODELS" \
  --emb "$ROOT/emb" --cdn-cache "$ROOT/cdn" --out "$ROOT/runs" --verify-root "$ROOT/verify" \
  ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} "$@" >> "$LOG" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "$(date -Iseconds) rc=$rc log=$LOG" >> "$ROOT/FAILED"
fi

REFS="${VBB_VERIFY_REFS:-$ROOT/verify/refs.json}"

# Reference pictures, rebuilt every night where asked (owner 2026-12-09, plan decision 40): from the backend's staff
# labels someone looked at, so a picture a reviewer removed is refilled and new confirmations come in. Before the
# draw, so tonight's sample shows them. verify-refs keeps the old file when the new one is much thinner; a failure is
# recorded and tonight's draw uses the old file. office-linaro's come from the owner's answer files: by hand only.
if [ "$rc" -eq 0 ] && [ "$#" -eq 0 ] && [ "$REFS_REBUILD" = "1" ]; then
  if [ -z "$REFS_FACE_MODEL" ]; then
    echo "$(date -Iseconds) verify-refs skipped: VBB_REFS_FACE_MODEL is not set log=$LOG" >> "$ROOT/FAILED"
  else
    timeout --kill-after=1m 30m "$VENV/bin/vbb-reid-server" verify-refs --from-backend --backend "$BACKEND" \
      --token-file "$TOKEN_FILE" --facility "$FACILITY" --day auto --emb "$ROOT/emb" \
      --face-model "$REFS_FACE_MODEL" --out "$REFS" >> "$LOG" 2>&1 \
      || echo "$(date -Iseconds) verify-refs failed log=$LOG" >> "$ROOT/FAILED"
  fi
fi

# Verification page: draw tonight's sample once the run is done (skipped for a dry run, an extra-argument
# run, or when no reference file exists). Its failure is recorded but does not change the run's exit code.
if [ "$rc" -eq 0 ] && [ "$#" -eq 0 ] && [ -f "$REFS" ]; then
  "$VENV/bin/vbb-reid-server" verify-build --runs "$ROOT/runs" --refs "$REFS" --out "$ROOT/verify" \
    --facility "$FACILITY" --day auto ${VERIFY_ARGS[@]+"${VERIFY_ARGS[@]}"} >> "$LOG" 2>&1 \
    || echo "$(date -Iseconds) verify-build failed log=$LOG" >> "$ROOT/FAILED"
fi

# Correction list (owner 2026-11-13, corrections.py): tonight's pictures the machine names differently from a name
# nobody confirmed. After the check page, so tonight's sample stays off the list until it's answered; when the
# check page is in use and wasn't drawn, the list waits for it. Same skips as the check page, same failure record.
if [ "$rc" -eq 0 ] && [ "$#" -eq 0 ] && [ "$TEST_LINE" != "1" ]; then
  "$VENV/bin/vbb-reid-server" corrections --runs "$ROOT/runs" --verify-root "$ROOT/verify" \
    --facility "$FACILITY" --day auto >> "$LOG" 2>&1 \
    || echo "$(date -Iseconds) corrections failed log=$LOG" >> "$ROOT/FAILED"
fi
find "$ROOT/logs" -name '*.log' -mtime +30 -delete
exit "$rc"
