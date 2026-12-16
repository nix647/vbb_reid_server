#!/bin/bash
# Activity check draw (#67, owner 2026-11-28): every morning, a blind sample of camera-seen activities for the check page's
# /act, one unit per board and day. Cron at 08:00 Shanghai (the box clock is UTC: 0 0 * * *).
# Each run goes over yesterday and the 7 days before it (--back 7), per facility in VBB_ACT_FACILITIES (default 5: the activity
# layer is on only for boards 73 and 74, which are in facility 5). A board is drawn when its footage is complete (every
# activity start held by a recording with its tracks file), when its set of uploaded files has stopped changing, or when the day
# is a week old; a board already drawn is never drawn again, and a day a week old is closed and never asked about again.
# Extra arguments go to `act-build` (the last --day wins), so
#   scripts/act_build.sh --day 2026-11-27
# draws one day by hand. On failure it appends a line to $ROOT/FAILED.
# Then the blue boxes (#80, owner 2026-12-06, plan #49): `follow-build` has SAM 3 follow the person across the red box's gaps in
# every unit of those days that nobody has opened or answered yet (a by-hand --day or --back goes to it too; other
# extra arguments do not).
set -u

CODE="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VBB_RUN_VENV:-/home/dosomi/dev/ReID/.venv}"
ROOT="${VBB_RUN_ROOT:-/vmdata/vbb_eval/vbb_run}"
MAX_TIME="${VBB_ACT_MAX_TIME:-30m}"
FOLLOW_MAX_TIME="${VBB_FOLLOW_MAX_TIME:-75m}"   # follow-build stops starting new work after 60 minutes by itself
FACILITIES="${VBB_ACT_FACILITIES:-5}"
BACK=(--back 7)              # the sweep: yesterday and the 7 days before it
[ "$#" -gt 0 ] && BACK=()    # a day named by hand is just that day
BACKEND="${VBB_RUN_BACKEND:-https://vbb.yuexingren.cn}"
TOKEN_FILE="${VBB_RUN_TOKEN_FILE:-$HOME/.config/vbb_reid_server/worker.token}"

# Keep the token and the footage links off any proxy the login shell configures.
BYPASS="vbb.yuexingren.cn,upvbbv.yuexingren.cn"
export no_proxy="$BYPASS${no_proxy:+,$no_proxy}"
export NO_PROXY="$BYPASS${NO_PROXY:+,$NO_PROXY}"

# $ROOT is unusable here, so the failure is recorded in the home folder instead.
if ! mkdir -p "$ROOT/logs" "$ROOT/verify"; then
  echo "$(date -Iseconds) cannot create $ROOT" >> "$HOME/vbb_run_FAILED"
  exit 73
fi

exec 9>"$ROOT/act_build.lock"
if ! flock -n 9; then
  echo "$(date -Iseconds) act_build: another draw holds the lock" >> "$ROOT/FAILED"
  exit 75
fi

LOG="$ROOT/logs/act_$(date +%Y%m%d-%H%M%S).log"
cd "$CODE" || exit 1
rc=0
for FACILITY in $FACILITIES; do
  timeout --kill-after=1m "$MAX_TIME" "$VENV/bin/vbb-reid-server" act-build \
    --backend "$BACKEND" --token-file "$TOKEN_FILE" --facility "$FACILITY" --day auto ${BACK[@]+"${BACK[@]}"} --tz Asia/Shanghai \
    --root "$ROOT/verify" "$@" >> "$LOG" 2>&1
  frc=$?
  if [ "$frc" -ne 0 ]; then
    echo "$(date -Iseconds) act-build facility=$FACILITY rc=$frc log=$LOG" >> "$ROOT/FAILED"
    rc=$frc
  fi
done
# the days act-build was given: its --day (the last one wins, as there) and --back, in either spelling; nothing else
FOLLOW_DAY=auto
FOLLOW_BACK=(${BACK[@]+"${BACK[@]}"})
prev=""
for a in "$@"; do
  case "$prev" in --day) FOLLOW_DAY="$a" ;; --back) FOLLOW_BACK=(--back "$a") ;; esac
  case "$a" in --day=*) FOLLOW_DAY="${a#--day=}" ;; --back=*) FOLLOW_BACK=(--back "${a#--back=}") ;; esac
  prev="$a"
done
FOLLOW_DAYS=(--day "$FOLLOW_DAY" ${FOLLOW_BACK[@]+"${FOLLOW_BACK[@]}"})
for FACILITY in $FACILITIES; do
  timeout --kill-after=2m "$FOLLOW_MAX_TIME" "$VENV/bin/vbb-reid-server" follow-build \
    --backend "$BACKEND" --token-file "$TOKEN_FILE" --facility "$FACILITY" "${FOLLOW_DAYS[@]}" --tz Asia/Shanghai \
    --root "$ROOT/verify" >> "$LOG" 2>&1
  frc=$?
  if [ "$frc" -ne 0 ]; then
    echo "$(date -Iseconds) follow-build facility=$FACILITY rc=$frc log=$LOG" >> "$ROOT/FAILED"
    rc=$frc
  fi
done
find "$ROOT/logs" -name 'act_*.log' -mtime +30 -delete
exit "$rc"
