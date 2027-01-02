#!/usr/bin/env bash
# nemochonk_ctl.sh — run the NemoChonk Nano server (serve_nemochonk.sh), check it, and bring it back after a crash.
#
# usage: nemochonk_ctl.sh start|restart|watch MODEL_DIR [vllm args]   (args go to serve_nemochonk.sh unchanged)
#        nemochonk_ctl.sh stop|status
#
# settings, all by environment:
#   DEVICES, PORT, CTX, FOLDER, NEMO_STATE_EVERY   as serve_nemochonk.sh reads them (PORT default 8000 here too)
#   STATE          where the pid file and the logs go; default $HOME/.nemochonk
#   WAIT           seconds to wait for /health after a start; default 900
#   WATCH_EVERY    seconds between checks in watch; default 15
#   WATCH_BACKOFF  first wait between restarts in watch; default 10, it doubles up to 300
#   SERVE          the serve script; default serve_nemochonk.sh beside this one
set -u

usage() {
  echo "usage: $0 start|restart|watch MODEL_DIR [serve args]"
  echo "       $0 stop|status"
}

HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
SERVE=${SERVE:-$HERE/serve_nemochonk.sh}
STATE=${STATE:-$HOME/.nemochonk}
WAIT=${WAIT:-900}
PORT=${PORT:-8000}
WATCH_EVERY=${WATCH_EVERY:-15}
WATCH_BACKOFF=${WATCH_BACKOFF:-10}
PIDFILE=$STATE/nemochonk.pid
URL="http://127.0.0.1:$PORT"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

# alive PID: running and not a zombie left to be reaped
alive() {
  local pid=${1:-} st
  [[ $pid =~ ^[1-9][0-9]*$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r /proc/$pid/stat ]]; then
    st=$(cat -- "/proc/$pid/stat" 2>/dev/null) || return 1
    st=${st##*') '}
    [[ ${st%% *} != Z ]] || return 1
  fi
  return 0
}

# born PID: when it started, in the kernel's ticks: with the number, this names a process for good
born() {
  local st
  st=$(cat -- "/proc/$1/stat" 2>/dev/null) || return 1
  st=${st##*') '}
  awk '{ print $20 }' <<<"$st"
}

# ours PID: the process is the one that the pid file was written for, and not a later one with its number
ours() {
  local pid=${1:-} kept
  alive "$pid" || return 1
  read -r _ kept < "$PIDFILE" || return 1
  [[ -n $kept && $kept == "$(born "$pid")" ]]
}

# file_pid: the number in the pid file
file_pid() {
  local pid
  read -r pid _ 2>/dev/null < "$PIDFILE" || return 1
  printf '%s' "$pid"
}

# running_pid: print the pid of our running server, or fail
running_pid() {
  local pid
  [[ -e $PIDFILE ]] && pid=$(file_pid) || return 1
  ours "$pid" && { printf '%s' "$pid"; return 0; }
  return 1
}

# health_code: the status /health gives, 000 when nothing answers
health_code() {
  local code
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "$URL/health" 2>/dev/null) || true
  printf '%s' "${code:-000}"
}

# port_busy: something listens on PORT
port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

# wait_gone PID SECONDS: true when PID is gone by then
wait_gone() {
  local pid=$1 left=$2
  while (( left > 0 )); do
    alive "$pid" || return 0
    sleep 1
    left=$((left - 1))
  done
  ! alive "$pid"
}

# left_over PID: its group still has processes although it is gone. They are its own: no new process gets the number of a
# group that lives.
left_over() { ! alive "$1" && kill -0 -- "-$1" 2>/dev/null; }

do_start() {
  local model=$1; shift
  local extra=("$@")
  command -v curl >/dev/null 2>&1 || { echo "need curl"; return 1; }
  command -v setsid >/dev/null 2>&1 || { echo "need setsid"; return 1; }
  command -v python3 >/dev/null 2>&1 || { echo "need python3"; return 1; }
  [[ -r $SERVE ]] || { echo "SERVE ($SERVE) cannot be read"; return 1; }
  mkdir -p -- "$STATE" || { echo "cannot make the state dir $STATE"; return 1; }
  local pid
  if pid=$(running_pid); then
    echo "already running (pid $pid); nothing started"
    return 1
  fi
  [[ -e $PIDFILE ]] && { do_stop || return 1; }
  if port_busy; then
    echo "something answers on port $PORT; not starting"
    return 1
  fi
  local logfile=$STATE/serve-$(date +%Y%m%d-%H%M%S).log
  local spid i=0 code
  log "starting the server (log $logfile, waiting up to ${WAIT}s for /health)"
  # an async job inherits SIGINT as ignored, and that would survive into the server; put it back to default first
  setsid python3 -c 'import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' bash "$SERVE" "$model" "${extra[@]}" >"$logfile" 2>&1 < /dev/null &
  spid=$!
  printf '%s %s\n' "$spid" "$(born "$spid")" > "$PIDFILE"
  while (( i < WAIT )); do
    if ! alive "$spid"; then
      wait "$spid" 2>/dev/null
      echo "the server ended before it was ready; the last 20 lines of its log:"
      tail -n 20 -- "$logfile" 2>&1
      do_stop > /dev/null
      return 1
    fi
    code=$(health_code)
    if [[ $code == 200 ]]; then
      log "ready: /health gives 200 (pid $spid)"
      return 0
    fi
    sleep 1
    i=$((i + 1))
  done
  echo "not ready after ${WAIT}s (/health gives ${code:-nothing}); the server was left running (pid $spid)"
  return 1
}

do_stop() {
  local pid
  if [[ ! -e $PIDFILE ]]; then
    echo "stopped (no pid file)"
    return 0
  fi
  pid=$(file_pid) || pid=''
  if [[ ! $pid =~ ^[1-9][0-9]*$ ]]; then
    rm -f -- "$PIDFILE"
    echo "stopped (the pid file held no number; removed)"
    return 0
  fi
  if ours "$pid"; then
    log "stopping process $pid (SIGINT to its group, up to 60s)"
    kill -INT -- "-$pid" 2>/dev/null
    if ! wait_gone "$pid" 60; then
      log "still there after 60s; SIGKILL to the same group"
      kill -KILL -- "-$pid" 2>/dev/null
      wait_gone "$pid" 10 || { echo "could not stop process $pid"; return 1; }
    fi
  elif alive "$pid"; then
    rm -f -- "$PIDFILE"
    echo "process $pid is not our server; left it alone, the stale pid file was removed"
    return 0
  else
    echo "process $pid was gone already; the stale pid file is removed"
  fi
  # It may leave processes of its own that hold the NPUs.
  if left_over "$pid"; then
    log "processes of its group are left; SIGKILL to them"
    kill -KILL -- "-$pid" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null
  rm -f -- "$PIDFILE"
  log "stopped"
}

do_status() {
  local pid running=0 healthy=0 up code metrics m v
  if pid=$(running_pid); then running=1; fi
  if (( ! running )); then
    echo "stopped"
    return 1
  fi
  up=$(ps -o etimes= -p "$pid" 2>/dev/null) || up=''
  echo "running (pid $pid, up ${up:-?}s)"
  code=$(health_code)
  if [[ $code == 200 ]]; then
    healthy=1
    echo "healthy: /health gives 200"
  else
    echo "not healthy: /health gives ${code:-nothing}"
  fi
  metrics=$(curl -s -m 5 "$URL/metrics" 2>/dev/null) || metrics=''
  for m in vllm:num_requests_running vllm:num_requests_waiting vllm:kv_cache_usage_perc; do
    v=$(printf '%s\n' "$metrics" | awk -v m="$m" 'index($1, m) == 1 { print $NF; exit }')
    echo "$m ${v:-unavailable}"
  done
  (( running && healthy ))
}

do_watch() {
  local model=$1; shift
  local extra=("$@")
  local backoff=$WATCH_BACKOFF fail=0 good_since=0 pid code reason act now
  if pid=$(running_pid); then
    log "the server already runs (pid $pid); watching it"
  else
    log "no server running; starting it"
    do_start "$model" "${extra[@]}" || { log "the start failed; watch ends"; return 1; }
  fi
  good_since=$(date +%s)
  trap 'log "watch ended; the server is left running"; exit 0' INT TERM
  while :; do
    sleep "$WATCH_EVERY"
    pid=$(running_pid) || pid=''
    code=$(health_code)
    act=0
    reason=''
    if [[ -z $pid ]]; then
      act=1
      reason="the process is gone"
    elif [[ $code != 200 ]]; then
      fail=$((fail + 1))
      if (( fail >= 4 )); then
        act=1
        reason="/health failed 4 times in a row (last: $code)"
      fi
    fi
    if (( act )); then
      fail=0
      good_since=0
      log "$reason; stopping what is left"
      do_stop || true
      log "waiting ${backoff}s before the next start"
      sleep "$backoff"
      backoff=$((backoff * 2))
      (( backoff > 300 )) && backoff=300
      do_start "$model" "${extra[@]}" || log "the start failed; watching again"
    else
      now=$(date +%s)
      if [[ $code == 200 ]]; then
        fail=0
        if (( good_since == 0 )); then
          good_since=$now
        elif (( now - good_since >= 600 )); then
          backoff=$WATCH_BACKOFF
        fi
      else
        good_since=0
      fi
    fi
  done
}

CMD=${1:-}
[ $# -gt 0 ] && shift
case $CMD in
  start|restart|watch)
    if [ $# -lt 1 ] || [ -z "${1:-}" ]; then
      usage >&2
      exit 1
    fi
    ;;
esac
case $CMD in
  start)   do_start "$@" ;;
  stop)    do_stop ;;
  restart) do_stop; do_start "$@" ;;
  status)  do_status ;;
  watch)   do_watch "$@" ;;
  *)       usage >&2; exit 1 ;;
esac
