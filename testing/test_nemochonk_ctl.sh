#!/usr/bin/env bash
# test_nemochonk_ctl.sh: nemochonk_ctl.sh with a fake server, without NPUs; under a minute. Needs curl, setsid and python3.
set -u
CTL=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)/nemochonk_ctl.sh
D=$(mktemp -d); export STATE=$D/state WAIT=20 WATCH_EVERY=1 WATCH_BACKOFF=1 SERVE=$D/serve.sh
BAD=0; OTHERS=()
finish() { bash "$CTL" stop > /dev/null 2>&1; for pid in "${OTHERS[@]}"; do kill "$pid" 2>/dev/null; done; rm -r -- "$D"; }
trap finish EXIT
say() { if [[ $2 == 0 ]]; then echo "$1: ok"; else echo "$1: BAD"; BAD=1; fi; }
free_port() { python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
pid_of() { cut -d' ' -f1 "$STATE/nemochonk.pid"; }
gone() { for _ in $(seq 20); do kill -0 "$1" 2>/dev/null || return 0; sleep 0.2; done; return 1; }

# The fake server has a child that ignores SIGINT, as one that holds the NPUs might.
cat > "$SERVE" <<'S'
[ "$1" = dies ] && { echo "no such model: dies"; exit 3; }
(trap '' INT; exec sleep 300) & echo $! > "$STATE/child"
exec python3 - "$PORT" <<'P'
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Fake(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(b'vllm:num_requests_running{engine="0",model_name="nemochonk"} 2.0\n')
    def log_message(self, *_): pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), Fake).serve_forever()
P
S
export PORT; PORT=$(free_port)

bash "$CTL" start m > "$D/out" && bash "$CTL" status > "$D/status"; say "start, then status" $?
grep -q "num_requests_running 2.0" "$D/status"; say "status reads the metrics" $?
server=$(pid_of); child=$(cat "$STATE/child")
! bash "$CTL" start m > "$D/out" && grep -q "already running" "$D/out" && kill -0 "$server"; say "a second start is refused" $?
bash "$CTL" stop > "$D/out" && gone "$server" && gone "$child"; say "stop ends the server and its child" $?
! bash "$CTL" status > "$D/out"; say "status after stop fails" $?

sleep 300 & other=$!; OTHERS+=("$other")
echo "$other 1" > "$STATE/nemochonk.pid"; bash "$CTL" stop > "$D/out" && kill -0 "$other" && [[ ! -e $STATE/nemochonk.pid ]]
say "a stranger with the number in the pid file stays alive" $?
! bash "$CTL" start dies > "$D/out" && grep -q "no such model" "$D/out" && [[ ! -e $STATE/nemochonk.pid ]]; say "a server that dies shows its log" $?

python3 -m http.server --bind 127.0.0.1 "$PORT" > /dev/null 2>&1 & other=$!; OTHERS+=("$other"); sleep 1
! bash "$CTL" start m > "$D/out" && grep -q "something answers" "$D/out" && kill -0 "$other"; say "a port in use is refused" $?
PORT=$(free_port)

bash "$CTL" watch m > "$D/watch" 2>&1 & watch=$!; OTHERS+=("$watch")
for _ in $(seq 60); do grep -q "ready:" "$D/watch" && break; sleep 0.2; done
server=$(pid_of); child=$(cat "$STATE/child"); kill -KILL "$server"
for _ in $(seq 100); do [[ $(grep -c "ready:" "$D/watch") == 2 ]] && break; sleep 0.2; done
bash "$CTL" status > "$D/out" && [[ $(pid_of) != "$server" ]] && gone "$child"; say "watch brings a killed server back, without its old child" $?
server=$(pid_of); kill -TERM "$watch"; gone "$watch" && kill -0 "$server" && grep -q "left running" "$D/watch"; say "the end of watch leaves the server running" $?
bash "$CTL" stop > "$D/out" && gone "$server"; say "stop from another shell" $?
[[ $BAD == 0 ]] && echo "all ok"; exit $BAD
