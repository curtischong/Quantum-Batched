#!/usr/bin/env bash
# ==============================================================================
# Run a command and stop it before this container runs out of memory
#
# A Kubernetes container that reaches its memory limit is killed whole, with
# every process and every file outside mounted volumes. `free` and `nproc` show
# the host, not the container's limit. This runs the command in its own session
# and kills that session once the container's memory, file cache aside, passes
# a share of the limit.
#
# Usage:
#   ./scripts/memguard.sh <command> [args...]
#   MEMGUARD_FRACTION=0.5 ./scripts/memguard.sh <command> [args...]
# ==============================================================================
set -uo pipefail

CG=/sys/fs/cgroup
FRACTION="${MEMGUARD_FRACTION:-0.65}"
limit=$(cat "$CG/memory.max")
[[ "$limit" == "max" ]] && limit=$(awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo)
ceiling=$(awk -v l="$limit" -v f="$FRACTION" 'BEGIN {printf "%.0f", l * f}')

used() {
  awk -v cur="$(cat "$CG/memory.current")" '/^(active_file|inactive_file) / {cur -= $2} END {printf "%.0f", cur}' "$CG/memory.stat"
}

setsid "$@" &
job=$!
peak=0
while kill -0 "$job" 2>/dev/null; do
  now=$(used)
  (( now > peak )) && peak=$now
  if (( now > ceiling )); then
    echo "memguard: $((now >> 20)) MiB in use, above $((ceiling >> 20)) MiB of the container's $((limit >> 20)) MiB: killing the command" >&2
    ps -o pid,rss,args --sort=-rss -s "$job" 2>/dev/null | head -12 >&2
    kill -KILL -- "-$job"
    wait "$job" 2>/dev/null
    exit 137
  fi
  sleep 0.2
done
wait "$job"
status=$?
echo "memguard: peak $((peak >> 20)) MiB of the container's $((limit >> 20)) MiB" >&2
exit $status
