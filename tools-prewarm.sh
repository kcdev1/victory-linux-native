#!/usr/bin/env bash
# tools/prewarm.sh <name> [VAR=value ...]: builds the NVIDIA driver's pipelines for a switch set and profile
# BEFORE a measured run (the owner's rule of 2026-12-02: never spend a measured run building pipelines).
# Two caches must be warm for a run to count:
#   1. our translation cache: tools/warm.sh fills it offline (no GPU);
#   2. the driver's own pipeline cache: only the card can fill it, when the host pipelines are created.
# This no longer starts the title: `victory prebuild --make` makes every recorded recipe's host pipeline exactly
# as a title run's VICTORY_PREBUILD=wait prebuild does (same switches, profile, device, pipeline library), shows
# the progress on the console, saves the library and ends. Nothing of the game runs.
# Same guards as every run: one GPU job at a time, the 150/200 W limit, a cool and empty card to start, and the
# launcher's watchdog (VRAM stop, temperature pause file, stop). The log and the GPU trace go to
# ~/sandbox/untrusted/home/repro/<name>-pw-<time>/.
# Environment: PREWARM_TREE (default agent-fork: the tree tools/warm.sh fills for, and whose diag build runs
# unless VICTORY_SRC / VICTORY_BIN say otherwise), PREWARM_SECONDS (default 900: the whole job's time limit;
# the prebuild itself stops starting pipelines 60 s before, VICTORY_PREBUILD_LIMIT_S, so the library is saved),
# PREWARM_WINDOW=1 (the progress in a window too; off by default since the first window's card runs faulted,
# 2026-12-02: with it the picture is drawn with clears into the swap chain's back buffer only).
# The tree's build must have `victory prebuild --make` (branch agent/pipebuild or later).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
G=$PWD
name=$1; shift
tree=${PREWARM_TREE:-agent-fork}
seconds=${PREWARM_SECONDS:-900}
[[ $seconds =~ ^[0-9]+$ ]] && ((seconds > 120)) || { echo "PREWARM_SECONDS must be a number above 120" >&2; exit 1; }
export VICTORY_SRC=${VICTORY_SRC:-$G/$tree}
export VICTORY_BIN=${VICTORY_BIN:-$VICTORY_SRC/target/diag/victory}
if ! grep -aq -- 'prebuild only' "$VICTORY_BIN" 2>/dev/null; then
    echo "$VICTORY_BIN has no 'prebuild --make' (build the tree with agent/pipebuild merged)" >&2
    exit 1
fi
tools/warm.sh "$tree" diag "$@" 2>&1 | tail -2 | head -1 | cut -c1-120

# One GPU job at a time, across sessions (as tools/repro.sh): the lock is held until everything started here ends.
gpu_victory() {
    local p a0
    for p in $(pgrep -x victory); do
        a0=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | head -1)
        [[ $a0 == /opt/victory/victory ]] && echo "$p"
    done
    return 0
}
exec 9>/tmp/victory-gpu-validation.lock
flock 9
if [[ -n $(gpu_victory) ]]; then
    echo "another VIctory GPU job is running; not starting" >&2
    exit 1
fi
for p in $(pgrep -x victory || true); do
    cl=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
    if [[ $cl == *--fill-cache* ]]; then
        echo "a shader cache fill is running (pid $p, tools/warm.sh); start after it ends" >&2
        exit 1
    fi
done
# The power limit, and a cool card with its VRAM released (as tools/repro.sh).
start_at=${GPU_TEMP_START_C:-60}
ready=0
for ((i = 0; i < 300; i++)); do
    if ! sample=$(LC_ALL=C nvidia-smi --query-gpu=power.limit,temperature.gpu,memory.used \
        --format=csv,noheader,nounits 2>/dev/null); then
        echo "cannot read NVIDIA telemetry; the GPU watchdog requires it" >&2
        exit 1
    fi
    IFS=', ' read -r power temp used <<< "$sample"
    if [[ ! $power =~ ^[0-9]+([.][0-9]+)?$ || ! $temp =~ ^[0-9]+([.][0-9]+)?$ || ! $used =~ ^[0-9]+$ ]]; then
        echo "cannot read the NVIDIA power limit, temperature and VRAM usage" >&2
        exit 1
    fi
    if [[ ! $power =~ ^(150|200)([.]0+)?$ ]]; then
        echo "NVIDIA power limit is $power W; set 150 or 200 W before running (200 W approved by the user 2026-11-27)" >&2
        exit 1
    fi
    temp_c=${temp%%.*}
    if ((temp_c <= start_at && used < 3500)); then
        ready=1
        break
    fi
    if ((i % 15 == 0)); then
        echo "waiting for the GPU: $temp C, $used MiB in use (start at $start_at C or below and under 3500 MiB)" >&2
    fi
    sleep 2
done
((ready)) || { echo "GPU did not reach the starting temperature and VRAM thresholds" >&2; exit 1; }

out=$HOME/sandbox/untrusted/home/repro/$name-pw-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,memory.used,fan.speed \
    --format=csv,noheader -l 1 > "$out/gpu.csv" 2>/dev/null &
smi=$!
trap 'kill "$smi" 2>/dev/null || true' EXIT
export GUARD_LOG=$out/guard.log
glcache=$HOME/sandbox/untrusted/home/.cache/nvidia/GLCache
glcache_size() { du -sm "$glcache" 2>/dev/null | cut -f1 || echo 0; }
before=$(glcache_size)
make=(prebuild --make /game/game_scarlett_master.exe)
[[ ${PREWARM_WINDOW:-0} == 1 ]] && make+=(--window)
# The switches as given, then the launcher's defaults for the rest (VICTORY_CONSOLE among them: Series S).
status=0
env VICTORY_PREBUILD_LIMIT_S=$((seconds - 60)) "$@" \
    timeout -k 10 "$seconds" "$G/victory-sandbox.sh" --native --no-pad --no-settings "${make[@]}" \
    > "$out/run.log" 2>&1 || status=$?
echo "== prebuild exit: $status (0: all made; 2: some not made in time; 1: none; 124: PREWARM_SECONDS passed)"
sed -e 's/\x1b\[[0-9;]*m//g' "$out/run.log" \
    | grep -a -E '^(console|prebuild +([0-9]+ pipelines of|[0-9]+ ray-tracing|none|no window|done)|prebuild only)|Error|Xid|watchdog' \
    | cut -c1-200 || true
echo "== driver cache: $before MB before, $(glcache_size) MB after ($glcache)"
awk -F', ' '{t=$2+0; p=$3+0; if (t>mt) mt=t; if (p>mp) mp=p} END {printf "== GPU: hottest %d C, most %.0f W over %d s\n", mt, mp, NR}' "$out/gpu.csv"
exit "$status"
