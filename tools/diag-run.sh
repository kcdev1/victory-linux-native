#!/usr/bin/env bash
# tools/diag-run.sh [options] NAME [VAR=value ...]
#
# One diagnostic run of the title, the way the 2026-12-02 queue scripts
# (tools/scratch-bin/queue104.sh .. queue114.sh) did it by hand: pre-warm the
# driver's pipelines for exactly these switches (tools/prewarm.sh, which also
# fills the translation cache with tools/warm.sh), then one run through
# tools/rr.sh (tools/repro.sh, rerun once if driver cold), the kernel log
# checked for NVIDIA Xid lines after each step, and a stop at the first Xid
# (exit 3). Both scripts take the GPU lock: one GPU job at a time.
# For the main session only (tools/AGENT-RULES.md: no GPU jobs from side
# sessions); --dry-run prints the steps and runs nothing.
#
# Options:
#   --tree NAME      the worktree in the work folder whose diag
#                    build runs (default: this one); sets VICTORY_SRC and
#                    PREWARM_TREE
#   --seconds N      how long the run lasts (default 120)
#   --frames SPEC    frames to capture (pictures, op listings, dumps):
#                    comma-separated numbers and ranges A-B or A-B/STEP,
#                    e.g. 1100,1150-1152 or 380-560 (expanded here)
#   --list SPEC      frames to list only (VICTORY_LIST_FRAMES, no picture)
#   --after-shader H capture from the frame where shader H first runs
#                    (VICTORY_CAPTURE_SHADER=H; with VICTORY_DUMP_* switches
#                    their dumps are taken in those frames); repeatable
#   --series-x       VICTORY_CONSOLE=series-x (default: the launcher's, Series S)
#   --keys LIST      tools/repro.sh --keys
#   --no-prewarm     skip the pre-warm (only right after one for the same
#                    build and switches)
#   --whole          VICTORY_LIST_WHOLE=1 (default on here): a command list's
#                    ops go to the listing of the frame its recording began
#                    in, not cut at the present (crate::capture)
#   --cut            VICTORY_LIST_WHOLE unset (the old filing)
#   --dry-run        print what would run
# Switches: VAR=value pairs after NAME, given to the pre-warm and the run.
# Environment kept from the queue scripts: GPU_TEMP_START_C=55,
# VICTORY_SKIP_BINK=intro (override by setting them).
# The run's folder: ~/sandbox/untrusted/home/repro/NAME-<date>-<time>.
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# The work folder: the worktrees, build-sandboxed.sh, tools/rr.sh and
# tools/prewarm.sh (VICTORY_WORK; default: the folder above this worktree).
G=${VICTORY_WORK:-$(dirname -- "$(dirname -- "$here")")}
tree=$(basename -- "$(dirname -- "$here")")
seconds=120 frames='' list='' series_x=0 keys='' prewarm=1 dry=0 whole=1
shaders=()
usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
expand() {
    # 1,5-7,10-20/5 -> 1,5,6,7,10,15,20
    local out=() part a b s
    IFS=, read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ $part =~ ^([0-9]+)-([0-9]+)(/([0-9]+))?$ ]]; then
            a=${BASH_REMATCH[1]} b=${BASH_REMATCH[2]} s=${BASH_REMATCH[4]:-1}
            ((a <= b && s > 0 && (b - a) / s < 5000)) || { echo "bad range: $part" >&2; return 1; }
            out+=($(seq "$a" "$s" "$b"))
        elif [[ $part =~ ^[0-9]+$ ]]; then
            out+=("$part")
        else
            echo "bad frame: $part" >&2; return 1
        fi
    done
    (IFS=,; echo "${out[*]}")
}
while (($#)); do
    case $1 in
        --tree) tree=$2; shift ;;
        --seconds) seconds=$2; shift ;;
        --frames) frames=$(expand "$2") || exit 2; shift ;;
        --list) list=$(expand "$2") || exit 2; shift ;;
        --after-shader) shaders+=("$2"); shift ;;
        --series-x) series_x=1 ;;
        --keys) keys=$2; shift ;;
        --no-prewarm) prewarm=0 ;;
        --whole) whole=1 ;;
        --cut) whole=0 ;;
        --dry-run) dry=1 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) break ;;
    esac
    shift
done
(($#)) || { usage >&2; exit 2; }
name=$1; shift
[[ $name =~ ^[A-Za-z0-9_.]+$ ]] || { echo "run name: letters, digits, _ and . only" >&2; exit 2; }
[[ $seconds =~ ^[0-9]+$ ]] || { echo "--seconds: a number" >&2; exit 2; }
switches=()
for kv in "$@"; do
    [[ $kv =~ ^[A-Z][A-Z0-9_]*=.*$ ]] || { echo "not a VAR=value switch: $kv" >&2; exit 2; }
    switches+=("$kv")
done
[[ -d $G/$tree ]] || { echo "no tree $G/$tree" >&2; exit 2; }
bin=$G/$tree/target/diag/victory
[[ -x $bin || $dry == 1 ]] || { echo "no diag build at $bin (build-sandboxed.sh ... cargo build --profile diag --features diagnostics)" >&2; exit 2; }
((series_x)) && switches+=(VICTORY_CONSOLE=series-x)
((whole)) && switches+=(VICTORY_LIST_WHOLE=1)
[[ -n $list ]] && switches+=(VICTORY_LIST_FRAMES="$list")
if ((${#shaders[@]})); then
    switches+=(VICTORY_CAPTURE_SHADER="$(IFS=,; echo "${shaders[*]}")")
fi
export GPU_TEMP_START_C=${GPU_TEMP_START_C:-55} VICTORY_SKIP_BINK=${VICTORY_SKIP_BINK:-intro}
export VICTORY_SRC=$G/$tree PREWARM_TREE=$tree

rr=("$G/tools/rr.sh" --keep-cold --seconds "$seconds")
[[ -n $frames ]] && rr+=(--frames "$frames")
[[ -n $keys ]] && rr+=(--keys "$keys")
rr+=("$name")

xid() { journalctl -k --since "$1" 2>/dev/null | grep -c 'NVRM: Xid'; }
step() {
    local what=$1; shift
    local t; t=$(date '+%Y-%m-%d %H:%M:%S')
    echo "=== $what ($t): $*" | cut -c1-300
    if ((dry)); then
        return 0
    fi
    "$@" 2>&1 | grep -a -E 'run exit|STARTUP|Xid|crash|stopp|not starting|prebuild exit|exit|frames saved|== ' | cut -c1-220
    local status=${PIPESTATUS[0]}
    local x; x=$(xid "$t")
    echo "   exit $status; Xid lines since $t: $x"
    if [[ $x != 0 ]]; then
        echo "=== STOP: Xid in $what (journalctl -k --since '$t' | grep Xid)"
        exit 3
    fi
    return "$status"
}
echo "== diag-run $name: tree $tree, ${seconds}s, frames ${frames:-none}, switches: ${switches[*]:-none}"
cd "$G" || exit 1
if ((prewarm)); then
    step prewarm tools/prewarm.sh "$name-pw" "${switches[@]}" || { echo "=== pre-warm failed: no run" >&2; exit 4; }
fi
step "$name" env "${switches[@]}" "${rr[@]}"
status=$?
if ((!dry)); then
    run=$(ls -d "$HOME/sandbox/untrusted/home/repro/$name"-2* 2>/dev/null | tail -n 1)
    echo "== run folder: ${run:-none}"
    [[ -n $run ]] && echo "   listings: $(ls "$run" | grep -c -- '-ops.txt'), dumps: $(ls "$run" | grep -c -E -- '-(src|after|copy|blocks)-|-[0-9]{2}-0x')"
fi
exit "$status"
