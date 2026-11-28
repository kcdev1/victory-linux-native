#!/usr/bin/env bash
# Fills the shader cache offline (CPU only, no GPU, in the build sandbox)
# for the switches a run will use, so the run starts warm: no shader
# translations at run time (they took 30-110 s in runs without a fill).
#
# Usage: GAME_DIR=<your game folder> tools/linux/warm.sh <profile> [NAME=value ...]
#   profile     the build that runs: release or diag (target/<profile>/victory)
#   NAME=value  more switches the run sets (VICTORY_...=...), or a
#               launcher default changed for it; NAME= (empty) unsets one
#
# The switches filled for are the launcher's (victory-sandbox.sh beside
# this script) --setenv defaults whose names are in the shader cache key
# lists of crates/victory-gpu/src/shader_cache.rs, then key switches set in
# this shell's environment (the launcher passes VICTORY_* through and takes
# them over its defaults), then the NAME=value arguments. A start with
# other key switches (another console profile from the F1 menu, say)
# translates what this fill did not.
#
# The cache is the launcher's: $SANDBOX/home/victory-native/cache/shaders
# (SANDBOX defaults to $HOME/sandbox/untrusted, as in the launcher). The
# device limits come from the device-key.txt a first run writes there;
# before any run, on an NVIDIA card, the values the runtime reads on
# NVIDIA under vkd3d-proton are given (wave 32, view heap 999999). On other
# cards run the title once first.
#
# It refuses to start while the title runs. WARM_JOBS sets the translation
# threads (default 8). Prints the seconds and the fill's last line; the
# whole output is kept in a log under ${TMPDIR:-/tmp}. WARM_DRY=1 prints
# the command and runs nothing.
set -euo pipefail

HERE=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
REPO=$(cd -- "$HERE/../.." && pwd)
SANDBOX=${SANDBOX:-$HOME/sandbox/untrusted}
C=$SANDBOX/home/victory-native/cache/shaders

case ${1:-} in -h|--help|'') sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
profile=$1
shift
: "${GAME_DIR:?set GAME_DIR to the folder of your own copy of the game}"
GAME=$(realpath -- "$GAME_DIR")
[[ $profile =~ ^[a-z0-9_-]+$ ]] || { echo "profile: release or diag" >&2; exit 2; }
bin=$REPO/target/$profile/victory
key_src=$REPO/crates/victory-gpu/src/shader_cache.rs
[[ -x $bin ]] || { echo "no build at $bin" >&2; exit 1; }
[[ -f $key_src ]] || { echo "no shader cache key list at $key_src" >&2; exit 1; }
[[ -f $GAME/shaders.rpf ]] || { echo "missing $GAME/shaders.rpf" >&2; exit 1; }
# The title can write everything under $SANDBOX/home: a folder it replaced
# with a link is refused, so the fill writes only into the real cache.
for d in "$SANDBOX/home/victory-native" "$SANDBOX/home/victory-native/cache" "$C"; do
    [[ ! -L $d ]] || { echo "$d is a symbolic link (made inside the sandbox?): remove it first" >&2; exit 1; }
done
mkdir -p "$C"

# The title's process is the launcher's /opt/victory/victory; an offline
# `victory translate` is not one.
for p in $(pgrep -x victory || true); do
    a0=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | head -1)
    if [[ $a0 == /opt/victory/victory ]]; then
        echo "the title is running (pid $p): fill the cache after it ends" >&2
        exit 1
    fi
    cl=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
    if [[ $cl == *--fill-cache* ]]; then
        echo "another shader cache fill is running (pid $p)" >&2
        exit 1
    fi
done

# Every name in the key's switch lists (PARSED_SWITCHES, SET_SWITCHES,
# SET_ONLY_SWITCHES, and any list of the same form added later).
mapfile -t key_names < <(awk '
    /^const [A-Z_]*SWITCHES: \[&str; [0-9]+\] = \[$/ { f = 1; next }
    f && /^\];/ { f = 0 }
    f { while (match($0, /"VICTORY_[A-Z0-9_]+"/)) { print substr($0, RSTART + 1, RLENGTH - 2); $0 = substr($0, RSTART + RLENGTH) } }
' "$key_src" | sort -u)
((${#key_names[@]})) || { echo "no key switch names found in $key_src" >&2; exit 1; }
is_key() { local n; for n in "${key_names[@]}"; do [[ $n == "$1" ]] && return 0; done; return 1; }

# The launcher's defaults: --setenv NAME "${NAME:-value}" (or ${NAME-value}).
declare -A val=() from=()
while IFS=$'\t' read -r name value; do
    is_key "$name" || continue
    val[$name]=$value from[$name]=launcher
done < <(sed -nE 's/.*--setenv (VICTORY_[A-Z0-9_]+) "\$\{\1:?-([^}]*)\}".*/\1\t\2/p' "$HERE/victory-sandbox.sh")
# Key switches set in this shell (the launcher passes them through).
for name in "${key_names[@]}"; do
    if [[ -n ${!name+x} ]]; then
        val[$name]=${!name} from[$name]=environment
    fi
done
for arg in "$@"; do
    [[ $arg == VICTORY_*=* ]] || { echo "not a NAME=value switch: $arg" >&2; exit 2; }
    name=${arg%%=*}
    if ! is_key "$name"; then
        echo "note: $name is not in the shader cache key: left out, it does not change the fill" >&2
        continue
    fi
    val[$name]=${arg#*=} from[$name]=argument
done

envs=()
echo "warm: $REPO (target/$profile), cache $C"
echo "switches in the key:"
for name in $(printf '%s\n' "${!val[@]}" | sort); do
    if [[ -z ${val[$name]} ]]; then
        echo "  $name unset (${from[$name]})"
        continue
    fi
    echo "  $name=${val[$name]} (${from[$name]})"
    envs+=("$name=${val[$name]}")
done
[[ -z ${VICTORY_SHADER_CACHE_KEY:-} ]] || echo "note: VICTORY_SHADER_CACHE_KEY is not passed in (build mode, as the runs use)" >&2

# The device's limits: the key file a run wrote, else NVIDIA's values.
device=()
if [[ ! -f $C/device-key.txt ]]; then
    if [[ -e /dev/nvidiactl ]]; then
        device=(--host-max-wave 32 --view-heap-limit 999999)
        echo "device: no device-key.txt yet; NVIDIA's values (wave 32, view heap 999999)"
    else
        echo "no $C/device-key.txt: run the title once (it writes the file), then fill" >&2
        exit 1
    fi
fi

log=${TMPDIR:-/tmp}/victory-warm-$profile-$(date +%Y%m%d-%H%M%S).log
t0=$(date +%s.%N)
status=0
cmd=("$HERE/build-sandboxed.sh" "$REPO" /usr/bin/env "${envs[@]}"
    "target/$profile/victory" translate --fill-cache "$C" --current-switches
    "${device[@]}" --jobs "${WARM_JOBS:-8}" "$GAME/shaders.rpf")
if [[ -n ${WARM_DRY:-} ]]; then
    printf 'warm: would run: EXTRA_RO=%s EXTRA_RW=%s' "$GAME" "$C"
    printf ' %q' "${cmd[@]}"
    echo
    exit 0
fi
EXTRA_RO=$GAME EXTRA_RW=$C "${cmd[@]}" > "$log" 2>&1 || status=$?
t1=$(date +%s.%N)
printf 'warm: %s s, exit %d (log %s)\n' "$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.0f", b - a }')" "$status" "$log"
sed -e 's/\x1b\[[0-9;]*m//g' "$log" | grep -v '^\s*$' | tail -1 | sed 's/^/warm: last line: /'
exit "$status"
