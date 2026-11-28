#!/usr/bin/env bash
# Tests the launcher (victory-sandbox.sh beside this script) with stubs: no
# sandbox, no GPU, no title.
#   1. The settings menu's blocks, taken from the launcher's own lines: the
#      file reading, how the file is applied, and when a run is started
#      again.
#   2. Whole launcher runs with a stub bwrap that only records its
#      arguments: the texture budget, the optional watchdog (off unless its
#      variables are set), the menu's restart without a temperature.
#
#   tools/linux/build-sandboxed.sh . bash tools/linux/launcher-test.sh
#
# The Rust tests (victory-gpu menu::settings) run the same reading over
# the parser's cases and compare it with the runtime's.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
launcher=$here/victory-sandbox.sh

# The lines between "# --- settings menu: $1 begin ---" and its end.
block() {
    awk -v b="# --- settings menu: $1 begin ---" -v e="# --- settings menu: $1 end ---" '
        { t = $0; sub(/^[ \t]+/, "", t)
          if (t == b) { on = 1; next } if (t == e) { on = 0 } if (on) print }
    ' "$launcher"
}

# The script under test, as one text, so `source <(...)` takes it whole.
blocks=$(block list; block read; block restart)
[[ -n $blocks ]] || { echo "no blocks in $launcher" >&2; exit 1; }
apply_block=$(block apply)
[[ -n $apply_block ]] || { echo "no apply block in $launcher" >&2; exit 1; }

failed=0 passed=0
check() {
    if [[ $2 == "$3" ]]; then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        printf 'FAIL %s\n  want: %q\n  got:  %q\n' "$1" "$3" "$2" >&2
    fi
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Stubs: the GPU's temperatures, one a call, and a sleep that only counts.
nvidia-smi() {
    local t
    read -r t < "$tmp/temps" || return 1
    sed -i 1d "$tmp/temps"
    [[ $t == fail ]] && return 1
    echo "$t"
}
sleep() { echo slept >> "$tmp/slept"; }

# shellcheck source=/dev/null
source <(printf '%s\n' "$blocks")

## The reading.
f=$tmp/settings.txt
printf 'VICTORY_CONSOLE=series-x\nVICTORY_GPU_FILLED=0\nnoise\nVICTORY_GPU_FILLED=1\n' > "$f"
check "read: last wins" "$(settings_read "$f")" $'VICTORY_CONSOLE series-x\nVICTORY_GPU_FILLED 1'
printf 'VICTORY_CONSOLE=$(touch %s/owned)\nVICTORY_CONSOLE=`touch %s/owned`\n' "$tmp" "$tmp" > "$f"
printf 'VICTORY_VRAM_CAP_MIB=0\nLD_PRELOAD=/x\nVICTORY_BIN=/x\nVKD3D_CONFIG=x\nVICTORY_CONSOLE=series-s\r\n' >> "$f"
printf 'VICTORY_SKIP_BINK=1' >> "$f"
check "read: nothing taken" "$(settings_read "$f")" ""
check "read: nothing run" "$([[ -e $tmp/owned ]] && echo owned)" ""
mkfifo "$tmp/fifo"
check "read: no FIFO" "$(settings_read "$tmp/fifo")" ""
ln -s "$f" "$tmp/link"
printf 'VICTORY_CONSOLE=series-x\n' > "$f"
check "read: no link" "$(settings_read "$tmp/link")" ""
check "read: no file" "$(settings_read "$tmp/none")" ""
{ printf '%0300d\n' 0; printf 'VICTORY_HOST_RT=probes\n'; } > "$f"
check "read: a wide line is skipped" "$(settings_read "$f")" "VICTORY_HOST_RT probes"

## Applying the file: SANDBOX, HOME, args and the switches as the launcher has them.
apply() {
    (
        # shellcheck disable=SC2034
        native=$1 settings=$2 default_run=$3 SANDBOX=$tmp/sandbox HOME=/home/someone args=()
        eval "$apply_block"
        printf '%s\n' "${args[@]}"
    )
}
mkdir -p "$tmp/sandbox/home/victory-native"
printf 'VICTORY_RENDER_SCALE=own\nVICTORY_GPU_FILLED=0\nVICTORY_CONSOLE=series-x\n' > "$tmp/sandbox/home/victory-native/settings.txt"
got=$(VICTORY_GPU_FILLED=1 apply 1 1 1 | tail -n +2)
want=$'--setenv\nVICTORY_RENDER_SCALE\n\n--setenv\nVICTORY_CONSOLE\nseries-x
--setenv\nVICTORY_SETTINGS_FILE\n/home/someone/victory-native/settings.txt
--setenv\nVICTORY_SETTINGS_APPLIED\nVICTORY_RENDER_SCALE,VICTORY_CONSOLE
--setenv\nVICTORY_SETTINGS_PINNED\nVICTORY_GPU_FILLED\n--setenv\nVICTORY_MENU_RESTART\n1'
check "apply: the file under the caller" "$got" "$want"
got=$(apply 1 0 1 | tail -n +2)
check "apply: --no-settings" "$got" $'--setenv\nVICTORY_SETTINGS_FILE\n/home/someone/victory-native/settings-unused.txt\n--setenv\nVICTORY_SETTINGS_READ\n0'
check "apply: victory args" "$(apply 1 1 0 | tail -n +2)" "$got"
check "apply: not the native runtime" "$(apply 0 1 1)" ""
# The file itself a link: nothing applied.
mv "$tmp/sandbox/home/victory-native/settings.txt" "$tmp/real.txt"
ln -s "$tmp/real.txt" "$tmp/sandbox/home/victory-native/settings.txt"
check "apply: a linked file" "$(apply 1 1 1 | sed -n 2,4p)" $'--setenv\nVICTORY_SETTINGS_FILE\n/home/someone/victory-native/settings.txt'
rm "$tmp/sandbox/home/victory-native/settings.txt"
mv "$tmp/real.txt" "$tmp/sandbox/home/victory-native/settings.txt"
# A link anywhere on the way is not followed.
mv "$tmp/sandbox/home/victory-native" "$tmp/elsewhere"
ln -s "$tmp/elsewhere" "$tmp/sandbox/home/victory-native"
check "apply: a linked folder" "$(apply 1 1 1 | sed -n 2,4p)" $'--setenv\nVICTORY_SETTINGS_FILE\n/home/someone/victory-native/settings.txt'

## Starting again.
refusal() {
    # $1 seconds, $2 restarts so far, $3 temperatures, $4 GPU_TEMP_RESUME_C
    # (empty: unset); prints the refusal and how often it slept.
    local seconds=$1
    restarts=$2 native=1 settings=1 default_run=1 log=$tmp/run.log
    printf '%s\n' $3 > "$tmp/temps"
    : > "$tmp/slept"
    if [[ -n ${4:-} ]]; then
        echo "$(GPU_TEMP_RESUME_C=$4 restart_refusal "$seconds" 2>/dev/null)|$(wc -l < "$tmp/slept")"
    else
        echo "$(unset GPU_TEMP_RESUME_C; restart_refusal "$seconds" 2>/dev/null)|$(wc -l < "$tmp/slept")"
    fi
}
check "restart: no resume temperature set, no reading" "$(refusal 60 0 fail)" "|0"
check "restart: no resume temperature set, a hot GPU" "$(refusal 60 0 90)" "|0"
check "restart: a cool GPU" "$(refusal 60 0 60 68)" "|0"
check "restart: waits until cool" "$(refusal 60 2 '75 70 66' 68)" "|2"
check "restart: stays hot" "$(refusal 60 0 "$(printf '80 %.0s' {1..70})" 68)" "the GPU stayed above 68 C for 5 minutes|60"
check "restart: a decimal temperature" "$(refusal 60 0 '70.99 66.20' 68)" "|1"
check "restart: no temperature" "$(refusal 60 0 fail 68)" "no GPU temperature|0"
check "restart: odd temperature" "$(refusal 60 0 'N/A' 68)" "no GPU temperature|0"
check "restart: an odd resume temperature" "$(refusal 60 0 60 '6x')" "GPU_TEMP_RESUME_C is not a whole number|0"
check "restart: a short run" "$(refusal 5 0 60)" "the run lasted 5 s, under 20 s|0"
check "restart: three already" "$(refusal 60 3 60)" "started again 3 times in a row already|0"
: > "$tmp/run.log.stopped"
check "restart: the watchdog stopped it" "$(refusal 60 0 60)" "the watchdog stopped the title|0"
rm "$tmp/run.log.stopped"
check "restart: a test start" "$(native=1 settings=0 default_run=1 restarts=0 log=$tmp/run.log; restart_refusal 60)" "not a player start (no victory args, no --no-settings, no --shell)"
check "restart: the status" "$menu_restart_status" 75
# The count from the environment: anything but one digit stops restarts.
for v in 1 x '$(id)' 12 ''; do
    r=$(VS_MENU_RESTARTS=$v bash -c "$(printf '%s\n' "$(block restart)"); echo \$restarts")
    case $v in 1) want=1 ;; '') want=0 ;; *) want=3 ;; esac
    check "restart: count '$v'" "$r" "$want"
done
# The run's status reaches the script past tee, with pipefail and -e.
st=$(bash -c 'set -euo pipefail; status=0; (exit 75) | cat || status=${PIPESTATUS[0]}; echo $status')
check "restart: the status past tee" "$st" 75
check "launcher: --shell is not a player start" "$(grep -c '^if ((\$# || shell)); then default_run=0; fi$' "$launcher")" 1

## Whole launcher runs, with stubs for bwrap and nvidia-smi.
unset -f nvidia-smi sleep
w=$tmp/run
mkdir -p "$w/bin" "$w/game" "$w/vkd3d" "$w/xdg" "$w/home"
: > "$w/game/game_scarlett_master.exe"
: > "$w/victory"
: > "$w/vkd3d/libvkd3d-proton-d3d12.so"
: > "$w/vkd3d/libvkd3d-proton-d3d12core.so"
python3 -c 'import socket, sys; socket.socket(socket.AF_UNIX).bind(sys.argv[1])' "$w/xdg/wayland-test"
# bwrap: records its arguments (one a line) and exits with $W_STATUS.
cat > "$w/bin/bwrap" << 'EOF'
#!/bin/bash
printf '%s\n' "$@" > "$W_DIR/bwrap.args"
echo "bwrap ran" >> "$W_DIR/bwrap.calls"
[[ -z ${W_SLEEP:-} ]] || sleep "$W_SLEEP"
exit "${W_STATUS:-0}"
EOF
# nvidia-smi: records each query; answers memory.total and memory.used
# with $W_SMI, memory.used and temperature.gpu with a cool, half-empty card;
# nothing at all when $W_SMI is empty.
cat > "$w/bin/nvidia-smi" << 'EOF'
#!/bin/bash
printf '%s\n' "$*" >> "$W_DIR/smi.calls"
[[ -n ${W_SMI:-} ]] || exit 9
case $* in
    *temperature*) echo "3000, 50" ;;
    *) echo "$W_SMI" ;;
esac
EOF
chmod +x "$w/bin/bwrap" "$w/bin/nvidia-smi"
# Has this machine an amdgpu card (the budget would come from it)?
amd=0
for d in /sys/class/drm/card[0-9]*/device; do [[ -r $d/mem_info_vram_total ]] && amd=1; done
launch() {
    # The launcher with a clean environment: NAME=value arguments first,
    # then the launcher's own.
    local envs=()
    while [[ ${1:-} == *=* ]]; do envs+=("$1"); shift; done
    rm -f "$w/bwrap.args" "$w/bwrap.calls" "$w/smi.calls"
    rm -rf "$w/sandbox/logs"
    env -i PATH="$w/bin:/usr/bin:/bin" HOME="$w/home" USER=tester LANG=C.UTF-8 \
        XDG_RUNTIME_DIR="$w/xdg" WAYLAND_DISPLAY=wayland-test W_DIR="$w" \
        GAME_DIR="$w/game" SANDBOX="$w/sandbox" VICTORY_BIN="$w/victory" VKD3D_LIB="$w/vkd3d" \
        CLAMP_COMPILE=0 "${envs[@]}" bash "$launcher" --no-audio --no-pad "$@" > "$w/out" 2>&1
}
setenv() {
    # The value bwrap got for --setenv $1 (the last one), or "unset".
    awk -v n="$1" 'prev == "--setenv" && $0 == n { getline v; val = v; got = 1 } { prev = $0 } END { print got ? val : "unset" }' "$w/bwrap.args"
}
st=0; launch W_SMI='12288, 1641' || st=$?
check "run: starts" "$st" 0
check "run: the budget from the card" "$(setenv VICTORY_VRAM_CAP_MIB)" 7347
check "run: the mip drop under 16 GB" "$(setenv VICTORY_TEXTURE_MIP_DROP)" auto
check "run: the VRAM said" "$(grep -c '^VRAM: 1641 of 12288 MiB in use (nvidia-smi); host textures capped at 7347 MiB$' "$w/out")" 1
check "run: no watchdog by default" "$(ls "$w/sandbox/logs/"*.guard 2>/dev/null | wc -l)" 0
check "run: nvidia-smi asked once, for the budget only" "$(cat "$w/smi.calls")" "--query-gpu=memory.total,memory.used --format=csv,noheader,nounits"
check "run: the title is run" "$(tail -4 "$w/bwrap.args" | tr '\n' ' ')" "/opt/victory/victory run /game/game_scarlett_master.exe --execute "
check "run: the clearenv sandbox" "$(grep -c -x -e --clearenv -e --unshare-all "$w/bwrap.args")" 2
check "run: no clamp DXBC with CLAMP_COMPILE=0" "$(setenv VICTORY_CLAMP_DXBC)" unset
check "run: a default switch" "$(setenv VICTORY_CONSOLE)" series-x
st=0; launch W_SMI='24576, 1641' || st=$?
check "run: a 24 GB card" "$st/$(setenv VICTORY_VRAM_CAP_MIB)/$(setenv VICTORY_TEXTURE_MIP_DROP)" "0/19635/unset"
st=0; launch W_SMI='8192, 7000' || st=$?
check "run: the budget's floor" "$(setenv VICTORY_VRAM_CAP_MIB)" 1024
st=0; launch W_SMI='12288, 1641' VRAM_RESERVE_MIB=2000 || st=$?
check "run: VRAM_RESERVE_MIB" "$(setenv VICTORY_VRAM_CAP_MIB)" 8647
st=0; launch W_SMI='12288, 1641' VICTORY_VRAM_CAP_MIB=5000 || st=$?
check "run: the caller's budget wins" "$st/$(setenv VICTORY_VRAM_CAP_MIB)" 0/5000
st=0; launch W_SMI='12288, 1641' VICTORY_VRAM_CAP_MIB=5000x || st=$?
check "run: a bad budget is refused" "$st/$([[ -e $w/bwrap.calls ]] && echo ran)" 1/
if ((!amd)); then
    st=0; launch W_SMI= || st=$?
    check "run: no card reading, no budget: not started" "$st/$([[ -e $w/bwrap.calls ]] && echo ran)" 1/
    check "run: says why" "$(grep -c 'set VICTORY_VRAM_CAP_MIB' "$w/out")" 1
    st=0; launch W_SMI= VICTORY_VRAM_CAP_MIB=0 || st=$?
    check "run: no card reading, budget 0 asked" "$st/$(setenv VICTORY_VRAM_CAP_MIB)" 0/0
else
    echo "launcher-test: this machine has an amdgpu card; the no-reading cases are skipped" >&2
fi
# The watchdog when asked for: it needs a reading first.
st=0; launch W_SMI= VICTORY_VRAM_CAP_MIB=4000 GPU_TEMP_STOP_C=85 || st=$?
check "run: a watchdog without nvidia-smi is refused" "$st/$([[ -e $w/bwrap.calls ]] && echo ran)" 1/
st=0; launch W_SMI='12288, 1641' GPU_TEMP_PAUSE_C=80 || st=$?
check "run: a pause without a resume is refused" "$st" 1
st=0; launch W_SMI='12288, 1641' GPU_TEMP_PAUSE_C=80 GPU_TEMP_RESUME_C=85 || st=$?
check "run: a resume above the pause is refused" "$st" 1
st=0; launch W_SMI='12288, 1641' GPU_TEMP_STOP_C=8x || st=$?
check "run: an odd limit is refused" "$st" 1
st=0; launch W_SMI='12288, 1641' W_SLEEP=1.6 VRAM_LIMIT_MIB=11000 GPU_TEMP_STOP_C=85 || st=$?
check "run: the watchdog when asked" "$st/$(ls "$w/sandbox/logs/"*.guard 2>/dev/null | wc -l)" 0/1
check "run: the watchdog reads the card" "$(grep -c -x -- '--query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits' "$w/smi.calls" | awk '{ print ($1 >= 2) }')" 1
check "run: the watchdog did not stop a cool card" "$([[ -e $(ls "$w/sandbox/logs/"*.log | head -1).stopped ]] && echo stopped)" ""
# The menu's restart: a short run that asks for it is not started again, and
# no temperature is read for it.
st=0; launch W_SMI='12288, 1641' W_STATUS=75 || st=$?
check "run: the menu's status, a short run" "$st/$(grep -c 'not started again: the run lasted' "$w/out")" 75/1
check "run: no temperature read for the restart" "$(grep -c temperature "$w/smi.calls")" 0
st=0; launch W_SMI='12288, 1641' --native || st=$?
check "run: --native is accepted" "$st/$(tail -4 "$w/bwrap.args" | head -1)" 0//opt/victory/victory
st=0; launch W_SMI='12288, 1641' -- replay /home/x.vrc || st=$?
check "run: victory args" "$st/$(tail -2 "$w/bwrap.args" | tr '\n' ' ')" "0/replay /home/x.vrc "
check "run: victory args leave the file out" "$(setenv VICTORY_SETTINGS_READ)" 0
# The pause file: in a folder only the host writes, read-only inside.
st=0; launch W_SMI='12288, 1641' || st=$?
check "run: the pause file's folder" "$(grep -A2 -x -- --ro-bind "$w/bwrap.args" | grep -A1 -x -- "$w/sandbox/control" | tail -1)" /run/victory
check "run: the pause file" "$(setenv VICTORY_PAUSE_FILE)" /run/victory/pause
# Folders the title replaced with links are refused before mkdir follows them.
mkdir -p "$w/elsewhere"
ln -s "$w/elsewhere" "$w/sandbox/home/victory-native-link"
rm -rf "$w/sandbox/home/victory-native"
mv "$w/sandbox/home/victory-native-link" "$w/sandbox/home/victory-native"
st=0; launch W_SMI='12288, 1641' || st=$?
check "run: a linked victory-native is refused" "$st/$([[ -e $w/bwrap.calls ]] && echo ran)/$(ls -A "$w/elsewhere" | wc -l)" 1//0
rm "$w/sandbox/home/victory-native"
rm -rf "$w/sandbox/control"
ln -s "$w/elsewhere" "$w/sandbox/control"
st=0; launch W_SMI='12288, 1641' || st=$?
check "run: a linked control folder is refused" "$st/$([[ -e $w/bwrap.calls ]] && echo ran)" 1/
rm "$w/sandbox/control"

echo "launcher-test: $passed passed, $failed failed"
((failed == 0))
