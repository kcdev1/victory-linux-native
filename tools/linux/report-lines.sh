#!/usr/bin/env bash
# Prints the lines of a run's log worth sending with a report, without
# colour codes and with your home folder, user name and host name replaced
# (the sandbox's home is your real home's path, and the sandbox keeps the
# host name, so the raw log can hold them).
#
# Usage: tools/linux/report-lines.sh <log> [more patterns ...]
#        tools/linux/report-lines.sh --all <file>
#   log    $SANDBOX/logs/victory-native-<date>.log (the launcher prints it)
#   --all  every line of the file, with the same replacements (for
#          crashes.log, or kernel lines saved to a file)
#
# Read what it prints before you post it.
set -euo pipefail

case ${1:-} in -h|--help|'') sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
all=0
if [[ $1 == --all ]]; then
    all=1
    shift
    (($# == 1)) || { echo "usage: report-lines.sh --all <file>" >&2; exit 2; }
fi
log=$1
shift
[[ -f $log ]] || { echo "no log at $log" >&2; exit 1; }
patterns=(
    '^VRAM: '
    '^Gamepad: '
    '^Settings menu'
    'host texture memory is capped'
    'argument clamp: '
    'pipeline prebuild done'
    'shaders from the cache and translated so far'
    ' fps, [0-9.]+ ms/frame'
    'frame stats: '
    'unhandled exception|panicked|exit code|device removed|DEVICE_LOST|VIctory: signal'
    'watchdog: '
    "$@"
)
re=$(IFS='|'; echo "${patterns[*]}")
((all)) && re=''
user=${USER:-$(id -un)}
host=$(uname -n)
# A sed pattern that matches $1 literally.
quote() { printf '%s' "$1" | sed -e 's/[]\/$*.^[#]/\\&/g'; }
sed -e 's/\x1b\[[0-9;]*m//g' -- "$log" |
    grep -E -- "$re" |
    sed -e "s#$(quote "$HOME")#~#g" -e "s#/home/$(quote "$user")#~#g" \
        -e "s#\\b$(quote "$user")\\b#USER#g" -e "s#\\b$(quote "$host")\\b#HOST#g"
