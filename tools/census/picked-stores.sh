#!/usr/bin/env bash
# Lists the programs of a shader archive that store through views no
# used-resource entry names, first of all those that store through a view
# they pick from the view heap by an index they compute (victory-shader's
# picked.rs; `VICTORY_PICKED_STORES` of `victory translate`). The list goes
# to target/census/picked-stores.txt, the walk's summary to standard output.
#
# The list is made from the title's archive (its containers' names and
# hashes), so it is never committed (docs/asset-policy.md): it is written
# under target/, which git ignores, and nowhere else.
#
# Offline: no device is opened and the title is not run. Build and walk run
# inside the build sandbox (build-sandboxed.sh, kept beside the work tree),
# which sees the archive's folder read-only and writes only into the work
# tree.
#
# Usage: tools/census/picked-stores.sh <shaders.rpf> [<list under target/>]
#   SANDBOX=<build-sandboxed.sh>   default: the one beside the work tree
#   VICTORY_HOST_MAX_WAVE=<n>      default 32, as on the cards we run on
#                                  (the list does not depend on it)
set -euo pipefail

archive=$(realpath -- "${1:?usage: $0 <shaders.rpf> [<list>]}")
W=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=$(realpath -m -- "${2:-$W/target/census/picked-stores.txt}")
B=${SANDBOX:-$W/../build-sandboxed.sh}
case $out in
    "$W"/target/*) ;;
    *) echo "the list must be under $W/target: the sandbox writes only into the work tree, and a list made from the title's archive stays out of what git tracks" >&2; exit 2 ;;
esac
mkdir -p -- "$(dirname -- "$out")"

"$B" "$W" cargo build --profile diag -p victory --features diagnostics -j 16 --locked
EXTRA_RO=$(dirname -- "$archive") "$B" "$W" env \
    VICTORY_HOST_MAX_WAVE="${VICTORY_HOST_MAX_WAVE:-32}" \
    VICTORY_PICKED_STORES="$out" \
    "$W/target/diag/victory" translate "$archive" | sed -n '1,/^picked stores/p'
