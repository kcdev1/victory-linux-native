#!/usr/bin/env bash
# tools/disasm.sh [--fresh] [-o DIR] HASH...
#
# The native (RDNA2) listing of console shaders by their 16-digit hash (or a
# unique prefix): `victory shader-info --disasm` run inside the build sandbox
# (build-sandboxed.sh in the work folder: no network, empty home) with
# the game folder read-only. The archive and offset come from the index of
# tools/shader-names (run `tools/shader-names build` once). Every stage is
# there, compute too: compute programs are packed records of shaders.rpf like
# the others (`indirect_diffuse_lighting:CS_...` at their own offsets).
#
# Each listing is kept in ~/.cache/victory-rf/disasm/<hash>.txt (outside the
# repo: it is the game's code) and printed, or copied to DIR/<hash>-<name>.txt
# with -o. --fresh makes it again.
#
# The listing: the header line (archive@offset name: stage and size), the
# root parameters and used resources, the stage's inputs/outputs, then one
# line per instruction (`offset: words  mnemonic operands`), which
# tools/gcn_emu.py reads.
#
# Environment: VICTORY_BIN (default: this tree's target/diag or
# target/release victory), VICTORY_WORK (the folder with build-sandboxed.sh;
# default: the folder above this worktree), VICTORY_GAME (the game folder;
# default: the archive's folder as the census recorded it). A build with
# `shader-info --at` (agent/rftools on) decodes only the wanted programs
# (seconds); an older one lists all 26,000 programs (about a minute, 4.5 GB
# streamed and filtered, never stored).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tree=$(dirname -- "$here")
work=${VICTORY_WORK:-$(dirname -- "$tree")}
[[ -x $work/build-sandboxed.sh ]] || { echo "no build-sandboxed.sh in $work (set VICTORY_WORK)" >&2; exit 2; }
cache=${XDG_CACHE_HOME:-$HOME/.cache}/victory-rf/disasm
fresh=0 out=''
while (($#)); do
    case $1 in
        --fresh) fresh=1 ;;
        -o) out=$2; shift ;;
        -h|--help) sed -n '2,/^set -e/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) break ;;
    esac
    shift
done
(($#)) || { echo "usage: tools/disasm.sh [--fresh] [-o DIR] HASH..." >&2; exit 2; }
if [[ -z ${VICTORY_BIN:-} ]]; then
    for b in "$tree/target/diag/victory" "$tree/target/release/victory"; do
        [[ -x $b ]] && { VICTORY_BIN=$b; break; }
    done
fi
[[ -x ${VICTORY_BIN:-} ]] || { echo "no victory binary (set VICTORY_BIN)" >&2; exit 2; }
# The sandbox binds the tree that holds the binary (its target/ folder's parent).
bintree=$(cd -- "$(dirname -- "$VICTORY_BIN")/../.." && pwd)
mkdir -p "$cache"

declare -A want_off want_name
for q in "$@"; do
    rows=$(python3 -I "$here/shader-names" --tsv "$q" 2>/dev/null | awk -F'\t' '$1 ~ /^[0-9a-f]{16}$/') || true
    n=$(printf '%s' "$rows" | grep -c . || true)
    if ((n != 1)); then
        echo "$q: $n shaders match in the index (want exactly one; tools/shader-names $q)" >&2
        exit 1
    fi
    IFS=$'\t' read -r hash name stage archive offset <<< "$rows"
    [[ -z ${VICTORY_GAME:-} ]] || archive=$VICTORY_GAME/$(basename -- "$archive")
    want_off[$hash]="$archive@$offset"
    want_name[$hash]=$name
done

todo=()
for h in "${!want_off[@]}"; do
    [[ $fresh == 0 && -s $cache/$h.txt ]] || todo+=("$h")
done
if ((${#todo[@]})); then
    # Grouped by archive: one sandboxed run each.
    declare -A by_archive
    for h in "${todo[@]}"; do
        a=${want_off[$h]%@*}
        by_archive[$a]+="${want_off[$h]#*@},"
    done
    tmp=$(mktemp -d "$cache/run.XXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    for a in "${!by_archive[@]}"; do
        offs=${by_archive[$a]%,}
        [[ -f $a ]] || { echo "archive not found: $a" >&2; exit 1; }
        args=(shader-info --disasm)
        if grep -aq -- 'tools/disasm.sh' "$VICTORY_BIN"; then
            args+=(--at "$offs")
        else
            echo "($VICTORY_BIN has no shader-info --at: listing every program of $(basename -- "$a"), about a minute)" >&2
        fi
        # Split the listing into one file per wanted header line
        # (`<archive>@<offset> <name>: ...`); a block ends at the next header.
        EXTRA_RO=$(dirname -- "$a") "$work/build-sandboxed.sh" "$bintree" "$VICTORY_BIN" "${args[@]}" "$a" 2>"$tmp/err" \
            | awk -v arch="$a" -v offs="$offs" -v dir="$tmp" '
                BEGIN { n = split(offs, o, ","); for (i = 1; i <= n; i++) w[tolower(o[i])] = 1 }
                index($0, arch "@") == 1 {
                    if (f != "") close(f)
                    f = ""
                    rest = substr($0, length(arch) + 2); split(rest, p, /[ :]/)
                    if (tolower(p[1]) in w) f = dir "/" tolower(p[1]) ".txt"
                }
                f != "" { print > f }
                /^containers found/ { if (f != "") close(f); f = "" }'
        status=${PIPESTATUS[0]}
        ((status == 0)) || { echo "shader-info failed ($status):" >&2; tail -5 "$tmp/err" >&2; exit 1; }
    done
    for h in "${todo[@]}"; do
        off=${want_off[$h]#*@}
        if [[ -s $tmp/${off,,}.txt ]]; then
            { echo "# tools/disasm.sh $h ${want_name[$h]} ($(basename -- "$VICTORY_BIN") $(stat -c %y "$VICTORY_BIN" | cut -c1-19))"
              cat "$tmp/${off,,}.txt"; } > "$cache/$h.txt"
        else
            echo "$h: no program at ${want_off[$h]} in the listing" >&2
        fi
    done
fi
for q in "$@"; do
    for h in "${!want_off[@]}"; do
        [[ $h == "${q,,}"* && -s $cache/$h.txt ]] || continue
        if [[ -n $out ]]; then
            mkdir -p -- "$out"
            short=$(printf '%s' "${want_name[$h]}" | sed -E 's/.*://; s/(_[0-9a-f]{8})?_Wrapped$//')
            /usr/bin/cp -f "$cache/$h.txt" "$out/$h-$short.txt"
            echo "$out/$h-$short.txt ($(grep -cE '^ +[0-9a-f]{6}: ' "$cache/$h.txt") instructions)"
        else
            cat "$cache/$h.txt"
        fi
    done
done
