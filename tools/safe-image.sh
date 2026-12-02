#!/usr/bin/env bash
# tools/safe-image.sh <input> <output.png> [magick options...]
#
# Re-encodes an untrusted image (a frame or dump from ~/sandbox/untrusted, a
# reference capture) to a plain 8-bit PNG with ImageMagick run inside
# bubblewrap: no network, an empty /tmp, /usr and the ImageMagick policy
# read-only, the input read-only at /in/<name>, only the output's folder
# writable (at /out), resource limits on. Only the re-encoded file is looked
# at or read by other tools (the owner's rule: untrusted pictures are viewed
# only after this). Metadata and profiles are stripped.
#
# Extra options go between the input and the output, e.g. a crop or a
# resize: `tools/safe-image.sh in.webp out.png -resize 960x540!`.
# The output must not be inside ~/sandbox/untrusted (it would not be any
# safer there) unless SAFE_IMAGE_ANYWHERE=1.
set -euo pipefail
if (($# < 2)); then
    sed -n '2,/^set -e/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2
    exit 2
fi
in=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
shift 2
[[ -f $in ]] || { echo "not a file: $in" >&2; exit 2; }
[[ $out == *.png ]] || { echo "the output must end in .png: $out" >&2; exit 2; }
untrusted=$(realpath -m -- "$HOME/sandbox/untrusted")
if [[ $out == "$untrusted"/* && ${SAFE_IMAGE_ANYWHERE:-0} != 1 ]]; then
    echo "refusing to write into $untrusted (SAFE_IMAGE_ANYWHERE=1 to allow)" >&2
    exit 2
fi
outdir=$(dirname -- "$out")
mkdir -p -- "$outdir"
name=in.$(basename -- "$in" | sed 's/.*\.//; s/[^A-Za-z0-9]//g')
policy=()
for d in /etc/ImageMagick-7 /etc/ImageMagick-6; do
    [[ -d $d ]] && policy+=(--ro-bind "$d" "$d")
done
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib /lib64 --symlink usr/bin /bin \
    "${policy[@]}" \
    --proc /proc --dev /dev --tmpfs /tmp \
    --ro-bind "$in" "/in/$name" --bind "$outdir" /out --chdir /out \
    --setenv PATH /usr/bin --setenv MAGICK_TEMPORARY_PATH /tmp \
    magick -limit memory 1GiB -limit map 2GiB -limit disk 2GiB -limit time 120 \
    -limit width 32KP -limit height 32KP \
    "/in/$name" -auto-orient "$@" -strip -depth 8 "PNG24:/out/$(basename -- "$out")"
