#!/usr/bin/env bash
# Builds vkd3d-proton as native Linux libraries (the host D3D12 the
# launcher loads), inside the build sandbox: no network, an empty home,
# only the source folder and the install prefix writable.
#
# Usage: tools/linux/build-vkd3d-proton.sh <vkd3d-proton source> [prefix]
#   prefix  default $HOME/.local/vkd3d-proton (the launcher's VKD3D_LIB is
#           <prefix>/lib)
#   JOBS=8  build with that many jobs (default: ninja's choice, every core)
#
# Get the source yourself first (this script downloads nothing). The
# revision every measured run used:
#   git clone https://github.com/HansKristian-Work/vkd3d-proton
#   cd vkd3d-proton
#   git checkout 2576c0b4adfae4a76d4c89d8cf5ec4f5ca795cff
#   git submodule update --init --recursive
# Newer revisions are untested.
#
# Needs meson, ninja, glslang (glslang or glslangValidator), widl (Wine's
# IDL compiler: on Arch it comes with wine or wine-staging; vkd3d-proton's
# meson setup stops without it), a C/C++ compiler and git.
set -euo pipefail

here=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
case ${1:-} in -h|--help|'') sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
src=$(realpath -- "$1")
prefix=${2:-$HOME/.local/vkd3d-proton}
[[ -f $src/meson.build && -f $src/subprojects/dxil-spirv/meson.build ]] ||
    { echo "$src is not a vkd3d-proton tree with its submodules (git submodule update --init --recursive)" >&2; exit 1; }
for tool in meson ninja; do
    command -v "$tool" > /dev/null || { echo "missing: $tool" >&2; exit 1; }
done
# The names vkd3d-proton's meson.build looks for.
command -v glslang > /dev/null || command -v glslangValidator > /dev/null ||
    { echo "missing: glslang (glslang or glslangValidator)" >&2; exit 1; }
command -v widl > /dev/null || command -v widl-stable > /dev/null ||
    { echo "missing: widl, Wine's IDL compiler (on Arch: wine or wine-staging)" >&2; exit 1; }
mkdir -p "$prefix"
prefix=$(realpath -- "$prefix")
rev=$(git -C "$src" rev-parse HEAD 2>/dev/null || echo unknown)
[[ $rev == 2576c0b4adfae4a76d4c89d8cf5ec4f5ca795cff ]] ||
    echo "note: vkd3d-proton $rev, not the tested 2576c0b4" >&2

build=build-victory
if [[ ! -f $src/$build/build.ninja ]]; then
    EXTRA_RW=$prefix "$here/build-sandboxed.sh" "$src" \
        meson setup "$build" --buildtype=release --prefix="$prefix" --libdir=lib
fi
# A generated header is sometimes not ready on the first pass: once more.
jobs=()
if [[ -n ${JOBS:-} ]]; then jobs=(-j "$JOBS"); fi
EXTRA_RW=$prefix "$here/build-sandboxed.sh" "$src" ninja -C "$build" "${jobs[@]}" install ||
    EXTRA_RW=$prefix "$here/build-sandboxed.sh" "$src" ninja -C "$build" "${jobs[@]}" install
for f in libvkd3d-proton-d3d12.so libvkd3d-proton-d3d12core.so; do
    [[ -f $prefix/lib/$f ]] || { echo "not built: $prefix/lib/$f" >&2; exit 1; }
done
echo "vkd3d-proton installed in $prefix/lib (the launcher's default VKD3D_LIB is \$HOME/.local/vkd3d-proton/lib)"
