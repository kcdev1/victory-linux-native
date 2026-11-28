#!/usr/bin/env bash
# Runs a build inside bubblewrap, so build scripts and proc macros never
# run on the host with your home and the network:
#   - no network (fetch first on the host: `cargo fetch` and `git clone`
#     download without running anything)
#   - /usr, /etc and the Rust toolchain read-only
#   - a separate Cargo home ($BUILD_CARGO_HOME), not ~/.cargo
#   - an empty home; only the source folder (and EXTRA_RW folders) writable
#
# Usage: tools/linux/build-sandboxed.sh <source dir> <command> [args...]
#   e.g. tools/linux/build-sandboxed.sh . cargo build --release --locked -p victory
#   EXTRA_RO=/a:/b    more read-only folders, at the same path
#   EXTRA_RW=/c       more writable folders (e.g. an install prefix)
#   TOOLCHAIN=<dir>   the Rust toolchain (default: the channel that
#                     <source dir>/rust-toolchain.toml names, under
#                     $RUSTUP_HOME or ~/.rustup); left out when missing
#   BUILD_CARGO_HOME  default $HOME/sandbox/build/cargo-home
#   BUILD_CPUS=8-15   keep the build to those cores, at low priority
#                     (default all: no pinning)
#
# Fill the Cargo home on the host first (downloads only, runs nothing):
#   CARGO_HOME=~/sandbox/build/cargo-home cargo fetch --locked
set -euo pipefail

SRC=$(realpath -- "$1"); shift
channel=
if [[ -f $SRC/rust-toolchain.toml ]]; then
    channel=$(sed -nE 's/^channel *= *"([A-Za-z0-9._-]+)".*/\1/p' "$SRC/rust-toolchain.toml" | head -1)
fi
TC=${TOOLCHAIN:-${RUSTUP_HOME:-$HOME/.rustup}/toolchains/${channel:-stable}-x86_64-unknown-linux-gnu}
BUILD_CARGO_HOME=${BUILD_CARGO_HOME:-$HOME/sandbox/build/cargo-home}
mkdir -p "$BUILD_CARGO_HOME"

extra=()
IFS=: read -ra ro <<< "${EXTRA_RO:-}"
for d in "${ro[@]}"; do [[ -n $d ]] && extra+=(--ro-bind "$d" "$d"); done
IFS=: read -ra rw <<< "${EXTRA_RW:-}"
for d in "${rw[@]}"; do [[ -n $d ]] && { mkdir -p "$d"; extra+=(--bind "$d" "$d"); }; done

path=/usr/bin
if [[ -d $TC ]]; then
    extra+=(--ro-bind "$TC" "$TC")
    path=$TC/bin:/usr/bin
elif [[ ${1:-} == cargo* || ${1:-} == rustc ]]; then
    echo "no Rust toolchain at $TC (install it with rustup, or set TOOLCHAIN)" >&2
    exit 1
fi

pin=()
if [[ ${BUILD_CPUS:-all} != all ]] && command -v taskset > /dev/null; then
    pin=(taskset -c "$BUILD_CPUS" nice -n 10)
fi

exec "${pin[@]}" bwrap \
    --unshare-all --new-session --die-with-parent --clearenv \
    --ro-bind /usr /usr \
    --symlink usr/lib /lib --symlink usr/lib /lib64 \
    --symlink usr/bin /bin --symlink usr/bin /sbin \
    --ro-bind /etc /etc \
    --proc /proc --dev /dev --tmpfs /tmp \
    --tmpfs "$HOME" \
    --bind "$BUILD_CARGO_HOME" "$HOME/.cargo" \
    --bind "$SRC" "$SRC" \
    "${extra[@]}" \
    --chdir "$SRC" \
    --setenv HOME "$HOME" --setenv USER "$USER" --setenv LANG C.UTF-8 \
    --setenv PATH "$path" \
    --setenv CARGO_HOME "$HOME/.cargo" \
    --setenv CARGO_NET_OFFLINE true \
    "$@"
