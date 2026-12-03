#!/usr/bin/env bash
# Runs VIctory's native Linux runtime, and the title it loads into its own
# process, inside a bubblewrap sandbox:
#   - no network (own network namespace: no host TCP, no abstract sockets,
#     so no X11, D-Bus or Docker sockets either)
#   - a throwaway home ($SANDBOX/home) holding VIctory's cache, saves and
#     settings; the real home is not visible at all
#   - the game folder and VIctory's binaries read-only
#   - only the GPU device nodes, and the gamepads' evdev nodes
#   - the Wayland socket and the PipeWire/Pulse socket only, never X11
#   - an empty environment apart from what is set below
#   - its own session and process namespace (no TIOCSTI, no ptrace of
#     other processes)
#
# Usage:
#   GAME_DIR=<your game folder> tools/linux/victory-sandbox.sh [--no-audio] [--no-pad] [--no-settings] [--shell] [-- <victory args>]
#
# With no victory args it runs the title:
#   victory run /game/game_scarlett_master.exe --execute
# Inside the sandbox the game folder is /game.
#
#   --native    accepted and ignored (the native runtime is the only route)
#   --no-audio  do not bind the PipeWire/Pulse socket. The socket gives the
#               title playback AND microphone capture (it still cannot send
#               anything anywhere).
#   --no-pad    do not pass gamepads in. By default every connected joystick
#               device (evdev and js nodes only, no hidraw) is passed; a
#               physical pad wins over Steam Input's virtual copy of it.
#               Connect the pad before starting (no hotplug).
#   --no-settings  do not apply the settings menu's file (below); for test
#               runs, so a player's choices never change a measured run
#   --shell     open a bash shell inside the sandbox instead
#
# Paths (environment variables, with their defaults):
#   GAME_DIR     your own copy of the game (required)
#   GAME_EXE     the executable in it (game_scarlett_master.exe)
#   SANDBOX      the sandbox's writable folder ($HOME/sandbox/untrusted)
#   VICTORY_BIN  the runtime (<repository>/target/release/victory)
#   VKD3D_LIB    native vkd3d-proton's lib folder ($HOME/.local/vkd3d-proton/lib)
#   CLAMP_DIR    the compiled indirect argument clamp ($HOME/.cache/victory-clamp)
#   CLAMP_COMPILE  auto (compile it with Wine when Wine and mingw-w64 are
#                installed, else use the clamp the runtime emits), 1 (compile
#                or stop), 0 (never compile)
#
# Texture budget: VICTORY_VRAM_CAP_MIB, VRAM_RESERVE_MIB (below).
# Optional GPU watchdog (NVIDIA, through nvidia-smi; off unless one is set):
#   VRAM_LIMIT_MIB     stop the title when the card's memory in use (all
#                      processes) goes over this many MiB
#   GPU_TEMP_STOP_C    stop the title at this GPU temperature
#   GPU_TEMP_PAUSE_C   pause the title at this temperature ...
#   GPU_TEMP_RESUME_C  ... until the card is back at this one (needed with
#                      GPU_TEMP_PAUSE_C); the settings menu's restart also
#                      waits for it when it is set
#
# Settings menu: F1 in the title's window. Its changes are kept in
# $SANDBOX/home/victory-native/settings.txt and applied at the next start
# that runs the title with no victory args. That file is written from
# inside the sandbox, so it is never sourced: only NAME=value lines from the
# list below are taken, and your own VICTORY_* switches still win. Its
# RESTART NOW ends the run with status 75, and this script starts it again
# (3 times at most, after a run of 20 s at least).
#
# Debug variables passed through from your shell: VICTORY_* (except the path
# ones, which are fixed below), VKD3D_*, DXVK_*, SDL_LOGGING.
#
# Everything under $SANDBOX is written by untrusted code: do not run or open
# anything from there outside the sandbox.

set -euo pipefail
# For a start again after the settings menu's RESTART NOW (at the end).
orig_args=("$@")

# This script's own path, also when it is started through a link.
SELF=$(realpath -- "${BASH_SOURCE[0]}")
HERE=${SELF%/*}
REPO=$(cd -- "$HERE/../.." && pwd)
SANDBOX=${SANDBOX:-$HOME/sandbox/untrusted}
GAME_EXE=${GAME_EXE:-game_scarlett_master.exe}

die() { echo "$*" >&2; exit 1; }

# The native runtime is the only route here; the settings blocks below
# still read the flag.
native=1 audio=1 pad=1 shell=0 settings=1
while (($#)); do
    case $1 in
        --native) ;;
        --no-audio) audio=0 ;;
        --no-pad) pad=0 ;;
        --no-settings) settings=0 ;;
        --shell) shell=1 ;;
        --) shift; break ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) break ;;
    esac
    shift
done
# The title's own start (no victory args, no --shell): the only one the
# settings menu's file applies to.
default_run=1
if (($# || shell)); then default_run=0; fi

: "${GAME_DIR:?set GAME_DIR to the folder of your own copy of the game}"
[[ -d $GAME_DIR ]] || die "missing game folder: $GAME_DIR"
[[ $GAME_EXE =~ ^[A-Za-z0-9_.-]+$ ]] || die "GAME_EXE must be a plain file name"
: "${XDG_RUNTIME_DIR:?}" "${WAYLAND_DISPLAY:?no Wayland session}"
[[ -S $XDG_RUNTIME_DIR/$WAYLAND_DISPLAY ]] || die "no Wayland socket"
command -v bwrap > /dev/null || die "bubblewrap (bwrap) is not installed"
mkdir -p "$SANDBOX/home" "$SANDBOX/logs"

args=(
    --unshare-all --new-session --die-with-parent
    --clearenv
    --ro-bind /usr /usr
    --symlink usr/lib /lib --symlink usr/lib /lib64
    --symlink usr/bin /bin --symlink usr/bin /sbin
    --ro-bind /etc /etc --ro-bind /sys /sys
    --proc /proc --dev /dev --tmpfs /dev/shm --tmpfs /tmp
    --bind "$SANDBOX/home" "$HOME"
    --ro-bind "$GAME_DIR" /game
    --perms 0700 --dir "$XDG_RUNTIME_DIR"
    --ro-bind "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY" "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY"
    --chdir "$HOME"
    --setenv HOME "$HOME"
    --setenv USER "$USER"
    --setenv PATH /usr/bin
    --setenv LANG "${LANG:-C.UTF-8}"
    --setenv XDG_RUNTIME_DIR "$XDG_RUNTIME_DIR"
    --setenv WAYLAND_DISPLAY "$WAYLAND_DISPLAY"
    --setenv XDG_SESSION_TYPE wayland
)

# The native runtime: an ELF victory and vkd3d-proton built as Linux
# libraries (tools/linux/build-sandboxed.sh and build-vkd3d-proton.sh).
VICTORY_BIN=${VICTORY_BIN:-$REPO/target/release/victory}
VKD3D_LIB=${VKD3D_LIB:-$HOME/.local/vkd3d-proton/lib}
for f in "$VICTORY_BIN" "$VKD3D_LIB/libvkd3d-proton-d3d12.so" "$VKD3D_LIB/libvkd3d-proton-d3d12core.so"; do
    [[ -f $f ]] || die "missing: $f"
done

# The indirect argument clamp (without a clamp every indirect execution is
# dropped). Linux has no HLSL compiler, so it is compiled once per source
# version with Wine's D3DCompile, in a fresh throwaway prefix inside its own
# sandbox with no network, and handed in read-only. Every measured run used
# this compiled clamp. Without Wine the runtime emits the clamp as DXIL
# itself; that path builds and passes its tests, but no run of the title on
# it has been measured.
CLAMP_COMPILE=${CLAMP_COMPILE:-auto}
CLAMP_DIR=${CLAMP_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/victory-clamp}
clamp=
case $CLAMP_COMPILE in
    0) ;;
    1|auto)
        if command -v wine > /dev/null && command -v wineboot > /dev/null && command -v x86_64-w64-mingw32-gcc > /dev/null; then
            clamp_src=$REPO/crates/victory-gpu/src/indirect.rs
            hlsl=$(awk '/^const SOURCE: &str = r#"$/{f=1; next} /^"#;$/{f=0} f' "$clamp_src")
            [[ -n $hlsl ]] || die "no clamp source in $clamp_src"
            clamp=$CLAMP_DIR/clamp-$(printf '%s\n' "$hlsl" | sha256sum | cut -c1-16).dxbc
            if [[ ! -f $clamp ]]; then
                echo "Compiling the indirect argument clamp with Wine's D3DCompile ..."
                mkdir -p "$CLAMP_DIR"
                printf '%s\n' "$hlsl" > "$CLAMP_DIR/clamp.hlsl"
                x86_64-w64-mingw32-gcc -O2 -o "$CLAMP_DIR/d3dcompile.exe" "$HERE/d3dcompile.c"
                bwrap --unshare-all --new-session --die-with-parent --clearenv \
                    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib /lib64 \
                    --symlink usr/bin /bin --ro-bind /etc /etc \
                    --proc /proc --dev /dev --tmpfs /dev/shm --tmpfs /tmp --tmpfs "$HOME" \
                    --bind "$CLAMP_DIR" "$CLAMP_DIR" \
                    --setenv HOME "$HOME" --setenv PATH /usr/bin \
                    --setenv WINEPREFIX /tmp/prefix --setenv WINEDEBUG -all \
                    --setenv WINEDLLOVERRIDES "mscoree,mshtml=;winemenubuilder.exe=d" \
                    /bin/sh -c 'wineboot -i >/dev/null 2>&1;
                        wine "$1/d3dcompile.exe" "$1/clamp.hlsl" "$2" 2>&1 | grep -v -E "pci id|dri2|nodrv"' \
                    sh "$CLAMP_DIR" "$clamp" || true
                [[ -f $clamp ]] || die "clamp compile failed (CLAMP_COMPILE=0 runs with the emitted clamp)"
            fi
        elif [[ $CLAMP_COMPILE == 1 ]]; then
            die "CLAMP_COMPILE=1 needs wine and x86_64-w64-mingw32-gcc"
        else
            echo "Note: no Wine or mingw-w64: the runtime emits the indirect argument clamp itself (not measured on the title yet)" >&2
        fi
        ;;
    *) die "CLAMP_COMPILE must be auto, 1 or 0" ;;
esac
if [[ -n $clamp ]]; then
    args+=(
        --ro-bind "$clamp" /opt/victory/clamp.dxbc
        --setenv VICTORY_CLAMP_DXBC /opt/victory/clamp.dxbc
    )
fi

# Measured on an RTX 3080 12 GB (README.md, "Status"). Each switch is
# described where the runtime reads it; set one to 0 (or another value) in
# your shell to change it.
args+=(
    --ro-bind "$VICTORY_BIN" /opt/victory/victory
    --ro-bind "$VKD3D_LIB" /opt/vkd3d
    --setenv VICTORY_VKD3D /opt/vkd3d
    # SDL3 owns the window, keyboard and pads: Wayland only.
    --setenv SDL_VIDEO_DRIVER wayland
    # The title renders at the one display mode reported: 1080p
    # (VICTORY_DISPLAY_MODE=3840x2160 for 4K).
    --setenv VICTORY_DISPLAY_MODE "${VICTORY_DISPLAY_MODE:-1920x1080}"
    # The relay thread lands submissions while the title prepares the next
    # ones; indirect windows cut the card's time by about 15%.
    --setenv VICTORY_RELAY "${VICTORY_RELAY:-2}"
    --setenv VICTORY_INDIRECT_WINDOW "${VICTORY_INDIRECT_WINDOW:-1}"
    # Title buffers the shaders read are kept in the card's memory (375-405
    # -> 250-300 ms a frame when measured). They count against the texture
    # budget.
    --setenv VICTORY_CARD_BUFFERS "${VICTORY_CARD_BUFFERS:-1}"
    --setenv VICTORY_CARD_BUFFERS_MIN_MB "${VICTORY_CARD_BUFFERS_MIN_MB:-1}"
    --setenv VICTORY_CARD_WINDOWS_MB "${VICTORY_CARD_WINDOWS_MB:-512}"
    # The scene at half the 4K render size (1920x1080) instead of the
    # title's 2/3. VICTORY_RENDER_SCALE= (empty) keeps the title's own scale.
    --setenv VICTORY_RENDER_SCALE "${VICTORY_RENDER_SCALE-0.5}"
    # Run as Series S by default: about twice as fast as Series X on a
    # 12 GB card and about 2 GB less VRAM. VICTORY_CONSOLE=series-x, or
    # SERIES X in the F1 menu, for the Series X profile. Either way the
    # title's own upscaler is used (FSR does not translate).
    --setenv VICTORY_CONSOLE "${VICTORY_CONSOLE:-series-s}"
    --setenv VICTORY_OWN_UPSCALER "${VICTORY_OWN_UPSCALER:-1}"
    # The pipelines past runs recorded are made before the title starts
    # (about 2 min once after a new build, then under a second) instead of
    # draws dropped while they are made in play. start: made while the
    # title loads; 0: not made early.
    --setenv VICTORY_PREBUILD "${VICTORY_PREBUILD:-wait}"
    # The safe fast set: relay landings keep their notes (GATHER_KEEP),
    # title bytes under shader writes go by words (UNDER_WRITES_*), sampler
    # heaps cover every index shaders clamp to (SAMPLER_PAD).
    # VICTORY_FILL_NO_WAIT stays off: it faulted the card.
    --setenv VICTORY_GATHER_KEEP "${VICTORY_GATHER_KEEP:-1}"
    # The gather of changed pieces writes card memory and the copy engine moves
    # the used slots to PC memory (its shader stores into PC memory cost Series X
    # 200-350 ms a frame): Series X diner ~560 -> ~272 ms a frame, Series S
    # unchanged, the same bytes copied back (2026-12-03). 0 turns it off.
    --setenv VICTORY_CARD_GATHER_LOCAL "${VICTORY_CARD_GATHER_LOCAL:-1}"
    --setenv VICTORY_UNDER_WRITES_RUNS "${VICTORY_UNDER_WRITES_RUNS:-100000}"
    --setenv VICTORY_UNDER_WRITES_WORDS "${VICTORY_UNDER_WRITES_WORDS:-1}"
    --setenv VICTORY_SAMPLER_PAD "${VICTORY_SAMPLER_PAD:-1}"
    # Reflections held to the ambient light: with no rays the reflection
    # image holds open sky, which made eyes glow. 0 turns it off.
    --setenv VICTORY_AMBIENT_REFLECT "${VICTORY_AMBIENT_REFLECT:-0.5}"
    # Textures shaders read are known (feedback), served first, never let
    # go while read, made small rather than left null. The first run after
    # a new build compiles the feedback shaders once (about 130 s).
    --setenv VICTORY_TEXTURE_FEEDBACK "${VICTORY_TEXTURE_FEEDBACK:-1}"
    # Mesh programs mark the textures they pick by index too (the title's
    # tint palettes), so the rules above see them read: the cell wall's black
    # person-shaped decal was dark in 4 of 12 runs without it, 0 of 10 with it
    # (2026-12-02, Series S and X; cost inside the run-to-run spread). 0 turns it off.
    --setenv VICTORY_FEEDBACK_MESH "${VICTORY_FEEDBACK_MESH:-1}"
    --setenv VICTORY_SEEN_FIRST "${VICTORY_SEEN_FIRST:-1}"
    --setenv VICTORY_SEEN_KEEP "${VICTORY_SEEN_KEEP:-1}"
    --setenv VICTORY_SEEN_SIZE "${VICTORY_SEEN_SIZE:-1}"
    --setenv VICTORY_TEXTURE_REFUSED_BREAK "${VICTORY_TEXTURE_REFUSED_BREAK:-small}"
    # Speed: the wide card compare, clamp rules, cheaper checks before
    # kernel copies, the settle order, the folded clamp charged once a wave,
    # and write-watch speed-ups.
    --setenv VICTORY_CARD_HASH64 "${VICTORY_CARD_HASH64:-1}"
    --setenv VICTORY_CLAMP_AHEAD "${VICTORY_CLAMP_AHEAD:-1}"
    --setenv VICTORY_CLAMP_SEGMENT "${VICTORY_CLAMP_SEGMENT:-1}"
    # Garbage indirect records cannot run: each list's budget is 2^28.
    --setenv VICTORY_CLAMP_STRICT "${VICTORY_CLAMP_STRICT:-1}"
    --setenv VICTORY_CLAMP_BUDGET "${VICTORY_CLAMP_BUDGET:-28}"
    --setenv VICTORY_READ_FAST "${VICTORY_READ_FAST:-1}"
    # 16-bit integer views passed as bits: facial animation (blinks, mouths).
    --setenv VICTORY_D16_VIEW_KIND "${VICTORY_D16_VIEW_KIND:-1}"
    --setenv VICTORY_SETTLE_ORDER "${VICTORY_SETTLE_ORDER:-fills,card_copies,aliased,copy_fills,chains,holders}"
    --setenv VICTORY_CLAMP_FOLD "${VICTORY_CLAMP_FOLD:-1}"
    # Ray-tracing passes left out while rays do not run.
    # Ray tracing on: twelve of the title's fourteen ray programs run on the
    # card's ray hardware (host ray queries), skinned geometry and hair from
    # the card's own copies, the structure pool compacted, tidied and evicted
    # by age, the newest structure a tracer asked for spared. About 7 fps
    # instead of 11 in the cell on an RTX 3080. VICTORY_HOST_RT=0 turns it
    # off (and the leave-out goes back to skinning,resolves).
    --setenv VICTORY_HOST_RT "${VICTORY_HOST_RT-probes}"
    --setenv VICTORY_HOST_RT_IC "${VICTORY_HOST_RT_IC-shadow,gather}"
    --setenv VICTORY_HOST_RT_GATHERS "${VICTORY_HOST_RT_GATHERS-primary,alpha}"
    --setenv VICTORY_HOST_RT_REFLECT "${VICTORY_HOST_RT_REFLECT-shadows,rays-lane}"
    --setenv VICTORY_HOST_RT_GEORECORD "${VICTORY_HOST_RT_GEORECORD-1}"
    --setenv VICTORY_HOST_RT_REBUILD "${VICTORY_HOST_RT_REBUILD-1}"
    --setenv VICTORY_HOST_RT_LAMPS "${VICTORY_HOST_RT_LAMPS-shadows,laser}"
    --setenv VICTORY_HOST_RT_SUN "${VICTORY_HOST_RT_SUN-trace}"
    --setenv VICTORY_HOST_RT_WALKS "${VICTORY_HOST_RT_WALKS-upsample,leak,leakup}"
    --setenv VICTORY_HOST_RT_SKINNED "${VICTORY_HOST_RT_SKINNED-1}"
    --setenv VICTORY_HOST_RT_COMPACT "${VICTORY_HOST_RT_COMPACT-1}"
    --setenv VICTORY_HOST_RT_POOL "${VICTORY_HOST_RT_POOL-tidy}"
    --setenv VICTORY_HOST_RT_EVICT "${VICTORY_HOST_RT_EVICT-1}"
    --setenv VICTORY_HOST_RT_SPARE "${VICTORY_HOST_RT_SPARE-1}"
    --setenv VICTORY_RT_LEAVE_OUT "${VICTORY_RT_LEAVE_OUT:-$( [ "${VICTORY_HOST_RT-probes}" = 0 ] && echo skinning,resolves || echo resolves )}"
    # A loading screen while the GPU pipelines are built at start.
    --setenv VICTORY_LOADING_SCREEN "${VICTORY_LOADING_SCREEN-1}"
    # Bounce light estimated from the last frame, in place of the rays.
    --setenv VICTORY_AMBIENT_GI "${VICTORY_AMBIENT_GI:-1}"
    --setenv VICTORY_SAMPLER_ORDER "${VICTORY_SAMPLER_ORDER:-1}"
    --setenv VICTORY_TABLE_LOCK "${VICTORY_TABLE_LOCK:-1}"
    --setenv VICTORY_ASK_FAST "${VICTORY_ASK_FAST:-3}"
    --setenv VICTORY_GROUP_WHOLE "${VICTORY_GROUP_WHOLE:-1}"
    # Picture fixes: textures the card filled are kept (no mosaic faces), the
    # clamp charged once a wave, stand-ins instead of black textures, a
    # depth test before glass and decal writes, no uploads of textures the
    # title is still writing.
    --setenv VICTORY_GPU_FILLED "${VICTORY_GPU_FILLED:-1}"
    --setenv VICTORY_CLAMP_WAVE "${VICTORY_CLAMP_WAVE:-1}"
    --setenv VICTORY_TEXTURE_STANDIN "${VICTORY_TEXTURE_STANDIN:-1}"
    --setenv VICTORY_UAV_DEPTH_GUARD "${VICTORY_UAV_DEPTH_GUARD:-1}"
    # A bound buffer slot is made again when its range moved to another host copy.
    --setenv VICTORY_SLOT_FOLLOW "${VICTORY_SLOT_FOLLOW:-1}"
    # Textures called finished are read again a few a frame and uploaded
    # again when their source changed.
    --setenv VICTORY_TEXTURE_DONE_LOOKS "${VICTORY_TEXTURE_DONE_LOOKS:-1}"
    # A slot the title rewrites to another texture keeps showing its old
    # copy until the new one is uploaded (fewer textures popping out).
    --setenv VICTORY_TEXTURE_SWAP "${VICTORY_TEXTURE_SWAP:-1}"
    # A buffer view the title hands to shaders by index is shown at once
    # when its copy is on the card (fewer meshes drawn stretched for a moment).
    --setenv VICTORY_SLOT_NOW "${VICTORY_SLOT_NOW:-1}"
    # A streamed texture is read, uploaded and checked from the first level
    # the title views (far fewer re-uploads, about 2 GB less VRAM).
    --setenv VICTORY_TEXTURE_LEVELS "${VICTORY_TEXTURE_LEVELS:-1}"
    # Readers of the lighting probe grid do not reject probes for their room
    # (the phone screen and other ambient-driven emissives light up).
    --setenv VICTORY_CACHE_ROOMS "${VICTORY_CACHE_ROOMS:-1}"
    # Loading requests wait for the title's Submit (no data written into pages
    # the title reassigned); BC7 streams unpacked with all 32 index slots;
    # mesh draws of (n, 0, 0) groups run as (n, 1, 1); cube arrays read as
    # cube arrays.
    --setenv VICTORY_DSTORAGE_HALF "${VICTORY_DSTORAGE_HALF:-0}"
    --setenv VICTORY_BCPACK_BC7 "${VICTORY_BCPACK_BC7:-1}"
    --setenv VICTORY_MESH_X "${VICTORY_MESH_X:-1}"
    --setenv VICTORY_CUBE_ARRAYS "${VICTORY_CUBE_ARRAYS:-1}"
    --setenv VICTORY_TEXTURE_WRITE_WAIT "${VICTORY_TEXTURE_WRITE_WAIT:-1}"
    --setenv VICTORY_GAME_DIR /game
    --setenv VICTORY_CACHE_DIR "$HOME/victory-native/cache"
    --setenv VICTORY_DATA_DIR "$HOME/victory-native/data"
)
# The title can write everything under $SANDBOX/home: a folder it replaced
# with a link is refused here, before mkdir follows the link on the host.
for d in "$SANDBOX/home/victory-native" "$SANDBOX/home/victory-native/cache" "$SANDBOX/home/victory-native/data"; do
    [[ ! -L $d ]] || die "$d is a symbolic link (made inside the sandbox?): remove it first"
done
mkdir -p "$SANDBOX/home/victory-native/cache" "$SANDBOX/home/victory-native/data"
if (($# == 0)); then
    ((shell)) || [[ -f $GAME_DIR/$GAME_EXE ]] || die "missing: $GAME_DIR/$GAME_EXE (set GAME_EXE)"
    set -- run "/game/$GAME_EXE" --execute
fi
data=$SANDBOX/home/victory-native/data
run=(/opt/victory/victory)
tag=victory-native

# GPU. NVIDIA's vkCreateDevice fails (VK_ERROR_INITIALIZATION_FAILED) without
# nvidia-uvm. (lavapipe is no fallback: vkd3d-proton refuses it.)
args+=(--dev-bind /dev/dri /dev/dri)
for d in /dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia[0-9]*; do
    [[ -e $d ]] && args+=(--dev-bind "$d" "$d")
done
# The Vulkan driver: yours (VK_DRIVER_FILES, a path visible inside the
# sandbox, under /usr or /etc), else NVIDIA's when it is there, else the
# loader's own choice.
if [[ -n ${VK_DRIVER_FILES:-} ]]; then
    args+=(--setenv VK_DRIVER_FILES "$VK_DRIVER_FILES")
elif [[ -e /dev/nvidiactl && -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    args+=(--setenv VK_DRIVER_FILES /usr/share/vulkan/icd.d/nvidia_icd.json)
fi
# NVIDIA's compiled-shader cache (in the sandbox home) defaults to about
# 1 GB, less than this title's pipelines take: it evicted them, so every run
# compiled them again and dropped their draws meanwhile. 32 GB, cleaned up
# by the driver.
args+=(
    --setenv __GL_SHADER_DISK_CACHE_SIZE 34359738368
)

# Gamepads: only joystick devices' evdev and js nodes. Never hidraw (raw HID
# would let the title send the pad any report, firmware commands included)
# and never other input devices (keyboards, mice: keylogging). Physical pads
# win over virtual ones (Steam Input's "X-Box 360 pad" mirrors the real one);
# virtual ones are used only when no physical pad is connected. Connect the
# pad before starting: there is no hotplug inside the sandbox.
if ((pad)); then
    physical=() virtual=() phys_names=() virt_names=()
    for js in /sys/class/input/js*; do
        [[ -e $js ]] || continue
        dev=$(readlink -f "$js/device")
        nodes=("/dev/input/${js##*/}")
        for ev in "$dev"/event*; do
            [[ -e $ev ]] && nodes+=("/dev/input/${ev##*/}")
        done
        name="$(cat "$dev/name") (${nodes[*]##*/})"
        if [[ $dev == /sys/devices/virtual/* ]]; then
            virtual+=("${nodes[@]}") virt_names+=("$name")
        else
            physical+=("${nodes[@]}") phys_names+=("$name")
        fi
    done
    if ((${#physical[@]})); then
        pads=("${physical[@]}") pad_names=("${phys_names[@]}")
    else
        pads=("${virtual[@]}") pad_names=("${virt_names[@]}")
    fi
    for n in "${pads[@]}"; do
        [[ -c $n ]] && args+=(--dev-bind "$n" "$n")
    done
    if ((${#pads[@]})); then
        printf 'Gamepad: %s\n' "${pad_names[@]}"
    else
        echo "Gamepad: none connected (keyboard stand-in pad only)"
    fi
    # No udev database in the sandbox: SDL finds the pads by scanning
    # /dev/input instead.
    args+=(--setenv SDL_JOYSTICK_DISABLE_UDEV 1)
fi

if ((audio)); then
    pulse=$XDG_RUNTIME_DIR/pulse/native
    [[ -S $pulse ]] || die "no Pulse/PipeWire socket at $pulse (--no-audio runs without sound)"
    args+=(--ro-bind "$pulse" "$pulse" --setenv PULSE_SERVER "unix:$pulse")
fi

# The host texture budget: the VRAM VIctory's host texture copies may take
# (it refuses read-only copies past it; crates/victory-gpu/src/vram.rs).
# Without a budget the runtime allocates until the card is full; on a 12 GB
# card that took the whole machine down twice. So it is what the card has
# free now, less VRAM_RESERVE_MIB (default 3300) for everything else VIctory
# and the driver allocate (buffers, pipelines, descriptor heaps: 1.5-3 GB
# measured), at least 1024 MiB. It grows with the card. VICTORY_VRAM_CAP_MIB
# from your shell wins (0 is no budget at all). The card's memory is read
# from nvidia-smi, else from the amdgpu driver's sysfs files (untested);
# when neither answers and VICTORY_VRAM_CAP_MIB is not set, the title is
# not started. With several NVIDIA cards it reads the first one nvidia-smi
# lists; with several amdgpu devices, the one with the most VRAM (an
# integrated GPU's carve-out is small). If that is not the card the title
# runs on, set VICTORY_VRAM_CAP_MIB yourself.
vram_total=0 vram_used=0 vram_from=
if command -v nvidia-smi > /dev/null &&
        read -r t u < <(nvidia-smi --query-gpu=memory.total,memory.used \
            --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',') &&
        [[ $t =~ ^[0-9]{1,7}$ && $u =~ ^[0-9]{1,7}$ ]]; then
    vram_total=$t vram_used=$u vram_from=nvidia-smi
else
    for d in /sys/class/drm/card[0-9]*/device; do
        [[ -r $d/mem_info_vram_total && -r $d/mem_info_vram_used ]] || continue
        read -r t < "$d/mem_info_vram_total" || continue
        read -r u < "$d/mem_info_vram_used" || continue
        [[ $t =~ ^[0-9]{1,16}$ && $u =~ ^[0-9]{1,16}$ ]] || continue
        ((t / 1048576 > vram_total)) || continue
        vram_total=$((t / 1048576)) vram_used=$((u / 1048576)) vram_from=amdgpu
    done
fi
reserve=${VRAM_RESERVE_MIB:-3300}
[[ $reserve =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "VRAM_RESERVE_MIB must be a whole number of MiB"
if [[ -n ${VICTORY_VRAM_CAP_MIB+set} ]]; then
    # Passed in with the other VICTORY_* switches below.
    [[ $VICTORY_VRAM_CAP_MIB =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "VICTORY_VRAM_CAP_MIB must be a whole number of MiB (0: no budget)"
    vram_cap=$VICTORY_VRAM_CAP_MIB
elif ((vram_total)); then
    vram_cap=$((vram_total - vram_used - reserve))
    ((vram_cap < 1024)) && vram_cap=1024
    args+=(--setenv VICTORY_VRAM_CAP_MIB "$vram_cap")
else
    die "cannot read the card's memory (no nvidia-smi, no amdgpu sysfs files): set VICTORY_VRAM_CAP_MIB to the MiB host textures may take (for example the card's MiB less 3300 less what the desktop uses), or 0 for no budget"
fi
if ((vram_total)); then
    # The title streams for a console with 13.5 GB: on a card with less
    # than 16 GB, sampled textures of 1024 and up lose their top mip while
    # host textures and card copies fill 3/4 of the budget.
    # VICTORY_TEXTURE_MIP_DROP from your shell wins (0 keeps every mip).
    ((vram_total < 16000)) && args+=(--setenv VICTORY_TEXTURE_MIP_DROP "${VICTORY_TEXTURE_MIP_DROP:-auto}")
    # What the card held before the title, for the VRAM split line.
    args+=(--setenv VICTORY_VRAM_BASE_MIB "$vram_used")
    if ((vram_cap)); then
        echo "VRAM: $vram_used of $vram_total MiB in use ($vram_from); host textures capped at $vram_cap MiB"
    else
        echo "VRAM: $vram_used of $vram_total MiB in use ($vram_from); no host texture budget (VICTORY_VRAM_CAP_MIB=0)"
    fi
else
    echo "VRAM: the card's memory is unknown; host textures capped at $vram_cap MiB (VICTORY_VRAM_CAP_MIB; 0 is none)"
fi

# The settings menu's file (F1 in the title's window). The sandboxed
# process writes it, so it is untrusted data: never sourced or evaluated,
# only read line by line. A line is taken only as NAME=value with NAME in
# this list and value one of the words after it; anything else is ignored.
# Mirrored by SETTINGS in crates/victory-gpu/src/menu/settings.rs, whose
# tests read these lines. Never add VRAM caps or reserves, temperature or
# power settings, paths, binds, VICTORY_BIN, VKD3D_*, LD_* or anything else
# that loosens a guard.
# --- settings menu: list begin ---
settings_allowed=(
    'VICTORY_CONSOLE series-s series-x'
    'VICTORY_RENDER_SCALE 0.5 0.667 own'
    'VICTORY_FPS_OVERLAY 1 0'
    'VICTORY_HOST_RT off probes'
    'VICTORY_SKIP_BINK 0 intro'
    'VICTORY_AMBIENT_GI 1 0'
    'VICTORY_AMBIENT_REFLECT 0.5 off'
    'VICTORY_TEXTURE_STANDIN 1 0'
    'VICTORY_UAV_DEPTH_GUARD 1 0'
    'VICTORY_GPU_FILLED 1 0'
)
# --- settings menu: list end ---

# --- settings menu: read begin ---
# Prints "NAME VALUE" for each line of file $1 the list allows, a name's
# last line winning, names in the order they first came. Only the first
# 4096 bytes and of them the first 64 lines are read; a line over 200 bytes,
# or with any byte but printable ASCII, is not taken; a last line without
# its newline (perhaps cut) is not taken. Nothing from the file is
# evaluated, expanded or used in arithmetic: it is only compared. The file
# is opened once, without following a link and without waiting (a FIFO put
# there after the test below gives nothing).
settings_read() {
    local LC_ALL=C
    local file=$1 line name value entry word allowed n=0
    local -a words order=()
    local -A got=()
    [[ -f $file ]] || return 0
    while IFS= read -r line; do
        ((++n <= 64)) || break
        ((${#line} <= 200)) || continue
        [[ $line =~ ^(VICTORY_[A-Z0-9_]{1,40})=([a-z0-9.-]{1,12})$ ]] || continue
        name=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]} allowed=0
        for entry in "${settings_allowed[@]}"; do
            read -r -a words <<< "$entry"
            [[ ${words[0]} == "$name" ]] || continue
            for word in "${words[@]:1}"; do
                if [[ $word == "$value" ]]; then allowed=1; fi
            done
        done
        ((allowed)) || continue
        if [[ -z ${got[$name]+set} ]]; then order+=("$name"); fi
        got[$name]=$value
    done < <(timeout 2 dd if="$file" iflag=nofollow,nonblock,fullblock bs=4096 count=1 status=none 2> /dev/null |
        LC_ALL=C tr -c '\n -~' '?')
    for name in "${order[@]}"; do
        printf '%s %s\n' "$name" "${got[$name]}"
    done
}
# --- settings menu: read end ---

# Applied over the defaults above and under the caller's environment: a
# name the caller set is left to the caller (it is "pinned" for the menu).
# Only the native runtime's own start reads the file; a test start
# (--no-settings, victory args or --shell) gets a file of its own that is
# written but never read.
# --- settings menu: apply begin ---
if ((native)); then
    settings_file=$SANDBOX/home/victory-native/settings.txt
    settings_applied=() settings_pinned=() settings_lines=()
    if ((settings && default_run)); then
        home_real=$(realpath -e -- "$SANDBOX/home")
        settings_want=$home_real/victory-native/settings.txt
        file_real=$(realpath -e -- "$settings_file" 2>/dev/null) || file_real=
        # Only the file itself: no link to elsewhere, at any level, before
        # the read and after it (another sandboxed process could swap the
        # folder for a link meanwhile; whatever is read, only listed pairs
        # come out of settings_read).
        if [[ $file_real == "$settings_want" ]]; then
            mapfile -t settings_lines < <(settings_read "$file_real")
            file_real=$(realpath -e -- "$settings_file" 2>/dev/null) || file_real=
            if [[ $file_real != "$settings_want" ]]; then
                settings_lines=()
                echo "Settings menu (F1): $settings_file changed while it was read; not applied" >&2
            fi
        fi
        for entry in "${settings_lines[@]}"; do
            read -r name value <<< "$entry"
            if printenv -- "$name" > /dev/null; then
                settings_pinned+=("$name")
                continue
            fi
            settings_applied+=("$name=$value")
            # The title's own render scale is the empty value.
            if [[ $name == VICTORY_RENDER_SCALE && $value == own ]]; then value=; fi
            args+=(--setenv "$name" "$value")
        done
        echo "Settings menu (F1): ${#settings_applied[@]} from $settings_file (${settings_applied[*]:-none}); left to your environment: ${settings_pinned[*]:-none}"
        names=$(IFS=,; echo "${settings_applied[*]%%=*}")
        pinned=$(IFS=,; echo "${settings_pinned[*]}")
        args+=(
            --setenv VICTORY_SETTINGS_FILE "$HOME/victory-native/settings.txt"
            --setenv VICTORY_SETTINGS_APPLIED "$names"
            --setenv VICTORY_SETTINGS_PINNED "$pinned"
            --setenv VICTORY_MENU_RESTART 1
        )
    else
        echo "Settings menu (F1): its file is not applied (--no-settings, victory args or --shell); changes go to a test file"
        args+=(
            --setenv VICTORY_SETTINGS_FILE "$HOME/victory-native/settings-unused.txt"
            --setenv VICTORY_SETTINGS_READ 0
        )
    fi
fi
# --- settings menu: apply end ---

# Debugging switches from the caller's environment (not the path settings).
while IFS= read -r name; do
    case $name in
        VICTORY_GAME_DIR|VICTORY_CACHE_DIR|VICTORY_DATA_DIR|VICTORY_CONFIG|VICTORY_TEST_TITLES) ;;
        VICTORY_SETTINGS_*|VICTORY_MENU_RESTART) ;;
        VICTORY_*|VKD3D_*|DXVK_*|SDL_LOGGING) args+=(--setenv "$name" "${!name}") ;;
    esac
done < <(compgen -e)

# UPLOAD heaps in system memory, not VRAM: with Resizable BAR vkd3d-proton
# puts them in VRAM, and VIctory keeps a staging buffer as big as each
# texture it uploads, so streamed textures cost VRAM twice. VRAM filled up
# (11.9 of 12 GB) and the NVIDIA driver failed until the GPU fell off the
# bus. vkd3d-proton sets the same flag itself for games with that problem.
args+=(--setenv VKD3D_CONFIG "${VKD3D_CONFIG:+$VKD3D_CONFIG,}no_upload_hvv")
# The watchdog's pause (below): VIctory waits while this file exists. It
# lives in a folder only this script writes, bound read-only: the title
# sees the file but cannot remove it, or plant a link there that the host
# would follow when it makes the file.
control=$SANDBOX/control
[[ ! -L $control ]] || die "$control is a symbolic link: remove it first"
mkdir -p "$control"
args+=(--ro-bind "$control" /run/victory --setenv VICTORY_PAUSE_FILE /run/victory/pause)

sandbox() { bwrap "${args[@]}" "$@"; }

if ((shell)); then
    exec bwrap "${args[@]}" /bin/bash
fi

# The optional watchdog: off unless one of its variables is set. When on,
# it reads nvidia-smi every 0.5 s and stops the title when the card's
# memory in use (all processes) goes over VRAM_LIMIT_MIB or the GPU reaches
# GPU_TEMP_STOP_C, and pauses it at GPU_TEMP_PAUSE_C until the card is back
# at GPU_TEMP_RESUME_C. The pause is the file VICTORY_PAUSE_FILE names:
# VIctory holds its submissions while it exists and the window stays
# responsive. A GPU that keeps heating 3 C past the pause gets the process
# stopped with SIGSTOP until it cools. When no reading comes for 10 s, the
# title is stopped too.
watch=0 smi_needed=0
for v in VRAM_LIMIT_MIB GPU_TEMP_STOP_C GPU_TEMP_PAUSE_C GPU_TEMP_RESUME_C; do
    [[ -n ${!v:-} ]] || continue
    [[ ${!v} =~ ^(0|[1-9][0-9]{0,5})$ ]] || die "$v must be a whole number"
    smi_needed=1
    if [[ $v != GPU_TEMP_RESUME_C ]]; then watch=1; fi
done
if [[ -n ${GPU_TEMP_PAUSE_C:-} ]]; then
    [[ -n ${GPU_TEMP_RESUME_C:-} ]] || die "GPU_TEMP_PAUSE_C needs GPU_TEMP_RESUME_C (the temperature to resume at)"
    ((GPU_TEMP_RESUME_C < GPU_TEMP_PAUSE_C)) || die "GPU_TEMP_RESUME_C must be below GPU_TEMP_PAUSE_C"
fi
if ((smi_needed)); then
    probe=$(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',') || probe=
    [[ $probe =~ ^[0-9]+\ +[0-9]+ ]] || die "the watchdog variables need nvidia-smi, which gives no reading"
fi

log=$SANDBOX/logs/$tag-$(date +%Y%m%d-%H%M%S).log
echo "Log: $log"
pause_file=$control/pause
rm -f "$pause_file"
guard_log=${GUARD_LOG:-$log.guard}
if ((watch)); then
    (
        limit=${VRAM_LIMIT_MIB:-} stop_at=${GPU_TEMP_STOP_C:-}
        pause_at=${GPU_TEMP_PAUSE_C:-} resume_at=${GPU_TEMP_RESUME_C:-}
        # The title's own process (the sandbox's /opt/victory program),
        # never an offline `victory translate` running elsewhere.
        gpu_pids() {
            local p a0
            for p in $(pgrep -x victory); do
                a0=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | head -1)
                if [[ $a0 == /opt/victory/victory ]]; then echo "$p"; fi
            done
            return 0
        }
        say() { echo "$(date +%T) watchdog: $*" | tee -a "$guard_log" >&2; }
        stop_title() {
            say "stopping the title ($*)"
            # No start again after this run (the settings menu's restart).
            : > "$log.stopped"
            rm -f "$pause_file"
            for p in $(gpu_pids); do kill -CONT "$p"; kill "$p"; done
            # A title that does not end on SIGTERM within 5 s is killed.
            local i
            for ((i = 0; i < 5; i++)); do [[ -z $(gpu_pids) ]] && return 0; sleep 1; done
            say "the title did not end: killing it"
            for p in $(gpu_pids); do kill -KILL "$p" 2>/dev/null || true; done
        }
        say "on: VRAM limit ${limit:-none} MiB, stop ${stop_at:-none} C, pause ${pause_at:-none} C, resume ${resume_at:-none} C"
        paused=0 frozen=0 missed=0
        while sleep 0.5; do
            used= temp=
            read -r used temp < <(nvidia-smi --query-gpu=memory.used,temperature.gpu \
                --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ',') || true
            used=${used%%.*} temp=${temp%%.*}
            if [[ ! $used =~ ^[0-9]{1,7}$ || ! $temp =~ ^[0-9]{1,3}$ ]]; then
                missed=$((missed + 1))
                if ((missed >= 20)); then
                    stop_title "no reading from nvidia-smi for 10 s"
                    break
                fi
                continue
            fi
            missed=0
            if [[ -n $limit ]] && ((used > limit)); then
                stop_title "VRAM $used MiB, over $limit"
                break
            fi
            if [[ -n $stop_at ]] && ((temp >= stop_at)); then
                stop_title "$temp C"
                break
            fi
            [[ -n $pause_at ]] || continue
            if ((!paused && temp >= pause_at)); then
                say "the GPU is at $temp C: the title waits until it cools to $resume_at C"
                : > "$pause_file"
                paused=1
            elif ((paused && !frozen && temp >= pause_at + 3)); then
                say "still heating ($temp C): the title's process is stopped"
                for p in $(gpu_pids); do kill -STOP "$p"; done
                frozen=1
            elif ((paused && temp <= resume_at)); then
                say "resuming the title ($temp C)"
                rm -f "$pause_file"
                if ((frozen)); then
                    for p in $(gpu_pids); do kill -CONT "$p"; done
                fi
                paused=0 frozen=0
            fi
        done
    ) &
    guard=$!
    trap 'kill $guard 2>/dev/null; rm -f "$pause_file"' EXIT
fi
echo "Crash reports: $data/<title id>/crashes.log"

# --- settings menu: restart begin ---
# The settings menu's RESTART NOW ends the run with this status; the title
# is then started again, by this script run anew (a new texture budget from
# the VRAM free then, a new log), at most menu_restarts_max times in a row,
# only after a run of menu_least_run_s seconds or more, never after the
# watchdog stopped the title, and, when GPU_TEMP_RESUME_C is set, only once
# the GPU is at that temperature or cooler. The count is VS_MENU_RESTARTS,
# which never reaches the sandbox (--clearenv, and not a VICTORY_ name).
menu_restart_status=75 menu_restarts_max=3 menu_least_run_s=20
restarts=${VS_MENU_RESTARTS:-0}
[[ $restarts =~ ^[0-9]$ ]] || restarts=$menu_restarts_max

# Why a run of $1 seconds that ended with the menu's status is not started
# again; nothing when it is.
restart_refusal() {
    local seconds=$1 cool=${GPU_TEMP_RESUME_C:-} temp i
    if ((!native || !settings || !default_run)); then
        echo "not a player start (no victory args, no --no-settings, no --shell)"
        return
    fi
    if ((restarts >= menu_restarts_max)); then
        echo "started again $restarts times in a row already"
        return
    fi
    if ((seconds < menu_least_run_s)); then
        echo "the run lasted $seconds s, under $menu_least_run_s s"
        return
    fi
    if [[ -e $log.stopped ]]; then
        echo "the watchdog stopped the title"
        return
    fi
    # No temperature to wait for: started again at once.
    if [[ -z $cool ]]; then return; fi
    if [[ ! $cool =~ ^(0|[1-9][0-9]{0,2})$ ]]; then
        echo "GPU_TEMP_RESUME_C is not a whole number"
        return
    fi
    for ((i = 0; i < 60; i++)); do
        temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1) || temp=
        # Newer drivers print a decimal (55.22): its whole part, as the watchdog reads it.
        temp=${temp//[[:space:]]/} temp=${temp%%.*}
        if [[ ! $temp =~ ^[0-9]{1,3}$ ]]; then
            echo "no GPU temperature"
            return
        fi
        if ((temp <= cool)); then return; fi
        echo "Settings menu: the GPU is at $temp C; starting again at $cool C" >&2
        sleep 5
    done
    echo "the GPU stayed above $cool C for 5 minutes"
}
# --- settings menu: restart end ---

started=$SECONDS status=0
sandbox "${run[@]}" "$@" 2>&1 | tee "$log" || status=${PIPESTATUS[0]}
if ((status == menu_restart_status)); then
    why=$(restart_refusal $((SECONDS - started)))
    if [[ -z $why ]]; then
        echo "Settings menu: starting the title again ($((restarts + 1)) of $menu_restarts_max)"
        if [[ -n ${guard:-} ]]; then kill "$guard" 2> /dev/null || true; fi
        rm -f "$pause_file"
        sleep 2
        VS_MENU_RESTARTS=$((restarts + 1)) exec bash -- "$SELF" "${orig_args[@]}"
    fi
    echo "Settings menu: not started again: $why" >&2
fi
exit "$status"
