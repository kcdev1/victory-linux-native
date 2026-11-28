# Running the native Linux build: setup and troubleshooting

The short version is in the [README](../README.md). This page has the
details: what each step does, where files go, what the first starts cost,
and what to do when something fails. Everything here was checked on one
machine only (Arch Linux, NVIDIA RTX 3080 12 GB, driver 620.73.04,
Wayland). Where something was not tried, this page says so.

## What runs where

| Piece | Where it comes from | Inside the sandbox |
|-------|---------------------|--------------------|
| `victory` (the runtime, an ELF program) | `target/release/victory`, built by you | `/opt/victory/victory`, read-only |
| vkd3d-proton (host D3D12 on Vulkan) | `~/.local/vkd3d-proton/lib`, built by you | `/opt/vkd3d`, read-only |
| the indirect argument clamp (DXBC) | compiled once with Wine, `~/.cache/victory-clamp` | `/opt/victory/clamp.dxbc`, read-only |
| your game folder | `GAME_DIR` | `/game`, read-only |
| the sandbox home | `$SANDBOX/home` | your home's path |
| SDL3, libpulse, Vulkan loader and driver | your system's `/usr` | `/usr`, read-only |

The sandbox (`tools/linux/victory-sandbox.sh`) is bubblewrap with
`--unshare-all` (no network, own process, IPC and user namespaces),
`--clearenv`, `/usr`, `/etc` and `/sys` read-only, a private `/tmp`, the
GPU's device nodes, the joysticks' evdev and js nodes (never hidraw, never
keyboards or mice), the Wayland socket and the PipeWire/Pulse socket.

`$SANDBOX` (default `~/sandbox/untrusted`) holds what the title and the
runtime write:

| Path | What |
|------|------|
| `$SANDBOX/logs/victory-native-<date>.log` | the run's log (and `.guard` with the watchdog on) |
| `$SANDBOX/home/victory-native/cache/shaders` | translated shaders, `device-key.txt` |
| `$SANDBOX/home/victory-native/cache/pipelines` | recorded pipelines for the prebuild |
| `$SANDBOX/home/victory-native/data/<title id>` | saves, `crashes.log` |
| `$SANDBOX/home/victory-native/settings.txt` | the F1 menu's choices |
| `$SANDBOX/home/.cache/nvidia/GLCache` | NVIDIA's compiled pipelines, allowed up to 32 GB |
| `$SANDBOX/home/vkd3d-proton.cache` | vkd3d-proton's own cache |

Everything there is written by untrusted code. Do not run or open anything
from it outside the sandbox. The shader cache grows with every new build;
deleting `cache/shaders` only means the next start translates again.

## Packages

On Arch Linux (versions in use when it was measured):

| Package | Version | For |
|---------|---------|-----|
| bubblewrap | 0.13.1 | the sandbox |
| sdl3 | 3.4.20 | window, keyboard, pads (loaded at run time) |
| vulkan-icd-loader | 1.4.363 | Vulkan |
| nvidia-open, nvidia-utils | 620.73.04 | the driver, `nvidia-smi` |
| libpulse, pipewire-pulse | | sound |
| rustup | | Rust 1.98.1, from `rust-toolchain.toml` |
| gcc, git | | the build (one crate compiles C) |
| meson, ninja, glslang | 1.12.1, 1.13.2, 1.4.363 | vkd3d-proton |
| wine (or wine-staging) | 11.22 | `widl` for vkd3d-proton; optional: the clamp compile |
| mingw-w64-gcc | 16.2.0 | optional: the clamp compile |

`rust-toolchain.toml` also names the `x86_64-pc-windows-msvc` target; only
the Windows test fixtures need it.

NVIDIA: `vkCreateDevice` fails with `VK_ERROR_INITIALIZATION_FAILED` when
`/dev/nvidia-uvm` is missing. Load the module as root
(`modprobe nvidia-uvm`) if the node is not there.

bubblewrap needs unprivileged user namespaces. Arch allows them. Some
distributions restrict them (Ubuntu 24.04, for example, through AppArmor);
bwrap then fails with a permission error. This was not tried.

## Building

All builds run inside `tools/linux/build-sandboxed.sh <dir> <command>`: no
network, an empty home, the Rust toolchain and `/usr` read-only, only the
source folder writable. Fetch first, on the host, with the network:

```sh
rustup toolchain install 1.98.1
CARGO_HOME=~/sandbox/build/cargo-home cargo fetch --locked
```

`cargo fetch` downloads crates and runs nothing. The wrapper's own Cargo
home is `BUILD_CARGO_HOME` (default `~/sandbox/build/cargo-home`), so it
must be the same folder. `TOOLCHAIN` names another toolchain folder;
`BUILD_CPUS=8-15` keeps a build to some cores at low priority.

```sh
tools/linux/build-sandboxed.sh . cargo build --release --locked -p victory
tools/linux/build-sandboxed.sh . cargo build --profile diag --locked -p victory --features diagnostics
```

The release build is `target/release/victory` (the launcher's default).
The diagnostics build, `target/diag/victory`, adds scripted keys, frame
captures and replays (`VICTORY_BIN=target/diag/victory`). All measured runs
used it.

### vkd3d-proton

`tools/linux/build-vkd3d-proton.sh <source> [prefix]` runs
`meson setup build-victory --buildtype=release --libdir=lib` and
`ninja install` in the build sandbox, into `~/.local/vkd3d-proton` by
default. It downloads nothing: get the source yourself. Besides meson,
ninja and glslang it needs `widl`, Wine's IDL compiler (on Arch it comes
with wine or wine-staging); vkd3d-proton's meson setup stops without it.

```sh
git clone https://github.com/HansKristian-Work/vkd3d-proton ~/src/vkd3d-proton
git -C ~/src/vkd3d-proton checkout 2576c0b4adfae4a76d4c89d8cf5ec4f5ca795cff
git -C ~/src/vkd3d-proton submodule update --init --recursive
tools/linux/build-vkd3d-proton.sh ~/src/vkd3d-proton
```

That revision (v3.1-56) is the one every measured run used, with its
submodules at dxil-spirv 114e664e, Vulkan-Headers v1.4.362 and
SPIRV-Headers f88a2d76, no patches and default options. Built this way on
the test machine, the libraries came out byte for byte the same as the
ones the runs used. Newer revisions are untested. Arch's `vkd3d` package
is upstream vkd3d, a different library.

### The indirect argument clamp

The title's indirect draws and dispatches go through a clamp of ours,
which keeps garbage argument records from running. Without a clamp every
indirect execution is dropped. Its source is HLSL inside
`crates/victory-gpu/src/indirect.rs`.

With `CLAMP_COMPILE=auto` (the default) and both `wine` and
`x86_64-w64-mingw32-gcc` installed, the launcher compiles
`tools/linux/d3dcompile.c` (30 lines of ours) with mingw-w64, then runs it
under Wine in a fresh throwaway prefix, inside its own bubblewrap sandbox
with no network, to compile the HLSL with Wine's D3DCompile. The result is
kept in `CLAMP_DIR` (default `~/.cache/victory-clamp`) under the source's
hash and compiled again only when the source changes. Every measured run
used this compiled clamp.

Without Wine, or with `CLAMP_COMPILE=0`, the runtime emits the clamp as
DXIL itself (`argument clamp: emitted DXIL` in the log). That path builds
and passes its tests, but no run of the title on it has been measured. A
report from such a run is welcome.

## First starts

1. Shaders. Each console shader is translated to DXIL once and cached.
   Without a fill, a start translates while the title runs: 30-110 s in
   past runs, with draws missing meanwhile. Fill it offline first:

   ```sh
   GAME_DIR=/path/to/game tools/linux/warm.sh release
   ```

   It runs on the CPU in the build sandbox, for the launcher's default
   switches plus any you set. A full fill made 25,676 entries (213 shaders
   fail to translate). On NVIDIA it works before the first run. On other
   cards it needs the `device-key.txt` a first run writes. A start with
   other key switches (the menu's experimental ray tracing,
   `VICTORY_HOST_RT=probes`, say) translates what the fill did not. A new translator build still meets about 38
   shaders on its first run that are not in `shaders.rpf`.
2. Pipelines. The very first start has no recorded pipelines: they are
   made while you play, and draws are dropped meanwhile (17,000-37,000 in
   a cold run). From the next start on, `VICTORY_PREBUILD=wait` makes them
   before the title starts: 119 s for 2,086 pipelines once, then 0.5 s.
3. Texture feedback shaders compile once after a new build: about 130 s.
4. A start where loading the driver's libraries takes over half a second
   ("driver cold") is usually warm when run again.

Run twice and judge the second run.

## The texture budget

`VICTORY_VRAM_CAP_MIB` is how much VRAM VIctory's host texture copies may
take; past it, it refuses read-only copies and the title streams smaller
textures. Without a budget it allocates until the card is full. The
launcher computes it at each start:

    budget = the card's total - in use at the start - VRAM_RESERVE_MIB (3300), at least 1024

The reserve is for what the budget does not count: buffers, pipelines,
descriptor heaps (1.5-3 GB measured). With 1.6 GB in use by the desktop:

| Card | Budget | Measured |
|------|--------|----------|
| 8 GB | about 3,250 MiB | untested, probably not usable (below) |
| 12 GB | about 7,350 MiB | peaks 8.4-10.3 GB of 12 GB in all |
| 16 GB | about 11,440 MiB | untested |
| 24 GB | about 19,640 MiB | untested |

On the 12 GB card, older builds starved for textures well above that 8 GB
budget: with 5.0-5.7 GB, black skin and chrome faces; with 4,500 MiB set by
hand, a black cutscene and over 500,000 refused textures.

On cards under 16 GB the launcher also sets `VICTORY_TEXTURE_MIP_DROP=auto`
(large textures lose their top mip while the budget is three quarters
full). The launcher prints the budget on its `VRAM:` line.

The card's memory comes from `nvidia-smi`, else from the amdgpu driver's
`mem_info_vram_total` and `mem_info_vram_used` files under
`/sys/class/drm` (untested). With several cards it reads the first one
`nvidia-smi` lists, or the amdgpu device with the most VRAM; if that is not
the card the title runs on, set the budget yourself. When neither answers,
set the budget yourself or the launcher does not start the title:

```sh
VICTORY_VRAM_CAP_MIB=6000 tools/linux/victory-sandbox.sh   # 0: no budget
```

The launcher also sets `VKD3D_CONFIG=no_upload_hvv`: vkd3d-proton then
keeps upload heaps in system memory. With Resizable BAR they went into
VRAM, so every streamed texture cost VRAM twice, the card filled up and
the driver failed.

## The optional watchdog

Off unless you set one of these; it needs `nvidia-smi`, which it reads
every 0.5 s.

| Variable | Effect |
|----------|--------|
| `VRAM_LIMIT_MIB` | stop the title when the card's memory in use (all programs) goes over it |
| `GPU_TEMP_STOP_C` | stop the title at this GPU temperature |
| `GPU_TEMP_PAUSE_C` | pause the title at this temperature ... |
| `GPU_TEMP_RESUME_C` | ... until the card is back at this one (required with the pause) |

A pause holds VIctory's submissions while the window stays responsive. The
pause is a file in `$SANDBOX/control`, a folder the title can see
read-only but cannot write. If
the card heats 3 C past the pause anyway, the process is stopped with
SIGSTOP until it cools. When `nvidia-smi` gives no reading for 10 s, the
title is stopped. After a stop the menu's restart is refused. Its messages
go to the terminal and to the log's `.guard` file. The values used on the
test machine were 85 C stop, 80 C pause, 68 C resume, and a VRAM limit
1300 MiB under the card's size.

## Logs and privacy

The launcher prints the log's path. The raw log holds colour codes, and
your home folder's path many times: the sandbox's home is mounted at your
real home's path. `tools/linux/report-lines.sh <log>` prints the lines
worth sending, without colours and with your home path, user name and
host name replaced; `report-lines.sh --all <file>` prints a whole file
(`crashes.log`, say) with the same replacements. Read its output before
you post it.

The useful lines:

- `VRAM: <used> of <total> MiB in use; host textures capped at <N> MiB`
  (the launcher) and `host texture memory is capped` (the runtime);
- `shaders from the cache and translated so far ... hits=H misses=M`: a
  warm start has 0 misses;
- `pipeline prebuild done made=N of=M ... seconds=S`;
- the 5-second report `<fps> fps, <ms> ms/frame (... preparing ...; ...
  on the GPU ...), <n> draws/frame, dropped ...`;
- `frame stats: frame ..., fps ..., frame ms ..., card busy ms ...`, each
  second;
- crash markers: `unhandled exception`, `panicked`, `exit code`,
  `device removed`, `DEVICE_LOST`, `VIctory: signal`.

On NVIDIA, a GPU fault shows in the kernel log as an Xid line:
`journalctl -k -b -o cat | grep -i xid` (`-b -1` for the boot before a
restart; `-o cat` leaves out the host name that journalctl puts on every
line).

## Troubleshooting

| Message or symptom | What to do |
|--------------------|------------|
| `set GAME_DIR to the folder of your own copy of the game` | export `GAME_DIR` |
| `missing: .../libvkd3d-proton-d3d12.so` | build vkd3d-proton, or set `VKD3D_LIB` to its `lib` folder |
| `missing: .../target/release/victory` | build it, or set `VICTORY_BIN` |
| `no Wayland session` / `no Wayland socket` | run from a Wayland session; X11 is not supported by the launcher |
| `no Pulse/PipeWire socket` | start PipeWire's Pulse server, or pass `--no-audio` |
| `cannot read the card's memory` | set `VICTORY_VRAM_CAP_MIB` (see above) |
| `the watchdog variables need nvidia-smi` | unset them, or install `nvidia-smi` |
| `clamp compile failed` | `CLAMP_COMPILE=0` runs with the emitted clamp |
| `VK_ERROR_INITIALIZATION_FAILED` on NVIDIA | load `nvidia-uvm` |
| bwrap fails with a permission or namespace error | your distribution restricts unprivileged user namespaces |
| no gamepad | connect it before the start; the launcher prints `Gamepad:` |
| the world is missing pieces for minutes on a first start | pipelines and shaders are being made; start once more |
| `misses=` above 0 on the shader cache line | run `tools/linux/warm.sh` for that build and those switches |
| the title stops at once with status 75 and does not start again | the menu's restart needs a run of 20 s or more |

## Intel CPUs

Never tried; only an AMD Ryzen 9 9950X3D was. The title runs CPU
instructions the console's Zen 2 has and Intel CPUs lack (`clzero`, which
it uses to zero memory from its first frames, and a few others). Nothing
in this repository emulates them, and a CPU fault there becomes an
illegal-instruction exception for the title. Read from the code, an Intel CPU therefore
probably crashes at the start.

## AMD and Intel GPUs

Never tried. What is known from the code:

- The launcher sets `VK_DRIVER_FILES` to NVIDIA's manifest only when an
  NVIDIA card is there; set it yourself to another driver's manifest under
  `/usr/share/vulkan/icd.d` if the loader picks the wrong one.
- The texture budget reads amdgpu's sysfs files; Intel has no source yet,
  so set `VICTORY_VRAM_CAP_MIB`.
- The runtime reads the card's widest wave. On 64-lane hardware some
  translations differ: the window glass's first pass gets a stand-in only
  on 32-lane hosts, wave64 barrier forms stay off unless
  `VICTORY_WAVE_WIDE=1`, and the folded clamp's wave shader asks for
  32-lane waves.
- `tools/linux/warm.sh` needs the `device-key.txt` a first run writes.
- The watchdog reads `nvidia-smi` only.
