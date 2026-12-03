# VIctory, native Linux fork

This is a fork of [VIctory](https://github.com/Marvisak/VIctory) that runs
the Xbox Series build of the title natively on Linux, from files you
supply. It is maintained by kcdev1.

How it works: the title's x86-64 code runs unchanged inside VIctory's own
process. VIctory loads the executable with its own PE loader and supplies
the platform underneath it. Console Direct3D 12 is mapped to host
Direct3D 12, which is [vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton)
built as native Linux libraries. Console shaders are translated to DXIL
on first use and cached. The launcher runs all of it inside a
[bubblewrap](https://github.com/containers/bubblewrap) sandbox with no
network. Running the title needs no Wine and no Proton (building
vkd3d-proton needs Wine's `widl` tool). See
[docs/architecture.md](docs/architecture.md) and
[docs/linux.md](docs/linux.md).

**This repository contains no game files, code or assets.** You need your
own copy of the game. This project is not affiliated with or endorsed by
the game's developer or publisher, or by Microsoft. It is not an official
release of upstream VIctory.

It is not playable at full speed yet. It is published so that people
with faster hardware can try it and report what they measure.

## Status (2026-11-28)

Measured on one machine: Arch Linux, NVIDIA RTX 3080 12 GB with its power
limit set to 200 W, AMD Ryzen 9 9950X3D, NVIDIA driver 620.73.04, Wayland.
All runs used diagnostics builds, the launcher's default switches (Series S
profile, render scale 0.5, 1920x1080) unless a row says otherwise, and a
warm shader cache.

| What | Measured |
|------|----------|
| Boot, menus, intro video | work |
| Loading into the world | world drawn 38-39 s after the start (older builds) |
| Opening cutscene | plays |
| Prison cell (first gameplay) | 14.7 fps mean (13.2-15.6), 68 ms a frame, the card busy 59 ms of it (one 125 s run) |
| Diner (cutscene scene) | 8.5 fps, on an older build. Not timed since |
| Series X profile (`VICTORY_CONSOLE=series-x`) | cell 10.5 fps at its own 4K back buffer, 13.9 fps with `VICTORY_OUTPUT=1920x1080` (one 300 s run each); loses the GPU on long hot runs, see below |
| Peak VRAM | 9.3 GB (Series S), 10.6 GB (Series X) |

The timed build is this tree without the F1 settings menu. This exact tree
has not been timed.

In the cell the card is the limit, but only just. In one earlier run with
card timing on (`VICTORY_CARD_STAMPS=1`), the card worked 57.5-57.8 ms a
frame: 44.4-44.9 ms on the title's lists for its main queue (VIctory's
checks and argument clamps run inside them), 6.6 ms on its compute queue
and 6.2-6.3 ms on VIctory's own sync lists. Raising the power limit from
150 to 200 W changed the card time by 1-3.5 ms.

The thread that submits the title's work spends about 55 ms a frame on it
(55.0 ms in the 125 s run in the table). Unless that work gets shorter, the frame stays
at about 55 ms or more, about 18 fps at best, however fast the card. It is
not known how much of the 55 ms waits on the card, so a faster card may
gain less than that. No faster card or other CPU has been tried.

## What is broken

- Speed: about 15 fps in the first room on the card above.
- Ray tracing runs on the card's ray hardware and is on by default
  (`VICTORY_HOST_RT=probes`): 13 of the title's 14 ray programs, the
  reflections among them, trace against VIctory's own acceleration
  structures. Not yet traced: the particles' collisions. Five more
  shadow-mask programs do not translate; no scene here uses them. Reflections cost about 10 ms a frame on
  Series S and about 43 ms on Series X in the first diner scene on the card
  above. `VICTORY_HOST_RT=0` (or OFF in the F1 menu) turns it all off.
- Glass and water look wrong (a held glass of water is not clear).
- Some emissive surfaces stay dark, for example the phone's screen on the
  Series S profile.
- At some camera cuts one face is black for one frame.
- Two shader programs are refused on GPUs with 32-lane waves.
- **The Series X profile loses the GPU on long runs on our card.** The
  early fault (NVIDIA Xid 13, a compute launch with a zero thread
  dimension, about 200 frames into the prison cell) is held back by a
  launch guard that is on by default: two runs of two faulted without it.
  With it, three runs of six still lost the device after three to five
  minutes, each with a different driver error (Xid 13, 39, 69), each with
  the card at 78-80 C and 10.5 GB of VRAM in use. A 420 s run kept at
  70 C or below did not. So it looks like heat on our card, not proven.
  The default is Series S for that reason; if you try Series X (the F1
  menu, or `VICTORY_CONSOLE=series-x`), please report what your card does.
- On a 12 GB card the Series X profile runs out of texture room (stand-ins
  and late textures on faces and posters); Series S does not.
- Only NVIDIA on Wayland has been tried. AMD and Intel GPUs and X11
  never were.
- Only an AMD CPU (Ryzen 9 9950X3D) has been tried. The title uses CPU
  instructions the console has and Intel CPUs lack (`clzero`, for one).
  Nothing in this repository emulates them. So on an Intel
  CPU the title probably crashes at the start. That is read from the code,
  not tried.
- Release-build timings and RAM use on Linux have not been measured.
- The first start of a new build is slow: see [First run](#first-run).
- There is no frame generation.
- The Windows build of this fork has not been tested here.

## Requirements

- Linux on x86-64, a CPU with AVX2. Only an AMD CPU has been tried; an
  Intel CPU probably fails (see above).
- A Wayland session. The launcher does not use X11.
- bubblewrap with unprivileged user namespaces (Arch allows them; other
  distributions may not).
- A Vulkan driver that vkd3d-proton accepts. Tested: NVIDIA 620.73.04,
  with the `nvidia-uvm` module loaded. 12 GB of VRAM tested; less is
  untested.
- SDL3 (`libSDL3.so.0`), libpulse and a PipeWire or PulseAudio socket
  (or `--no-audio`).
- To build: rustup (the toolchain is pinned in `rust-toolchain.toml`), gcc,
  git, and for vkd3d-proton meson, ninja, glslang and `widl` (Wine's IDL
  compiler; vkd3d-proton's build stops without it).
- Optional: mingw-w64, with Wine, to compile the clamp (below);
  `nvidia-smi` (installed with NVIDIA's driver) for the texture budget;
  python3 for `tools/linux/launcher-test.sh`.
- Disk: the build output (about 1 GB), the shader cache (about 1 GB for
  each build, more as it grows) and NVIDIA's shader cache (allowed up to
  32 GB).

On Arch: `bubblewrap sdl3 vulkan-icd-loader libpulse rustup gcc git meson
ninja glslang wine` (`widl` comes with `wine` or `wine-staging`), plus
`mingw-w64-gcc` for the clamp. Package names on other distributions have
not been checked.

## Build

Downloads happen only in the commands you run yourself. The builds run
inside `tools/linux/build-sandboxed.sh`: no network, an empty home.

```sh
git clone https://github.com/kcdev1/victory-linux-native.git victory && cd victory
rustup toolchain install 1.98.1
CARGO_HOME=~/sandbox/build/cargo-home cargo fetch --locked
tools/linux/build-sandboxed.sh . cargo build --release --locked -p victory
```

vkd3d-proton, as native Linux libraries, at the revision every measured
run used:

```sh
git clone https://github.com/HansKristian-Work/vkd3d-proton ~/src/vkd3d-proton
git -C ~/src/vkd3d-proton checkout 2576c0b4adfae4a76d4c89d8cf5ec4f5ca795cff
git -C ~/src/vkd3d-proton submodule update --init --recursive
tools/linux/build-vkd3d-proton.sh ~/src/vkd3d-proton   # installs to ~/.local/vkd3d-proton
```

The indirect argument clamp: without a clamp every indirect draw is
dropped. With Wine and mingw-w64 installed, the launcher compiles it once
with Wine's D3DCompile, inside its own sandbox, and every measured run used
that. Without them the runtime emits the clamp itself. That path builds
and passes its tests, but no run of the title on it has been measured.

## First run

```sh
export GAME_DIR=/path/to/your/game     # holds game_scarlett_master.exe and shaders.rpf
tools/linux/warm.sh release            # optional, NVIDIA: fills the shader cache offline
tools/linux/victory-sandbox.sh
```

The first runs of a new build are slow and their timings mean nothing:

- Shaders the cache does not hold are translated while the title runs
  (30-110 s). `tools/linux/warm.sh` does this before the run, on the CPU,
  for the launcher's switches.
- The very first start has no recorded pipelines: they are made during
  play and draws are dropped meanwhile. The next start makes them before
  the title starts: about 2 minutes once, then under a second.
- The texture feedback shaders compile once, about 130 s.

Run it twice and report the second run. More in
[docs/linux-native.md](docs/linux-native.md), with troubleshooting.

Input: a gamepad connected before the start (there is no hotplug), or the
keyboard as a pad while the window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

The window's caption and the counter at its top left show the frame rate
(`VICTORY_FPS_OVERLAY=0` hides the counter).

## The F1 settings menu

F1 in the window opens VIctory's settings over the picture: console
profile, render scale, the frame-rate counter, hardware ray tracing,
intro videos, and five picture fixes. While it is open the title gets no
keys. Changes apply at the next start; RESTART NOW ends the run and the
launcher starts the title again. The menu's file is untrusted data to the
launcher: it takes only listed names and values from it. See
[tools/menu-README.md](tools/menu-README.md).

## The launcher

`tools/linux/victory-sandbox.sh [--no-audio] [--no-pad] [--no-settings] [--shell] [-- <victory args>]`
(`-h` prints its help).

| Variable | Default | What it is |
|----------|---------|------------|
| `GAME_DIR` | required | your copy of the game, read-only at `/game` |
| `GAME_EXE` | `game_scarlett_master.exe` | the executable in it |
| `SANDBOX` | `~/sandbox/untrusted` | the sandbox's home, cache, saves and logs; written by untrusted code |
| `VICTORY_BIN` | `target/release/victory` | the runtime |
| `VKD3D_LIB` | `~/.local/vkd3d-proton/lib` | native vkd3d-proton |
| `CLAMP_COMPILE` | `auto` | `1`: compile the clamp with Wine or stop; `0`: use the emitted clamp |
| `VICTORY_VRAM_CAP_MIB` | from the card | the texture budget (below); `0` is none |
| `VRAM_RESERVE_MIB` | `3300` | left free by the computed budget |
| `VK_DRIVER_FILES` | NVIDIA's if present | the Vulkan driver's manifest, under `/usr` or `/etc` |
| `GPU_TEMP_STOP_C`, `GPU_TEMP_PAUSE_C`, `GPU_TEMP_RESUME_C`, `VRAM_LIMIT_MIB` | unset | the optional watchdog (below) |

The switches a player may change (most are also in the F1 menu):

| Switch | Default | Effect |
|--------|---------|--------|
| `VICTORY_CONSOLE` | `series-s` | `series-x`: the Series X profile, about half the speed on a 12 GB card, about 2 GB more VRAM |
| `VICTORY_OUTPUT` | unset | the title's output size, e.g. `1920x1080`: on Series X, which asks for a 4K back buffer, about a third faster and 1 GB less VRAM |
| `VICTORY_RENDER_SCALE` | `0.5` | the world's size before scaling to the window; empty: the title's own |
| `VICTORY_DISPLAY_MODE` | `1920x1080` | the one display mode the title sees, e.g. `3840x2160` |
| `VICTORY_FPS_OVERLAY` | `1` | the frame-rate counter |
| `VICTORY_HOST_RT` | `probes` | the title's ray tracing on the card's ray hardware; `0`: off |
| `VICTORY_HOST_RT_REFLECT` | `shadows,rays-lane` | reflections traced on the card (with `VICTORY_HOST_RT_GEORECORD=1`); `shadows`: only their sun shadows |
| `VICTORY_LOADING_SCREEN` | `1` | a loading picture while pipelines are made before the title starts; `0`: a black window |
| `VICTORY_SKIP_BINK` | `0` | `intro`: the intro's movies end after their first frame; `1`: every movie that plays once does, a television's clips in the world too |
| `VICTORY_AMBIENT_GI` | `1` | bounce light from the last frame |
| `VICTORY_AMBIENT_GI_FOLLOW` | off | `on`: the bounce light's level follows the picture too (the shade beside a sunlit wall, a room beside its window); experimental |
| `VICTORY_AMBIENT_REFLECT` | `0.5` | reflections held to the ambient light (eyes do not glow) |
| `VICTORY_TEXTURE_STANDIN` | `1` | a texture not ready yet is drawn blurry, not black |
| `VICTORY_UAV_DEPTH_GUARD` | `1` | glass and decals write only where they are seen |
| `VICTORY_SLOT_FOLLOW` | `1` | a buffer binding is remade when its memory moved to another copy |
| `VICTORY_GPU_FILLED` | `1` | textures the card filled are kept (no mosaic faces) |
| `VICTORY_PREBUILD` | `wait` | recorded pipelines made before the title starts; `start`, `0` |

The launcher sets about 30 more `VICTORY_*` switches for speed and
correctness. Each is commented in the launcher and described where the
runtime reads it. Your own `VICTORY_*`, `VKD3D_*` and `DXVK_*` variables
pass into the sandbox and win over the defaults.

## Safety

The texture budget (`VICTORY_VRAM_CAP_MIB`) tells VIctory how much video
memory its texture copies may take: without one it allocates until the card
is full. The launcher sets it to the card's free memory at the start, less
`VRAM_RESERVE_MIB` (3300 MiB), so it grows with the card; set
`VICTORY_VRAM_CAP_MIB` yourself to change it, or to `0` for none.
It reads the card through `nvidia-smi`, else through the amdgpu driver's
sysfs files (untested). When neither answers and you did not set the
variable, the launcher does not start the title. With several cards it
may read the wrong one (the first NVIDIA card, or the amdgpu device with
the most VRAM): then set `VICTORY_VRAM_CAP_MIB` yourself.

The watchdog is off unless you set one of its variables, and it needs
`nvidia-smi`. `VRAM_LIMIT_MIB` stops the title when the card's memory in
use (all programs) goes over it. `GPU_TEMP_STOP_C` stops it at that
temperature. `GPU_TEMP_PAUSE_C` with `GPU_TEMP_RESUME_C` pauses it until the
card has cooled; the menu's restart then also waits for that temperature.
On the 12 GB card used for testing, the machine went down twice when the
card's memory was full and once with the GPU at 88.7 C. If your card runs
hot or your memory is tight, set them, for example
`GPU_TEMP_STOP_C=85 GPU_TEMP_PAUSE_C=80 GPU_TEMP_RESUME_C=68 VRAM_LIMIT_MIB=<your card's MiB less 1300>`.

The sandbox has no network. Of your files it sees only the game folder
and the VIctory and vkd3d-proton builds (read-only), and `$SANDBOX`. It gets
only the GPU and gamepad devices and the Wayland and audio sockets. The
audio socket also lets the title record from your microphone; `--no-audio`
leaves it out. Do not run or open anything from `$SANDBOX` outside it.

## Reporting a result

Run the scene twice and report the second run. Please send:

- your GPU, VRAM, driver version, CPU, distribution and kernel;
- the console profile and render scale, and whether you changed other
  switches;
- whether other GPU programs (a browser, say) were open;
- the lines `tools/linux/report-lines.sh <log>` prints. The launcher prints
  the log's path. The script strips colours and replaces your home path,
  user name and host name; read what it prints before you post. It keeps
  the `VRAM:` line, the shader cache and pipeline prebuild lines, the
  5-second fps reports and the `frame stats:` lines;
- a screenshot of the frame-rate counter in a named scene (the prison cell,
  the diner);
- on a crash: `tools/linux/report-lines.sh --all
  $SANDBOX/home/victory-native/data/<title id>/crashes.log`, and on NVIDIA
  the output of `journalctl -k -b -o cat | grep -i xid` (`-b -1` if the
  machine restarted since; `-o cat` leaves out your host name).

Open an issue on this repository with them.

## Commands

```
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory lib-exports <import.lib> [--list]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--validate] [--pipelines] [--list] [--jobs N] [--fill-cache DIR]
victory prebuild --check [recipes...]
victory run <exe> [--execute] [--unimplemented trap|zero] [--strict]
            [--console series-x|series-s] [-- <title arguments>]
victory replay <capture> [--out DIR] [--frames a-b]   (diagnostics builds; docs/replay.md)
victory config
```

Run the title through the launcher, not with `victory run` on the host:
the launcher is what gives it the sandbox, the paths and the switches.

Logging: `VICTORY_LOG=victory_loader=trace,info` (a release build logs
info and above).

## Debugging

A release build has no debugging aids. Build them in with

```sh
tools/linux/build-sandboxed.sh . cargo build --profile diag --locked -p victory --features diagnostics
VICTORY_BIN=target/diag/victory tools/linux/victory-sandbox.sh
```

| Variable | Effect |
|----------|--------|
| `VICTORY_LOG=<target>=debug,...` | debug and trace output |
| `VICTORY_STACKS=20,60` | every thread's stack at those seconds |
| `VICTORY_WATCH=<rva>,...` | logs a title u32 when it changes |
| `VICTORY_KEYS=30:Enter,35:X` | presses keys at those seconds, focus or not; also at frames, on file opens, repeated until something happens (`modules/keyscript.rs` has the syntax). Each press is logged with its frame |
| `VICTORY_FRAME_SPEED=4@1100` | the frame clock ticks 4 times as often as the title asks (at most 16), for the first 1100 frames |
| `VICTORY_CRASH_SAVE=<rva>:<len>,...` | saves title memory to the cache folder on a crash |
| `VICTORY_CAPTURE=<dir>` | saves presented frames (powers of two, or `VICTORY_CAPTURE_FRAMES=<list>`); inside the sandbox the folder must be under its home |
| `VICTORY_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `VICTORY_CAPTURE_SHADER=<hash>` | captures the frame a pipeline with that shader is first bound in, and the next |
| `VICTORY_CARD_STAMPS=1` | times the title's work and VIctory's own on the card, per queue |
| `VICTORY_CARD_STAMPS=parts` | as `=1`, and times each list of every send apart (stand-ins, uploads, preludes, title parts, the check); stamps between lists may drain the card on NVIDIA |
| `VICTORY_PIPELINE_WAIT_MS=24` | the per-frame wait for background pipeline creation (default 500 ms) |
| `VICTORY_SKIP_PIPELINES=<hash>,...` | omits draws and dispatches whose pipeline holds a listed 16-digit shader hash |
| `VICTORY_SHADER_SAVE=<dir>` | saves each shader container the title passes, for `victory shader-info --disasm` |
| `VICTORY_SHADER_LOOP_LIMIT=<n>` | translated shader loops stop after `n` iterations per lane instead of 2^20 |
| `VICTORY_AUDIO_CAPTURE=<file.wav>` | records what the title plays |

Captures and dumps are made from the game's data: keep them out of this
repository ([docs/asset-policy.md](docs/asset-policy.md)). The host debug
layer and WARP (`VICTORY_D3D12_DEBUG`, `VICTORY_D3D12_WARP`) do nothing on
Linux.

Tests need no game data and no GPU (device tests skip):

```sh
tools/linux/build-sandboxed.sh . cargo test --release --locked -p victory-gpu -p victory-shader
tools/linux/build-sandboxed.sh . bash tools/linux/launcher-test.sh
```

## Credits

- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and its
  contributors is the base of everything here: the loader, the runtime
  services, the Direct3D 12 back end and the shader translator. About 30
  of its later pull requests were ported by hand.
- The native Linux runtime is upstream pull request
  [#526](https://github.com/Marvisak/VIctory/pull/526), by spider.
- [fxceless/victory-fork](https://github.com/fxceless/victory-fork) is the
  renderer work this fork started from (merged twice).
- Forks whose ideas were re-implemented here, each credited where it is
  used in the code:
  [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD),
  [Op-lite/victory-scarlett](https://github.com/Op-lite/victory-scarlett),
  [clankenjoyer/neptune-fps](https://github.com/clankenjoyer/neptune-fps),
  [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)
  (with [vitutu1/victory-perf](https://github.com/vitutu1/victory-perf) and
  [ZigZagBoi1/ScarlettPort](https://github.com/ZigZagBoi1/ScarlettPort), which it credits),
  [Kemerd/VIctory-NVIDIA-RT](https://github.com/Kemerd/VIctory-NVIDIA-RT),
  [avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX),
  [daniyalisamuslim-cyber/cgbj-VI](https://github.com/daniyalisamuslim-cyber/cgbj-VI),
  [DexNom/VIctory](https://github.com/DexNom/VIctory),
  [shadowdog00/vi-pc-combo](https://github.com/shadowdog00/vi-pc-combo),
  [PastiiJay/klbf-lab](https://github.com/PastiiJay/klbf-lab),
  [proneonn/Vertex](https://github.com/proneonn/Vertex).
- Also read: [Yaekai/victory-scarlett-3070](https://github.com/Yaekai/victory-scarlett-3070),
  [dfmbrollins/victory-linux-nvidia](https://github.com/dfmbrollins/victory-linux-nvidia),
  [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem),
  [rorodev6/victory](https://github.com/rorodev6/victory) (reading it led
  to a fix in this fork's own indirect budget code),
  [SnickeredMG/specific-assets-vctry](https://github.com/SnickeredMG/specific-assets-vctry).
- Tools: [vkd3d-proton](https://github.com/HansKristian-Work/vkd3d-proton)
  (with dxil-spirv), [bubblewrap](https://github.com/containers/bubblewrap),
  [SDL3](https://github.com/libsdl-org/SDL), and
  [Wine](https://www.winehq.org/)'s D3DCompile for the clamp and its `widl`
  for the vkd3d-proton build.
- Most of this fork's changes were written with
  [Claude Code](https://claude.com/claude-code).

## Licence

GPL-3.0-or-later, as upstream. See [LICENSE](LICENSE).

These files came from upstream and hold or follow others' work, with the
notice in each file:

- `crates/victory-shader/src/gfx10/opcodes.rs`: generated from Mesa's ACO
  opcode table (Valve, MIT).
- `crates/victory-formats/src/texture.rs`: follows AMD's address library,
  addrlib (MIT).
- `crates/victory-formats/src/xma.rs` and `xma/tables.rs`: follow FFmpeg's
  WMA Pro decoder and its tables (LGPL-2.1-or-later).
- `crates/victory-formats/src/bcpack-tables.bin`: the BCPack format's
  constant tables, kept by upstream's decision
  ([docs/asset-policy.md](docs/asset-policy.md)).

Left out on purpose: two Windows-only files that the renderer work this
fork started from carries (`console_insn.rs`, `console_insn_decode.rs`),
ported from
[XCL](https://github.com/ivall/xcl), whose licence is GPL-2.0-only and
cannot be combined with GPL-3.0 code. They are not in this repository. They
emulated, in the Windows build, console CPU instructions that Intel CPUs
lack; this fork's Linux runtime never had that emulation (see
[What is broken](#what-is-broken)).
