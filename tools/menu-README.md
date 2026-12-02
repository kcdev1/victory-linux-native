# The settings menu (F1)

Press **F1** in the game's window to open a box over the picture; F1 or
Esc closes it. Up and Down pick a line, Left and Right change a value,
Enter changes a value or runs an action. While the box is open the game
gets no keys at all (a gamepad still works, and the game is not paused);
the key that closes the box never reaches the game.

Changes are saved at once. They take effect at the next start, except the
frame-rate counter, which changes at once. **RESTART NOW** (press Enter
twice) ends the run, and the launcher starts the game again with the new
settings.

## The settings

| Line | Values | What it does |
|---|---|---|
| CONSOLE PROFILE | SERIES S (default), SERIES X | Which console the game believes it runs on. Series S is faster and takes about 2 GB less video memory. The first start on a profile spends minutes making pipelines. |
| RENDER SCALE | 0.5 (HALF, default), 0.667 (2/3), TITLE'S OWN | The size the world is drawn at before it is scaled to the window. Larger is sharper, slower and takes more video memory. TITLE'S OWN lets the game choose; on our machine it stays at 2/3. |
| FRAME-RATE COUNTER | ON (default), OFF | The frames a second and milliseconds a frame at the window's top left. Changes at once. |
| HARDWARE RAY TRACING | ON (default), OFF | The game's light, shadows and reflections traced on the graphics card's ray hardware. OFF is faster and less accurate. |
| INTRO VIDEOS | PLAY (default), SKIP | SKIP stops movies that do not loop after their first frame. |
| BOUNCE LIGHT | ON (default), OFF | Light bounced from the last frame's colours, in place of the rays the console traces. |
| REFLECTION HOLD | ON (default), OFF | Keeps reflections to the light around them. Off, every reflection shows open sky (eyes glow). |
| TEXTURE STAND-INS | ON (default), OFF | A texture that is not ready yet is drawn blurry, never black. |
| DEPTH TEST ON WRITES | ON (default), OFF | Glass and decals write memory only where they are seen, as on the console. |
| GPU-FILLED TEXTURES | ON (default), OFF | Textures the card filled are kept as it filled them. Off brings mosaic faces back. |

The last five are picture fixes: leave them on, and turn one off only to
compare.

The actions: **RESTART NOW** (or **QUIT THE GAME** when the game was not
started by the launcher's normal start), **DEFAULTS FOR THE NEXT START**
(forgets every saved change; Enter twice) and **CLOSE**.

A line marked SET BY CALLER is set in your shell's environment
(`VICTORY_CONSOLE=series-x tools/linux/victory-sandbox.sh`, say); your
environment always wins, so the menu cannot change it. NEXT START marks a
value saved for the next start; DEFAULT NEXT one that differs from the
launcher's default now (it came from the file, or the counter was changed
at this start) and goes back to that default at the next start.

## The file

`$SANDBOX/home/victory-native/settings.txt` on the host (`SANDBOX`
defaults to `~/sandbox/untrusted`; `$HOME/victory-native/settings.txt`
inside the sandbox). One header line,
then one `NAME=value` line per saved setting, for example:

```
# VIctory settings menu (F1). The launcher takes only NAME=value lines from its own list.
VICTORY_CONSOLE=series-x
VICTORY_RENDER_SCALE=own
```

The game's process writes it (to `settings.txt.new`, then renamed), so the
launcher treats it as untrusted: it never runs or sources it, and takes a
line only when the name is in its own list and the value is one of that
name's words. It reads at most 4096 bytes and 64 lines, skips lines over
200 bytes or with anything but printable ASCII, and skips a last line
without its newline. Nothing in the file can touch the texture budget,
the watchdog, paths or binds. The launcher opens it once, without
following a link and without waiting, and drops what it read when the
path no longer leads to the same place after the read.

Mind that the file may pick the heaviest mix the menu offers (SERIES X,
TITLE'S OWN scale, ray tracing on). The texture budget stays as it is,
but that mix has not been measured, and its shaders are not in the cache
that `tools/linux/warm.sh` fills for the defaults: such a start translates
for minutes first.

Only the normal start (`tools/linux/victory-sandbox.sh` with no victory
arguments) applies the file. `--no-settings`, `--shell` or any victory
arguments leave it out: then the menu writes `settings-unused.txt` instead, which is
never read (for test runs).

## Restart

RESTART NOW ends the run with exit status 75. The launcher starts the game
again only when: it was a normal start, the run lasted 20 s or more, the
watchdog (when you turned it on) did not stop it, and it has not started
again 3 times in a row already. When you set `GPU_TEMP_RESUME_C`, it also
waits until the GPU is at that temperature or cooler (up to 5 minutes);
without it, no temperature is read. Otherwise it says why and stops.

## The capture key (F9)

Not part of the menu, and it works with the box open or closed: **F9** in
the game's window (or both sticks of a gamepad pressed together) saves the
picture on screen, at full size and without the counter or the box, as
`<date>-<time>-f<frame>.png` (local time, the number of the presented
frame), and the log says the frame, the time and the file on one line
(`sighting saved`). The frame that is saved takes a little longer.

The files go to `sightings` in the game's data folder:
`$SANDBOX/home/victory-native/data/sightings/` on the host; a test run
with a folder of its own (`VICTORY_CAPTURE`) keeps them in
`<that folder>/sightings/`. They are written by the game's process, so
treat them like everything else under `$SANDBOX`.

Builds with diagnostics also list the frame after the saved one, whole
(`...-f<frame>-ops.txt`, as `VICTORY_LIST_FRAMES` lists a frame) and save
that frame's picture too, so a listing always has its picture; **F10**
does the same and dumps that frame's targets into `...-f<frame>-targets/`
(as `VICTORY_DUMP_TARGETS` does; that frame stalls for a while).

## Switches

- `VICTORY_SIGHTING=0`: no capture key; F9 then goes to the game.
- `VICTORY_KEYS=frame=200:F9` (builds with diagnostics) presses the
  capture key from a script (`F10` too).
- `VICTORY_MENU=0`: no menu at all; F1 then goes to the game.
- `VICTORY_MENU_OPEN=1` (builds with diagnostics): the menu is open from
  the start.
- `VICTORY_KEYS=...:F1` (builds with diagnostics) presses F1 from a script.

## Tests

`tools/linux/launcher-test.sh` runs the launcher's own menu blocks, and
the whole launcher with a stub `bwrap`, without a GPU
(`tools/linux/build-sandboxed.sh . bash tools/linux/launcher-test.sh`); the
victory-gpu tests run the launcher's file reading against the runtime's
over the same cases.
