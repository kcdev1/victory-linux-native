# Frame capture and replay

`victory replay <capture>` rebuilds frames the title rendered, without the
title: from a capture file the diagnostics build writes while the title
runs, it recreates the title's D3D12.X objects through the same
`victory-gpu` entry points, feeds them the recorded calls, and writes the
presented picture (and, with `--targets`, the render targets) as PNG. A
shader, binding or speed change is then tried on a fixed, known frame in
seconds: two replays compare pixel for pixel, and `--repeat` times the
frames pass after pass.

Diagnostics builds only (`--features diagnostics`); nothing of it is
compiled into a plain build, and a diagnostics run that does not arm a
capture behaves as before (see "Cost when off").

The tool was first written on an older line of this fork's work and then
brought to the fork; "On the fork" below says what changed with it.

## Using it

Both need the diagnostics build (`cargo build --profile diag --features
diagnostics`, `target/diag/victory`; the launcher's `VICTORY_BIN`).

Capture (in the sandbox, like any run):

```
GAME_DIR=<your game folder> VICTORY_BIN=target/diag/victory \
VICTORY_TITLE_RESOLUTION=1920x1080 \
VICTORY_REPLAY_CAPTURE=$HOME/replay/scene.vrc VICTORY_REPLAY_FRAMES=1298-1300 \
    tools/linux/victory-sandbox.sh
```

`VICTORY_REPLAY_FRAMES` takes frame numbers as `VICTORY_CAPTURE_FRAMES`
does (commas), and ranges `a-b`; the capture covers the frames from the
lowest to the highest listed. The path is used as given, like
`VICTORY_CAPTURE`'s: inside the sandbox it must be under the sandbox home.
The file is written as the run goes; it is complete when the log says
`replay capture closed`. Capture with `VICTORY_LATE_WAIT` unset and
`VICTORY_RELAY=0` (the launcher sets it to 2): see "What this misses". When the frame before
the first captured one is presented, the capture reads back the textures
the GPU wrote before the frames (see "GPU-written history": a stall of
seconds, logged as `replay capture: GPU-written textures saved`);
`VICTORY_REPLAY_SNAPSHOT=0` leaves that out.

Replay (same sandbox launcher, no game files needed; `GAME_DIR` must
still name a folder, an empty one will do):

```
GAME_DIR=<a folder> VICTORY_BIN=target/diag/victory \
    tools/linux/victory-sandbox.sh -- replay $HOME/replay/scene.vrc --out $HOME/replay/out \
    [--targets] [--frames 1299-1300] [--repeat 5] [--debug] [--no-snapshot]
```

- `--out`: where PNGs go (`frame-<n>.png` as `VICTORY_CAPTURE` names them,
  target dumps as `VICTORY_DUMP_TARGETS` names them). Default: beside the
  capture.
- `--frames a-b` (or numbers and ranges with commas): the captured frames
  to replay. Frames before them are replayed too (they make the state the
  wanted ones start from), frames after them are not; only the wanted
  ones are saved, and repeated. Default: every captured frame.
- `--repeat N`: N passes. The first replays everything up to the last
  wanted frame and saves the pictures; passes 2 to N replay the wanted
  frames again (see "Passes").
- `--save-pass P`: the pass whose frames are saved (default 1). A later
  pass has the GPU-written history (TAA, exposure, culling depth) of the
  passes before it; the capture holds it as of the frames' start only
  (its snapshots). The timing table leaves that pass out.
- `--late`: keep `VICTORY_RELAY` and `VICTORY_LATE_WAIT` as the environment
  has them. The launcher turns the relay on; without `--late` the replay
  sets both to 0 and submits synchronously, on one thread, the same way
  every time (with the relay, shader writes land and held work runs on
  threads of their own, so what a recorded page overwrites, and when,
  differs from replay to replay: the first fork timing replay faulted in
  frame 1298 where the picture replay of the same capture had not). Time
  with `--late` when the change being measured is in the relay or
  late-wait code.
- `--no-snapshot`: the capture's snapshots of GPU-written textures are not
  put back: the frames start from cleared targets and caches, as with
  captures before format 2.
- `--targets`: also the render targets the saved frames write.
- `--debug`: each host list runs alone and timed (below).
- `--cache`: the shader cache folder (default: the configured cache's
  `shaders`, as `run` uses).
- `--inspect a-b [--writes ADDR,...]`: replays nothing and needs no GPU:
  prints the records `a` to `b` (record numbers as the watchdog gives
  them) with the objects they name (made where, freed where) and the
  object whose memory each address falls in; for every submission among
  them, the commands of its lists since their last reset that name an
  object no longer live or an address no object holds; and with
  `--writes`, every record that writes or waits for a value at those
  addresses (bottom-of-pipe writes, recorded pages with the value they
  hold there, memory copies). The frame and window records are listed
  first.

Every frame's picture is saved when the frame's present is replayed (pass
1), so a later hang leaves the pictures of the frames before it; with
`--frames a-b` the replay stops after frame `b`.

It prints, per frame and pass, the run's draw and dispatch counts and the
replay's, and how many list calls it left out (lists not reset within the
capture and without earlier commands: expected in the first captured frame
only); then the frame's times:

```
pass 2 frame 1299: 312.4 ms (180.2 preparing: copies 60.1 ms 210.3 MB, textures 20.4 ms 95.0 MB; 110.3 on the GPU; 15.2 copying back 3.1 MB); 41 submissions; the replay's own 6.0 ms writing 1210 pages, 0.0 ms making pipelines
  submission 1: 3 lists, preparing 1.20 ms, on the GPU 3.41 ms, copying back 0.05 ms
  ...
```

The split is the frame line's (`host.rs`, "fps, ms/frame (... preparing:
copies, textures; on the GPU; copying back)"), from the same counters,
taken per replayed frame: preparing is the submitting thread's work before
the lists go to the card (title memory copies and texture refreshes among
it), on the GPU is the time it stood waiting for the card, copying back is
what shaders wrote put back into title memory. The frame's own time is
from the end of the frame before to its present; the replay's own work in
it (writing the recorded pages, waiting for pipelines) is given apart and
is not the title's cost. A submission sent ahead (`VICTORY_LATE_WAIT`) has
no GPU time of its own: its wait shows in the settle that waits for it.

With `--repeat` 2 or more, a table follows: per wanted frame, the median and
fastest over passes 2 to N of each column, and the median GPU time of each
submission by its place in the frame. Pass 1 is left out of it (it makes the
pipelines and saves the pictures). A change's effect on a fixed frame is
then two replays of the same capture, one per build.

## Passes

A pass after the first replays the records of the wanted frames again: the
recorded pages are written again before the calls that read them, so the
title memory the frames read is what it was; the calls go through the same
functions. Objects stay: the releases inside the wanted frames wait for
the last pass, and a creation inside them whose object is still there is
not made again (a list is reset with the allocator and pipeline its
creation names, as its creation leaves it open). Frames of passes after
the first are numbered `pass << 32 | frame` for the queue, so no capture
list or dump names them (nothing is saved, nothing is traced); the frame
clock (`frame::current`) goes on counting, as the title's would.

When the first repeated frame continues a command list from an earlier
frame, each later pass rebuilds that list's recording back to its last
reset before starting the frame clock. This includes already closed lists
that the title submits before resetting again. Recorded pages are available
while the earlier commands are recorded. The live memory from the previous
pass is restored before the repeated frame begins.

What differs from the first pass: memory the GPU wrote and the title did not
(render targets, shader-written buffers, bottom-of-pipe values) holds what
the previous pass left there, as in the title's next frame; a wait for a
memory value that only grows (a value the title counts up and the GPU
writes) is met at once on a later pass, where the first pass held the
waiting list behind its producer, so cross-queue order can differ. For
timing that matters little; judge pictures on pass 1.

## Where calls are captured

At the title-facing boundary: every D3D12.X method the title calls through
an object's function table. There is no other place: the title's inlined
code writes nothing (our command list limits are zero, so every command
reaches the table as a call), and below the boundary VIctory's own state
(host lists, shadows, staging buffers) is already the result of its
current code, which a replay is meant to test.

When a capture is armed, every object the device creates gets a copy of
its function table in which each recorded method is replaced by a shim
(`replay/methods.rs`). The shim records the call and calls the method
itself. Objects keep their layout; only the table pointer differs
(`object::retable`). With no capture armed no table is copied, so a
diagnostics run without the switch takes exactly the old paths: the cost
when off is nil per call (one branch at device creation), one relaxed load
per host submission (`replay::submitted`) and per memory hook (`WINDOW`).

Methods are described once, in one table (`replay/methods.rs`): the
function, its exact signature, and per argument a codec. The `methods!`
macro turns each line into the shim (record and forward), and the replay
call (decode and call the same function). Methods are found by function
pointer, not slot, so slot fixes in `list.rs` or `queue.rs` need no change
here, and both list and queue layouts (older titles, `ID3D12Device11`) are
served by the same lines. Release (slot 2) is wrapped for every kind
without being named. Table lengths per kind (`record.rs` `table_len`):
device and list 160, queue 36, resource 32, the rest 24, as the fork's
`Table<N>` statics have them.

Codecs: plain values (integers, floats, GPU addresses and descriptor
handles, which are title memory addresses: see below), objects (replaced by
ids), out-pointers for created objects, ignored pointers (passed as null),
and *nodes*: a pointer to bytes, with fix-ups where the bytes hold object
pointers or further pointers (each a node in turn, such as shader bytecode
in a pipeline stream, semantic names in an input layout, barrier arrays in
barrier groups). Big byte arrays (shader containers, root signature blobs)
go to the blob store. An encoder per structure says where its pointers
are; decoding is generic, so a replay needs no per-structure code. The
sizes the encoders read are asserted against the methods' own types
(`methods.rs`); the pipeline stream walk is `pipeline::subobject`'s, the
one `create_stream` uses.

What is recorded:

- always, from device creation on: object creation (with the memory each
  created object owns), descriptor writes and copies, the releases that
  free an object, the device creation itself. These are rare next to
  draws; they make the state at the capture's start (decision: a log from
  process start, not a serialization of live objects, because VIctory's
  descriptor records (`descriptor::VIEWS`) hand out indices and
  generations that the title copies into descriptor memory: replaying
  every creation and destruction in order reproduces them exactly, which
  a serialization of the live tables could only do by also restoring
  their free lists);
- within the capture's frames: every other recorded method (list
  commands, waits, submissions, signals, presents), and title memory
  (below).

Calls are committed in order under one lock. Within the captured frames
commands, waits, submissions and presents are serialized (they run one at
a time) so that what they read of title memory is attached to the right
call. Creations are not: they read no title memory for the GPU, and a
committed resource's creation calls the title's allocator, whose hooks
could wait for a title thread that waits for us.

### On the fork

- The fork ignores the root signature setters (they are `ignored_state`
  slots): not recorded.
- Waits for memory values (`list.wait_value`, `list.wait_value64`) and
  queue waits for fences (`queue.wait`) are recorded. The fork honours
  them: a list is cut at its waits and its queue stands there until the
  value is in memory (`queue::cuts`, on by default), a queue that waits for
  a fence holds what it is given. Without them a replay ran waiting work
  at once, before its producer.
- Each look at a wait (`ValueWait::met`) is recorded with its answer
  (`REC_WAIT`, before the call it was made in), and the replay's looks
  during that call get the run's answers, in order, by address: its
  queues hold and run what the run's did. The replay's own memory is not
  enough: a value the GPU writes is the replay's GPU's (and a shader's
  write through raw addresses comes back only when its list has run), and
  recorded pages hold the run's values of the whole page, so a page can
  put back an older counter beside the one the title wrote. Without the
  answers (captures before 2026-11-24, first fork try) waits the run met
  went unmet in the replay, the present forced them out of order, and the
  next frame's GPU work faulted. A look with no answer of the run's uses
  the replay's memory; the frame line counts both.
- A wait check on the thread of a recorded call is saved with that call.
  In older captures, a resource creation or descriptor write committed
  while a queue call was running could take some of its checks. Replay
  carries those answers across such calls until a queue or fence call
  checks them, up to the next serialized call or frame boundary.
- The replay's present is the fork's `queue::present` with no planes: what
  the queues hold runs, flights sent ahead are settled, the frame counts,
  render targets are dumped for listed frames; no window is made. The
  presented texture is then read back and saved.
- Not recorded, as before: frame pacing, markers, the page-mapping batches
  (`queue.copy_page_mappings`, see "What this misses"), depth bounds (the
  fork logs and drops them), the unknown 0x470 list method.

## Memory: by use, not by range

Console GPU addresses are CPU addresses, and descriptors, root arguments
and indirect arguments hold them. A replay therefore puts every piece of
memory at the address it had: GPU addresses in arguments and in memory
contents stay valid as they are, and only object pointers need ids. The
capture's footer lists the address ranges the replay needs (title pages
read, and the memory of every resource, heap and descriptor heap it
creates); the replayer reserves them before anything else (fixed,
`MAP_FIXED_NOREPLACE`, no swap reservation), and its allocator
(`resource::use_allocator`, and `Memory::new` for heaps) hands each
created object the address the capture recorded for it.

The reserved memory is entered in the loader's region table as committed
read-write memory (`vm::adopt`) and the loader's fault handler is
installed, so the fork's write watch and guards work on it as on the
title's: a page the replay writes (a recorded page, a new object's zeros)
opens its guarded block, and the next refresh copies what changed, not
the whole range. Without it every refresh copied its whole range and the
replay's "copies" were not the run's. `VICTORY_REPLAY_WATCH=0` leaves it
out (if the guards misbehave in a replay).

Contents are recorded where VIctory reads title memory for the GPU, and
only what is read there during the captured frames. On the fork:

| read | where |
|------|-------|
| shadow refreshes (vertex, index, constant, indirect and view ranges, heap buffer passes, card copies' CPU side) | `shadow.rs` `update_free` (seen), `Shadow::copy` through `host::copy_mapped` |
| upload fills (root constant buffers, placed copies) | `host::copy_mapped` (`Step::Fill`) |
| title-to-title copies at submission | `host.rs` `run_deferred` (`Step::Copy`) |
| `CopyMemoryToMemoryX` | `list.rs` `copy_memory` (its own copy at submission) |
| descriptor copies | `descriptor::copy_simple` |
| texture refreshes (detiling into staging) | `texture.rs` `refresh_timed`: the in-place hash, `copy_mapped`, `read_into`; seen where it finds the texture unchanged or throttled |
| rectangle lists expanded on the CPU | `draw.rs` `rectangles` (in place at submission) |
| merges and compares (copy-back, the relay, the card's copies) | `host::read_into` |
| waits for memory values | `host::read_into` (`ValueWait::holds`) |
| descriptor records (title-copied descriptors) | `descriptor::view`, `descriptor/host.rs` `mirror`, `draw.rs` fresh table keys |

And VIctory's own writes into title memory, noted (the replay makes them
too): `copy_mapped` and `write_mapped` into title memory, every
bottom-of-pipe write (`queue::Written::write`, on whatever thread lands
it), texel read-backs (`host.rs` `read_backs`), the destinations of the
title-to-title copies above.

The unit is the 4 KiB page. The capture keeps, per page, the hash of what
the replay will hold there; a read compares the page's current contents
with it and records the page (content-addressed, deduplicated, compressed)
only when they differ. A *seen* hook covers what VIctory takes from its
own copies made before the capture (a watched texture or buffer range the
title did not write since): such a range is recorded once, the first time
the capture sees it used. Writes VIctory itself makes into title memory
update the hashes without recording the pages, because the replay makes
the same writes from its own GPU work; so a page the GPU wrote is not
overwritten by the capture's GPU results unless the title wrote it too.

A page is recorded with the call during which it was read, and the replay
writes it before making that call: the title's memory then holds what it
held when that call read it, also for memory the title reuses within a
frame (rings of constants).

### What this misses

- memory read on a path that is not hooked (a new read path must call
  `replay::read`/`replay::seen`; the table above is the list, checked
  against the fork's code when it was written);
- reads made off the submitting thread while no recorded call runs: with
  `VICTORY_LATE_WAIT`/`VICTORY_RELAY` the relay thread and the late-wait
  helper merge title memory when the card is done, and
  `VICTORY_WIDE_REFRESH=1` refreshes on worker threads; such a page is
  attached to whichever call commits next, so the replay may write it
  after the moment it was read. Capture with those off (the defaults);
  replay with any of them only with `--late`. The launcher turns the relay
  on (`VICTORY_RELAY=1`): capture with `VICTORY_RELAY=0` for a capture the
  replay can follow exactly;
- the page-mapping batches (`CopyPageMappingsBatchX`) are not replayed:
  the replay holds the contents the frames read at each address, not the
  mappings. Memory the title had unmapped reads as zeros in the run and is
  recorded as such;
- the capture's own stale reads: VIctory keeps what a first copy took of
  ranges it judges unchanged (write watch, guards, the texture hash taken
  every eighth frame, partly mapped textures read every 30 frames); the
  replay takes the current contents, so it may draw what the console
  would, where the run did not;
- render target and depth descriptor records hold object pointers (the
  fork's `RtvRecord`, 40 bytes; depth records): the replay never writes
  recorded pages over the memory of render target and depth heaps (their
  records come from the replayed `CreateRenderTargetView` calls), so
  render target views a title copied itself with plain memory copies are
  lost;
- buffers shaders read only through directly indexed heaps are refreshed
  by the heap buffer pass; if a range of them was taken before the capture
  and never changed, it is recorded once as seen at its first use in the
  frames (or not at all if no frame touches it);
- the replay's memory is what the capture recorded or VIctory itself
  wrote: anything else the title had there reads as zeros;
- `allocate_upload` memory is the title's (a `Vec` of ours it writes into):
  the replay hands back the capture's address, which it reserved, and the
  title's writes there reach it only as pages read;
- snapshots (see "GPU-written history") are taken from each texture's
  host state between submissions; a submission another thread makes while
  the snapshot is taken (between the present before the frames and the
  window) is not in the capture, and the barriers of the read-back assume
  the state the texture was left in. The title presents and submits its
  graphics work on one thread; check the log if it does not.

## GPU-written history

What the GPU wrote to host textures before the frames is in no title
memory: render targets, depth and unordered access textures, the fork's
colour twins of depth textures and twins of depth planes, and textures the
title fills that the host copied or resolved into (`texture::host_written`).
Without it a replay starts the frames with these cleared: the first fork
capture of a lit room (frames 1290-1300) replayed with exact counts but
far darker than the run, the lamp light and most of the scene missing
(RMSE 0.217 against the run's frame, 0.218 after eight passes of frame
1300: not history that converges over frames, but cached shadow maps,
light grids and caches made before the capture and reused).

Snapshots (format 2, `replay/snapshot.rs`): when the present of the frame
before the first captured one returns, on that thread and before the
window opens, the capture takes every title texture whose host copy is
made and holds such contents (`resource::gpu_written`; not the textures of
views placed in title memory, which no title object names) and reads back
each subresource of its host copy, twin and depth plane twin, through
read-back buffers of at most 64 MB a batch (a subresource bigger than that
alone; one over 512 MiB leaves its texture out). Each batch waits for the
card (`Host::execute`), so what is read is what all work sent so far
wrote. The rows are packed tightly, cut into 1 MB pieces, hashed and
deflated on up to six threads, and stored in the blob store as each batch
is read (deduplicated: cleared textures cost next to nothing). The records
(`REC_SNAPSHOT`: the texture's id, which host texture, the host
description, the twin's state, whether the host copied into it, and per
subresource its row size, rows, slices and pieces) go before the window
record. The log line `replay capture: GPU-written textures saved` gives
the textures and MB per kind (target, depth, unordered, copied into,
twin, depth plane twin), the MB stored, the seconds, and the textures left
out (multisampled, too big); `replay capture: snapshot records written`
the records and the textures released meanwhile.

The replay meets the records after the creations that made those
textures (and before any submission of the frames): it makes the host
copy (and twin) if the creation log has not, checks that its description
and each subresource's layout are the run's (else the snapshot is
refused and logged; a texture whose run copy lacked its top mips, made
while the run's card was tight with `VICTORY_TEXTURE_MIP_DROP=auto`, gets
its replayed copy made without them too, from its creation on), uploads the rows through upload buffers of at most
64 MB a batch, sets the twin's state (`Twin::behind`) as the run had it,
and marks textures the host copied into as host-written (from their
creation on, so no upload from title memory goes over the snapshot). It
prints `N GPU-written textures put back as the run had them before the
frames (MB, s); refused; left out` before `replaying frames ...`. Host
copies made for snapshots count against the cap on texture memory
(`crate::vram`) as any use does; the read-back and upload buffers are in
the PC's memory. The records come before the frames' own, so passes after
the first do not put them back: those keep the history of the pass before
(see "Passes").

Textures the title fills whose memory is not all mapped when the frames
start (streamed textures, with resource objects or of views placed in
title memory) are saved the same way (format 4: `REC_PLACED_SNAPSHOT`
names a placed view's texture by its address and description, as
`resource::texture_at` does): their host copies hold what was uploaded
while the pages were there (a refresh that finds nothing mapped keeps the
copy as it is), and the capture records those pages as zeros, so the
replay, whose memory there is zeros and mapped, uploaded black. The first
snapshot capture had 186,000 such zero pages in its frames, 128,000 of
them outside every resource object (placed views). The replay marks them
as the host's (no upload from title memory) from the start, placed views'
textures made then. shortcut: a mip that streams in during the frames
reaches the run's copy (within 30 frames) and not the replay's.
`VICTORY_REPLAY_SNAPSHOT_UNMAPPED=0` leaves these textures out.

Textures the title fills that shaders pick by index from the view heap
are made ready by the heap pass when their slots are written or their
memory is remapped, and not looked at again: one made ready before the
capture is never read in its frames, no page of it is recorded, and the
replay's copy came from zero memory (snap9: the G-buffer albedo target
black where the run's showed walls, posters and the window frame, normals
without their maps, from the first lit pass on). So when the present of
the last captured frame returns, the capture also reads back every texture
the title fills that has a host copy, was there when the frames started,
was not snapshotted at the start, and whose title memory the frames did
not record whole (`replay capture: textures the title fills, not recorded
in the frames, saved`, kinds `filled` and `placed, filled`). Nothing
refreshed those copies during the frames, so they hold what they held at
the start. These records (`SNAP_LATE`, format 5) come after the frames; the
replay puts them back at the window record, before the frames, and marks
the textures as the host's from their creation (no upload from title
memory). The host copies, not title memory, are taken: a host copy can
differ from its memory (a partly mapped texture is read every 30 frames, a
texture in view memory hashed every eighth frame, a staging buffer not yet
uploaded, mips dropped), and the replay should start from what the run's
shaders sampled. The memory of placed views' textures with snapshots is reserved by the
replay too (after the footer's ranges; `replay memory reserved for placed
views' textures with snapshots`): the pass over the heap's views takes a
placed texture whose memory is not mapped for streamed out and lets its
slots show nothing, and memory the frames never read is not in the
footer. In snap10, 9,600 of 11,704 placed snapshots lay in such memory,
and the static room sampled zeros through them (albedo black where the
run's was textured). Nothing is written there; the textures are the
host's (no upload from it). `--no-snapshot` reserves none.
The pass makes at most 4,096 due slots ready a frame (and 192 MB, 250
ms): the run's were made ready over the frames before the capture, while
in a replay every slot is due at once, so most stayed null in the frames
replayed. A replay makes all due slots ready in its first pass
(`VICTORY_REPLAY_HEAP_BUDGET=1` keeps the run's budgets), but leaves null
the slots of placed textures it holds nothing of (no snapshot, no
recorded page: in the run they had no host copy when the snapshots were
taken, and made from zeros they took the VRAM that 708 snapshots then
lacked); the frame lines count them. Placed views' snapshots are put back
at the replay's start, before the pass makes any host copy. As the frames
start, every null slot of a shader-visible heap that views a texture
object with a host copy is made (`N null host slots ... made as the frames
start`; `VICTORY_REPLAY_MAKE_SLOTS=0` leaves them): the run's 12,400 slots
of targets, depth and unordered access textures that shaders pick by index
were made, the first replay's 8,647 of them null. Those turned out to be
slots the title fills with plain memory copies of descriptors (snap10:
15,002 recorded pages of its view heap at slots 361,000 and up, no
descriptor copy call there): in the run a draw reading such a slot
through a table made it, and it kept what it showed; in a replay the
records arrive as recorded pages, so a replay mirrors the slots of every
recorded page that lies in a shader-visible heap as a descriptor write
would (`VICTORY_REPLAY_MIRROR_PAGES=0`: not), for views of texture objects
that have a host copy only: the run's slot of any other view copied as
bytes kept what it showed. Snapshots are put back in batches of at most
64 MB, many textures to a submission. A texture object with a snapshot
gets its host copy when the replay creates it, so that the passes of the
frames cannot fill the cap on texture memory before its snapshot is put
back; and the pass over the heap's views leaves null, as it does for
placed views, a texture object the title fills that has no host copy, no
snapshot and no recorded page.
A texture's memory counts as recorded when the page of its first byte is
(`VICTORY_REPLAY_WANTED=any`: any page of the span its description
covers, as before): the run records a texture from its first byte when
it reads it, and a texture the title keeps only the small levels of is
described over the textures placed where its large levels would be,
whose pages made it count. A placed snapshot also covers views that differ
from it in the filler words of the description only, and a texture that
has a host copy already is made. In snap10 on an earlier build of the
fork the pass otherwise made 20,767 host copies and found 4,188 more refused at the
cap (title memory 5,635 MiB spanned of 7,045 summed), against the
capture's run with 3,931 MiB live (5,279 of 5,414). A slot whose texture
the cap refuses stays due in a replay, its host slot null and not marked
made, for a later pass (`VICTORY_REPLAY_KEEP_REFUSED=0`: done, as before:
null for the rest of the replay); the frame lines count those looks.

`VICTORY_REPLAY_HEAP_BUDGET=1` bounds the replay's pass as a run's are
(4,096 slots, 192 MB and 250 ms a pass, three times that for a backlog):
with every slot due at once, most stay queued past the frames replayed,
so a replay with it shows no refusals but fewer textures, not a replay
without the cap.

`VICTORY_TRACE_PS=<hash>,...` (diagnostics, run and replay alike): for the
first draws (`VICTORY_TRACE_PS_DRAWS`, 2) of the frames listed in
`VICTORY_CAPTURE_FRAMES` with one of these shaders, `trace: draw:` gives
the draw's bindings as the frame listing has them; once per such frame
the view heap's texture slots are counted by state (`trace: slots:`: view
kind, host slot made or null, in the queue of textures picked by index,
host copy, where its contents came from: snapshot start or end, the host's,
a copy the host made, an upload from title memory, none; memory mapped or
not), and listed (`trace: slot N:`) for every 64th slot and the first 40 of
each state that shows nothing. It reads no title memory for a capture.
`VICTORY_REPLAY_SNAPSHOT_FILLED=0` leaves them out. They
can be gigabytes (block-compressed texels deflate little): the log line
gives their MB.

shortcut: every such texture is saved, also those the frames overwrite
before reading them (that cannot be told cheaply); multisampled textures
are not (the host copies them to no buffer).

Copies of title memory (format 3): what shaders write to a copy's ranges
declared as written goes back to title memory after each submission (with
the relay off, in the same submission: copies in the PC's memory by their
snapshot, copies in the card's memory by the compare on the card and the
fetch of the pieces that differ), so the recorded pages hold it. What a
shader writes outside the declared ranges never goes back (a copy in the
card's memory keeps it until a declared range holds its piece): only the
copy has it, and a replay, which makes its copies from title memory, does
not. So the capture also compares every copy (title buffers' and windows',
in the PC's memory as mapped, in the card's memory read back in batches
of at most 64 MB) with title memory, page by page, where the copy is
current with what the title wrote (write watch; memory not watched is left
out, as are ranges not copied back yet and bytes of a card copy's CPU side
not sent up). Each 4 KiB page that differs is recorded with the copy's
bytes (`REC_COPY_PAGE`, before the window), and the capture takes the page
as known with title memory's hash: the replay writes the copy's bytes
there before the frames, its copies take them, and a read in the frames
records the page again only once the title has written it. The log line
`replay capture: bytes only the GPU wrote in copies of title memory saved`
gives the copies, the MB compared and read back from the card, the copies
and pages with such bytes, the bytes, and the copies with the most; the
replay prints `N pages only the GPU had written in copies of title memory
put back`. `--no-snapshot` leaves them out too.
`VICTORY_REPLAY_COPY_CHECK=1` makes the same comparison at each captured
frame's present and logs it only (`... (check, not recorded)`): whether
shaders leave such bytes during the frames too (a diagnostic: it waits for
the card and makes submissions inside the frames). If the line says 0 pages,
buffers were not what a replay lacked.

Such a page is not always a shader's: where the tracking missed a title
write, the copy holds the older bytes and the comparison takes them for
the GPU's (the copy is current by the tracking, and differs). The replay
then puts the stale bytes back as well. The stale copy probe
(`VICTORY_STALE_PROBE=<frame>[+<frames>]`, `crate::stale_probe`) tells
the two apart in the title: after each refresh in those frames it compares
the whole refreshed range with title memory, counts per kind of copy what
still differs and by which guard, and at later looks what moved since
(title memory alone: a missed write). In a replay the same probe checks
the tracking of the replay's own writes only; title writes the run missed
are in the capture as copy pages, not as differences.

Several frames in a row can still be captured: history the frames build
anew (TAA, exposure) converges over them.

Command lists recorded before the capture's first frame: while a capture
is armed, every list's commands since its last reset are kept with the
list (objects as pointers, sharded by list so recording threads do not
wait for each other; `VICTORY_REPLAY_LISTS=0` keeps none). When the
frames start they go into the stream after the window record, one block
per live list. Each kept command carries where the title made it (how
many calls of the stream came before it), and its objects get the ids
they had then (object addresses are reused once freed: the capture keeps
each address's lifetimes). The replay plays the kept commands there,
among the creations, releases and view writes around them: VIctory
resolves render target records, descriptor slots and objects when a
command is recorded, and the title frees and reuses them before the
frames. The bound pipelines are made before the first kept command. So
lists recorded a frame ahead, or once and executed every frame, replay
whole, and their draws count where the run counted them. Kept commands
include the lists' waits for memory values, so a list kept from before the
frames is cut where the title's was. The replay tracks which of its host
lists are open and closes one before a reset that finds it open (the
title had closed it, in a recording the capture does not hold). Older
captures (made before the capture kept lists' earlier commands, or
`VICTORY_REPLAY_LISTS=0` at replay time):
the replay closes every list made before the frames, skips any list not
reset within them, and says how many calls it left out.

## Replay

1. Reads the trailer and footer, reserves the recorded address ranges,
   enters them in the region table, maps the file.
2. Indexes the blobs, parses the records, prunes: pipelines created before
   the capture and never named during it are not created (the title makes
   some 60,000; translating them would take minutes), with the calls on
   them.
3. Installs the allocator and the fault handler, creates the host device
   (`host::host`, as `run`), creates the device object with the recorded
   interface (which picks the older or newer table layouts).
4. Feeds the records in order: memory pages first, then each call through
   the same `victory-gpu` functions, objects mapped by id, created objects
   bound to their ids. Creation results are compared with the capture's
   and differences logged. The pipelines the frames bind (set, or given
   at a list's creation or reset) are made before the first captured frame
   (or right after their creation within the frames): the replay asks for
   them and waits for the workers, all at normal priority, with a
   progress line every 5 s and the shader cache's hits and misses, so no
   draw is dropped for a pipeline still being made. Other pipelines are
   made only if the host pipeline library starts them early, and are not
   waited for. The shader cache is keyed by the executable's hash and the
   translation switches: after a rebuild every shader the frames bind is
   translated again (the point when testing the translator; otherwise the
   cost of a rebuild, paid on pass 1).
5. Before the captured frames, memory a released object gave back is
   returned to the kernel (a long creation log zeroes every resource's
   memory once); within them it keeps its contents.
6. Presents are the fork's present without planes (above); the frame
   counter is set to the captured frame numbers, the targets noted for
   `--targets` are saved, and the presented texture is read back and
   saved (pass 1).
7. Per frame, prints the captured draw and dispatch counts next to the
   replayed ones, and the frame's times.
8. A watchdog: with no progress for 10 s it prints, to stderr, the record
   and method being replayed (or the pipelines waited for), the host
   GPU's progress (fence values sent and reached, submissions started and
   finished, and what the submitting thread does and since when: a GPU
   that faulted or is stuck in a shader shows as phase 2, waiting for the
   card), every thread's kernel state, wait channel and system call
   (`/proc/self/task`), then every thread's stack
   (`victory_loader::linux::stacks`). If the submitting thread has waited
   for the card for 10 s, or the device was removed, it then ends the
   replay; otherwise after `VICTORY_REPLAY_STALL_EXIT` seconds without
   progress (default 60, 0 never). It ends with exit code 4, also when
   taking a stack faults. The launcher's heat pause holds a replay too (the
   present waits while `VICTORY_PAUSE_FILE` exists).
9. When it is done (or fails), the process ends through `replay::end`:
   the pipeline workers take no more pipelines and those being made are
   finished (up to 30 s, with the library save that follows), the pipeline
   cache is saved, an empty submission waits for the card, and the process
   ends with `_exit` (no exit handlers), as the title's end does. A replay
   that returned from `main` instead ended with exit code 139: the
   driver's exit handlers ran while a worker was still compiling a
   pipeline the host library had started early (a segfault in the NVIDIA
   SPIR-V compiler, and an MMU fault of the card's, Xid 31).
10. `--debug`: each host list runs alone and timed, its commands noted, a
   breadcrumb written after each (`VICTORY_D3D12_DRED`,
   `VICTORY_GPU_TIMING`, and vkd3d-proton's `breadcrumbs` in
   `VKD3D_CONFIG`): a list still running after 5 s is logged with every
   command and the first unfinished one. `VICTORY_GPU_TIMING` turns
   `VICTORY_LATE_WAIT` off; do not time with `--debug`.

The capture file is untrusted input for the replayer: every length, count,
offset and id is checked against what was read, nodes are bounded in
depth and size, and decompression is bounded. GPU addresses in a capture
are used as the title's were (they name memory the replayer mapped, but
nothing stops a forged capture from naming others); run replays in the
sandbox, as the title.

## Format

One file, written front to back:

- 12-byte header: `VICREPL1`, format version (u32 LE): 2 since snapshots,
  3 since copy pages, 4 since placed views' snapshots, 5 since snapshots
  taken at the end (this build writes 5 and reads 1 to 5; older captures
  lack those records);
- chunks: kind (u8: 1 stream, 2 blob, 3 footer), flags (u8: 1 deflated),
  raw length (u32 LE), stored length (u32 LE), for blobs the BLAKE3 hash of
  the raw bytes (32), then the payload;
- a 16-byte trailer: the footer chunk's offset (u64 LE), `VICREPLE`.

Stream chunks hold whole records, varint-encoded:

| record | fields |
|--------|--------|
| wait | address, met (u8): a wait looked at during the next call |
| name | method id, name: the ids calls use in this file |
| device | interface id, interface version |
| call | method id, `this` id, arguments (each tagged: value, object, unknown object, null, node, out), return value, created objects (id, memory spans) |
| page | page number, blob hash |
| zero page | page number (unreadable when read) |
| snapshot | a texture's id, side (host copy, twin, depth plane twin), host description (dimension, width, height, depth or layers, mips, format), twin state, flags (host copied into it), subresources (index, row bytes, rows, slices, pieces: blob hash and bytes); before the window record |
| placed snapshot | a placed view's address and resource description (14 words), then a snapshot as above (id 0); before the window record |
| copy page | page number, blob hash: a copy of title memory's bytes where only the GPU had written them; before the window record |
| window | first and last captured frame |
| list | a live list's commands from before the frames follow |
| lists done | every live list's were given |
| at | the next call (a kept command) was made after this many calls |
| frame | frame number, recorded draws and dispatches, host-run draws and dispatches of the run |
| end | the capture's last frame was presented |

The footer holds the address ranges to reserve and totals. A capture whose
footer is missing (the run died) is still read: the replayer then parses
it first and reserves after. Methods are named in the file, so a capture
from that older line replays on the fork as far as its methods still exist
(an unknown one is warned about once and left out); its frames lack the
waits the fork honours.

Sizes (measured on that older line): about 550 MB for three world frames of
7000 draws; the creation log a few to tens of MB (pipeline creations are
about 200 bytes each with their shader containers in the blob store,
shared). Snapshots add what the GPU-written textures hold, deflated: at
most the bytes of the run's host copies of textures the host renders to
or writes (the memory line's figure), less for cleared and flat ones.

## Where the hooks are

All behind `feature = "diagnostics"`:

- `object.rs`: the table pointer is swappable (`retable`);
- `device.rs`: `create` arms the capture;
- `resource.rs`, `descriptor.rs`: the memory of created objects, for the
  capture; `Memory::new` at a recorded address, for the replay;
- the read and write sites in the table above, one line each;
- `queue.rs`: `set_presented`, for the replay's frame numbers;
- `frame.rs`: `begun`, the replay's frame clock;
- `host.rs`: `take_frame_times` (the frame line's counters, taken),
  `gpu_progress` (the watchdog), `replay::submitted` after each submission;
- `pipeline.rs`, `pipeline/make.rs`: `host_made`, whether a worker made a
  pipeline; `stop_workers`, for the replay's end;
- `resource.rs`: `gpu_written`, the textures a snapshot reads back;
  `record.rs` `leave` takes the snapshot at the present before the frames;
- methods recorded are `pub(crate)` so the method table can name them.
