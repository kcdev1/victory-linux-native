# Ray tracing in this fork: what the title does and what has been built

Status, 2026-11-25: **nothing is lit by ray tracing yet.** Most of the
machinery translates and is unit-tested; it has not yet run end to end in the
game. Everything here is off by default.

## What the title does

The title's indirect light (probes, bounce, reflections) and the
shadows of its lamps and sun are ray traced. Without them, anything the sun
does not hit directly is black: interiors, the shadowed side of a face, rooms
lit only by lamps.

The title does not use a ray-tracing API:

- Traversal is ordinary compute-shader code: a per-thread stack in shared
  memory, and loads through raw 40-bit addresses of title memory.
- The static world's acceleration structures ship pre-built in the title's
  data, in the console GPU's native node format (64-byte nodes: box nodes with
  four children and 16-bit float bounds, 128-byte box nodes with 32-bit float
  bounds, triangle nodes, instance nodes). They are unpacked on the GPU.
- A set of builder programs (from the title's `XboxBvhBuilder.dll`, 52 compute
  programs) builds and refits the dynamic structures on the GPU every frame.
- Only the per-node test is hardware: the instructions
  `image_bvh64_intersect_ray` and `image_bvh_intersect_ray`. One call tests a
  ray against a box node's four children (returning the hit children, nearest
  first) or against a triangle node (returning the intersection's numerator,
  denominator and barycentric numerators).

So mapping this onto the host's own ray tracing (DXR) is not practical: the
layer would have to know the geometry behind structures the title never
describes to it, and the traversal loops live in 64 of the title's own
programs. This fork runs the title's builder and traversal as translated
shaders and emulates the one instruction.

## What this fork adds

1. **The builder programs translate** (49 of 52; all that the title creates in
   the scenes tested). They pass buffer addresses in a spilled parameter table
   rather than in descriptors. Added: the spilled user-data table, root
   unordered-access views (translator and host binding), byte and 16-bit buffer
   accesses, and several control-flow shapes.
2. **Title memory by raw address from shaders.** A directory with one entry per
   64 KiB of title address space leads a shader to the layer's host copy of
   that memory; loads, stores, atomic add/sub and float min/max go through it.
   Before a dispatch the host makes ready the memory its root views and root
   constants name.
3. **The ray test, emulated in DXIL.** Four slab tests and a sorting network
   for box nodes; a watertight ray/triangle test for triangle nodes; both forms
   of the instruction. A plain Rust reference lives in
   `crates/victory-shader/src/bvh.rs`; tests run the emitted DXIL on the GPU
   over 311 ray/node cases and compare with the reference bit for bit.
4. **The trace and shading programs translate** (59 of 64 trace programs, and
   the irradiance-cache shading program). This needed lane masks treated as
   plain numbers on some paths, and exact forms for programs written for
   64-lane waves running on a GPU with 32-lane waves.
5. **A safety rule on the host side.** The builder's stages run only while
   every builder pipeline the title has created has a host pipeline; otherwise
   none run (`VICTORY_BVH_BUILDER=1` asks for it; `VICTORY_BVH_QUARANTINE=1`
   also keeps the builder's stores out of title memory, for a first test). A
   partly working builder wrote garbage bounds into title memory and crashed
   the title.

## Optional miss fallback

`VICTORY_BVH_MISS=1` skips node reads and emits the empty child list for
box nodes and the miss result for triangles. The tracing shaders can then
take their own miss paths while the builder is off. The title also ships
a separate screen-probe fallback shader. Forced misses may restore some sky
and ambient light in dark areas and can let light leak through geometry.

## Ambient light while rays do not run

The screen probes' resolve (`CS_ScreenProbes_TemporalResolve_*`) writes
three 1280x720 `R32_UINT` images of R9G9B9E5 bits, each bound twice. Without
rays, they hold garbage. Which image is diffuse, specular or other light is
not established:

| Table 1 dwords | Lit texels (frame 1000) | Read by the lighting draws at |
| --- | --- | --- |
| 176, 184 | 43%, up to 4.9 | `s0+1008`, every variant |
| 152, 200 | 77%, up to 46.5 | `s0+456`, every variant, skin included |
| 160, 168 | 0.6%, up to 9.5 | `s0+400`, the wetness variants only (skin's too) |

The remote fork identified the image at dword 176 as the diffuse light from
its screenshots. Right after the resolve's dispatch,
`crates/victory-gpu/src/ambient.rs` clears that image to one constant
colour with `ClearUnorderedAccessViewUint`. The title's lighting then uses
it as its bounced light. The image at dword 152 is written again by two
later passes (shaders 71883e40620a567a and 6fad2980c2774c90, the second at
its dwords 40 and 48) before the lighting reads it.

- `VICTORY_AMBIENT=<level>` sets the level. The default is 0.6, and 0 gives no
  indirect light at all. The colour is the level times (1, 0.98, 0.94).
- `VICTORY_AMBIENT=off` keeps the title's own output.
- Nothing is cleared once the structure builder runs (`VICTORY_BVH_BUILDER=1`
  and all of its programs made), since the title's rays make the light then.
- Both direct and indirect dispatches are followed. Every capture so far
  shows the resolve as a direct `dispatch 160x180x1`.
- The light is the same everywhere and from every direction. The lighting
  pass also reads the bent-cone occlusion image, but whether it shades this
  light with it is not known.

For diagnosis, `VICTORY_AMBIENT_ALSO` clears more images. It takes entries
split by commas, each `[<shader hash>:]<dword>[=<level>]`:

- A bare dword is another image of the resolve, cleared right after it:
  `152`, `160`.
- With a shader hash as the frame listings print it (`[compute <hash>]`),
  the image at that dword of table 1 of that program is cleared after each
  of its dispatches. For example, `6fad2980c2774c90:40` clears the dword-152
  image again after the last pass that writes it.
- Without a level, an entry takes `VICTORY_AMBIENT`'s and does nothing while
  that is `off`. With a level it is cleared even then. For example,
  `VICTORY_AMBIENT=off VICTORY_AMBIENT_ALSO=152=0,6fad2980c2774c90:40=0`
  removes only the dword-152 image's light.

Each clear adds an `ambient light <level> (<bits>) into <texture> ... (s1+<dword>)`
line to the frame listings.

## Known gaps

- With `VICTORY_BVH_BUILDER=1` the builder still stays off in a real run: a few
  of its pipelines are refused by the host (they still ask for 64-lane waves on
  a 32-lane GPU) or do not translate.
- Five shadow-mask trace programs do not translate yet.
- An access to a title page that has no host copy is lost (a read gives zero, a
  store is dropped).
- Not publicly documented, and assumed: the instruction's rounding, the order
  of two boxes entered at the same distance, and the result for a ray exactly
  through an edge.
- Cost on the GPU is unmeasured.

## Where to look

- `crates/victory-shader/src/bvh.rs`: the reference for the node test.
- `crates/victory-shader/src/emit/lower.rs`: the lowering of the two
  instructions and of memory by address (`Lower::memory`).
- `crates/victory-shader/src/resource.rs`: address tracking for descriptors
  and raw addresses.
- `crates/victory-gpu/src/pipeline.rs`, `draw.rs`: the builder rule and the
  host side of root views and title memory.
