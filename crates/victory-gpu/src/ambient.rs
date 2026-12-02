//! A least amount of indirect light, while the title's ray-traced probes
//! have none.
//!
//! Grand Theft Auto VI's indirect light comes from screen probes and an
//! irradiance cache it fills by tracing rays, which do not run here (the
//! ray-tracing structure builder is off): the program that resolves the
//! probes into screen images (`CS_ScreenProbes_TemporalResolve_*`) makes
//! its light from inputs that rays never filled, and the lighting pass adds
//! it to every surface (`crate::resource::alias_of`: "the bounced light the
//! lighting pass adds"). Right after that program's dispatch, one of the
//! images it wrote is set to one constant colour here, as the remote fork's
//! `ambient.rs` does (belobug 06031237 and 4f45ab88): the title's lighting
//! then applies it with the surfaces' colours.
//!
//! The resolve writes three `R32_UINT` 1280x720 images of R9G9B9E5 bits,
//! each bound twice, which later passes read through `R9G9B9E5_SHAREDEXP`
//! views placed at their memory (`crate::texture::alias` keeps those up to
//! date). Which one is diffuse, specular or other light is not established:
//! - table 1, dword 176 (and 184, the same image): the one set by default
//!   (`LIGHT`), which the remote fork identified as the diffuse light from
//!   its screenshots. In a frame-1000 capture 43% of its texels held light,
//!   up to 4.9. The lighting draws read it at `s0+1008`, through one alias
//!   copy just before the first of them; nothing else reads it, and the
//!   next frame's resolve does not start from it.
//! - dwords 152 and 200: 77% of texels lit, up to 46.5. Passes after the
//!   resolve write it again (shaders 71883e40620a567a, then
//!   6fad2980c2774c90 at its dwords 40 and 48, after a blur that reads it),
//!   and every lighting draw, skin included, reads it at `s0+456`.
//! - dwords 160 and 168: 0.6% of texels lit, up to 9.5. Only the wetness
//!   variants of the lighting (skin's among them) read it, at `s0+400`.
//!
//! The image is set with `ClearUnorderedAccessViewUint`, so no shader of
//! ours is needed (on Linux the host has no HLSL compiler) and the cost is
//! one clear of 3.5 MiB a frame. Both direct and indirect dispatches are
//! followed (the resolve is a direct one in every capture so far).
//!
//! In a replay the image is found as in the run: the frames' resolve reads
//! table 1 at dword 176 as a view of a texture object (snap10, frame 1291:
//! "Uav s1+176: uav texture 1280x720 f42", as in the run's frame 1000
//! listing). The lists' commands from before the frames are left out
//! (`crate::replay::earlier_commands`): snap10 holds one resolve among
//! them, whose table 1 then no longer holds what it was recorded with (its
//! dword 176 was no texture view; that was the "not a texture view" line
//! of the first replays).
//!
//! `VICTORY_AMBIENT=<level>` sets the light (0.6 by default, as the remote
//! fork found balanced in its run a2; 0 for none at all); `off` keeps the
//! title's own output. The colour is the level times (1, 0.98, 0.94), the
//! fork's slightly warm white. Nothing is set once the structure builder
//! runs (`VICTORY_BVH_BUILDER=1` and all of its programs made): the title's
//! rays make the light then.
//!
//! `VICTORY_AMBIENT_ALSO` (for diagnosis, see [`parse_also`]) sets more
//! images, after the resolve or after another program, to find which of
//! the others carries the noise.
//!
//! Two more, off by default, need a pass of ours over the image (a clear
//! cannot do them): `ambient_cs` of `victory_shader::emit::ours`, emitted
//! as DXIL (no HLSL compiler on Linux), one thread a texel, its views
//! taken from a heap of ours by index ([`run_pass`]):
//! - `VICTORY_AMBIENT_REFLECT=<cap>[,<floor>]` ([`reflect`]): after the
//!   last pass of the title's reflections (`sr_denoising:CS_UpdateHistory`,
//!   6fad2980c2774c90, [`REFLECTED`]) the image it wrote at its table 1's
//!   dword 40 (the one of dwords 152 and 200 above, read by every
//!   lighting draw at `s0+456`) is held to `cap` times the ambient light's
//!   level, and raised to `floor` times that light where it holds less
//!   (belobug 44dcd437 and c3bd5612). Without rays those reflections are
//!   the sky's, unoccluded, on every glossy surface: the fork's runs ciel1
//!   and refl1 lost "a white glaze five to ten times brighter than the
//!   room" on floors and counters. Our candidate for the white and chrome
//!   patches on faces and eyes and part of the grey-blue haze. Glass and
//!   other see-through surfaces have reflections of their own
//!   ([`REFLECTED_ALPHA`], dword 136), held the same way unless
//!   `VICTORY_AMBIENT_REFLECT_ALPHA=0`. In Series S diner captures
//!   (facess, frame 1150) the half-size image of what the rays found
//!   (`sr_tracing:CS_RayBudgeting_Fill`'s) is grey-blue blotches of sky
//!   wherever a ray hit nothing on screen: the diner's haze, the blotchy
//!   placemat and the glare that hides the phone's screen (whose own
//!   image, 512x1024, holds the app as it should).
//! - `VICTORY_AMBIENT_SKY=on|<gain>,<least>[,<power>]` ([`sky`]): the
//!   ambient light follows the title's sky dome (belobug 705a2d09,
//!   e48eb83e, 4f62c2a5): the last dome `ps_sky_paraboloid_reflection`
//!   (a7cfe758751c20aa) drew into ([`SKY`], an R16G16B16A16_FLOAT target)
//!   is averaged at 8x8 points, and the light is `gain * mean^power +
//!   least` in the sky's hue half washed out (a dark sky's is bluish),
//!   instead of the constant; the reflections' cap follows it too. Until
//!   the dome is first drawn the constant stays.
//!
//! `VICTORY_AMBIENT_GI=1` (off by default, [`gi`]) makes the light after the
//! resolve a bounce estimate from the previous frame's lit colour instead of
//! the constant, in two passes of ours (`ambient_gi_gather_cs` and
//! `ambient_gi_apply_cs`, emitted as DXIL as `ambient_cs` is): the image of
//! that colour the title keeps for its next frame ([`BOUNCE`], a quarter of
//! the frame's size) is averaged in 16x9 regions of the screen, and each
//! texel of the light takes the regions around it, bilinear between their
//! centres. A region's light is the constant's times the square root of its
//! colour, over the median level of those roots (of the regions that saw
//! any light): a grey picture gives the constant exactly, a warm room a
//! warm light, and the typical region keeps the constant's level when a few
//! windows, lamps or a sky are far brighter (a mean would be pulled up by
//! them and dim the rest towards the floor); each channel is held to 0.5 to
//! 1.5 times the constant's, so regions brighter than the median get up to
//! half as much again and darker ones down to half (the frame's mean light
//! is not held to the constant's: a third of the screen at the cap puts it
//! up to a sixth above). The root is how the light is applied
//! once: the colour read was lit by the previous frame's estimate, and
//! without it a room's colour would multiply with itself frame after frame
//! (towards pure red in an orange room; the remote fork's rooms came out
//! 1.3 to 1.9 times too bright until its estimate stopped feeding on
//! itself); with it a room converges to one bounce of its own colour
//! (`victory_shader::emit::ours::gi_regions`). The title's lighting applies
//! its own occlusion to this light as it does to the constant's (its
//! lighting draws read `CS_ScreenSpaceBentConesCheckerboard`'s image, l48
//! frame 1291), so the passes apply none. Only dword 176's light is set
//! this way; the reflections and the see-through surfaces' are not
//! touched, and no depth is read (the fork's depth-plane lessons do not
//! arise; a colour that is not a float colour texture is refused). Until a
//! previous frame's colour is there (the first frame, or a replay's first
//! pass of its first frame), or when the one there is older than
//! [`STALE_FRAMES`] frames, the constant is set as without it, and a black
//! or cleared colour (a title's cut to black) gives the constant too. A cut
//! from one shot to another lights one frame with the old shot's colours,
//! held as above (the title's own screen-space pass reads the same image).
//! With `VICTORY_AMBIENT_SKY` too, the sky dome's light is set only while
//! there is no estimate.
//!
//! `VICTORY_AMBIENT_GI_FOLLOW=on|<gain>,<most>` (off by default, [`follow`];
//! needs `VICTORY_AMBIENT_GI`) lets the estimate's level follow the picture
//! too: the estimate above keeps every region within 0.5 to 1.5 times one
//! constant, which was chosen in a room, so the shade of a sunlit street is
//! 20 to 60 times darker than the sun where the real game's is a third to a
//! fifth of it (the diner's view of the shop front, 2026-12-01: the
//! `GET CASH NOW` banner and the signs under the canopy are drawn, their
//! colour is in the G-buffer, the sun's shadow on them is as in the real
//! game, and the only light they get is this one: 0.88 beside a wall the
//! sun lights to 16). With it each region's light is raised to `gain`
//! times the mean colour of the previous frame in the region and the eight
//! around it (what those surfaces bounce onto it), held to `most` times
//! the constant (0.5 and 8 with `on`), and is never less than the estimate
//! without it: `victory_shader::emit::ours::gi_regions_follow`, the gather
//! pass's second form. Every sunlit street's shade and every room beside a
//! bright window is its class; a dim room keeps the light it had. Counted
//! on a line every 5 s ([`follow_line`]). That the level too can be taken
//! from what the visible surfaces send out, bright regions lighting only
//! what is near them and nothing made darker, is ReVIctory's `ambient.rs`
//! (925ac0a); written afresh here. The history is taken to be in
//! the light's own units, as at the shop front; were the title to scale
//! its lit colour differently from scene to scene, the gain would move
//! with that.
//! shortcut: the same light everywhere, from every direction, with no
//! occlusion of its own (with `VICTORY_AMBIENT_GI`, per screen region, from
//! every direction); gone once rays run.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

use crate::host::{HostList, host};
use crate::object::This;

/// The programs it follows, by the start of their name (the shader
/// containers carry their program's name: `CS_..._Wrapped`).
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";

/// Where they write the indirect diffuse light: root parameter and dword
/// offset in its table (`Uav s1+176` in the frame listings).
pub(crate) const LIGHT: (u8, u32) = (1, 176);

/// The level when `VICTORY_AMBIENT` does not give one.
const DEFAULT: f32 = 0.6;

/// The program that writes the title's reflections for the last time in a
/// frame, by its name (`sr_denoising:CS_UpdateHistory_..._Wrapped`; the
/// blur before it is `CS_BilateralBlurAndUpdateHistory`), and where:
/// root parameter and dword offset in its table (R9G9B9E5 bits in an
/// `R32_UINT` image, as the light). The lighting draws read that image
/// next.
pub(crate) const REFLECTED: &[u8] = b"CS_UpdateHistory";
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

/// The same for the reflections of glass and other see-through surfaces,
/// a chain of their own (`sr_tracing:CS_DeferredFallbacksAlpha_SkyProbe`
/// and `CS_RayMiss` give its rays that hit nothing the sky; Series S
/// diner, runs facess and asoff1): its last pass
/// (`sr_denoising:CS_TemporalResolve1_Alpha_..._Wrapped`) writes them as
/// a 960x540 `R32_UINT` image of R9G9B9E5 bits at its table 1's dword 136
/// (and 152, the same image), which the see-through draws then read
/// through alias copies. Held as [`REFLECTED`]'s is, unless
/// `VICTORY_AMBIENT_REFLECT_ALPHA=0`.
pub(crate) const REFLECTED_ALPHA: &[u8] = b"CS_TemporalResolve1_Alpha";
pub(crate) const REFLECTIONS_ALPHA: (u8, u32) = (1, 136);

/// The program that draws the sky dome the title reflects, by its name: a
/// small image of the whole sky, in the light's own units.
pub(crate) const SKY: &[u8] = b"ps_sky_paraboloid_reflection";

/// Where in its table 1 shader container `bytes` writes reflections for
/// the last time in a frame, as a dword offset: [`REFLECTED`]'s and, while
/// `VICTORY_AMBIENT_REFLECT_ALPHA` is not `0`, [`REFLECTED_ALPHA`]'s;
/// `None` for any other program.
pub(crate) fn ends_reflections(bytes: &[u8]) -> Option<u32> {
    static ALPHA: OnceLock<bool> = OnceLock::new();
    let alpha = *ALPHA.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_REFLECT_ALPHA").is_none_or(|v| v != "0"));
    reflections_at(bytes, alpha)
}

/// [`ends_reflections`], with `alpha` whether the see-through surfaces'
/// chain is held too.
fn reflections_at(bytes: &[u8], alpha: bool) -> Option<u32> {
    let named = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    if named(REFLECTED) {
        Some(REFLECTIONS.1)
    } else if alpha && named(REFLECTED_ALPHA) {
        Some(REFLECTIONS_ALPHA.1)
    } else {
        None
    }
}

/// Whether shader container `bytes` is the program [`SKY`] names.
pub(crate) fn draws_sky(bytes: &[u8]) -> bool {
    bytes.windows(SKY.len()).any(|w| w == SKY)
}

/// `VICTORY_AMBIENT_REFLECT`'s value: the most a reflection holds and the
/// least, as parts of the light around (`<cap>[,<floor>]`, the floor 0
/// when left out); `None` for off (unset, empty, `off`, or a cap of 0),
/// `Err` for a value that is not that (to be logged).
fn parse_reflect(value: Option<&str>) -> Result<Option<(f32, f32)>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("off")) else {
        return Ok(None);
    };
    let part = |v: &str| v.trim().parse::<f32>().ok().filter(|p| p.is_finite() && *p >= 0.0);
    let (cap, floor) = match value.split_once(',') {
        Some((cap, floor)) => (part(cap), part(floor)),
        None => (part(value), Some(0.0)),
    };
    match (cap, floor) {
        (Some(cap), Some(_)) if cap == 0.0 => Ok(None),
        (Some(cap), Some(floor)) => Ok(Some((cap, floor))),
        _ => Err(value.to_owned()),
    }
}

/// The reflections' cap and floor, from `VICTORY_AMBIENT_REFLECT` once;
/// `None` if off (the default).
pub(crate) fn reflect() -> Option<(f32, f32)> {
    static SET: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_REFLECT").ok();
        let held = parse_reflect(set.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_AMBIENT_REFLECT is not <cap>[,<floor>]: off");
            None
        });
        if let Some((cap, floor)) = held {
            tracing::info!(cap, floor, "reflections held to the ambient light (VICTORY_AMBIENT_REFLECT)");
        }
        held
    })
}

/// The sky's gain, least level and power when `VICTORY_AMBIENT_SKY` is
/// `on` (or `1`): the fork's defaults, set by eye from hand-set levels
/// that looked right (0.07 at night, 0.3 at dusk, 1.4 at noon, runs lum1,
/// pr1, av1) against sky means of 0.001 at night and 0.65 at dawn.
const SKY_DEFAULT: [f32; 3] = [0.36, 0.05, 0.4];

/// `VICTORY_AMBIENT_SKY`'s value: `None` for off (unset, empty, `off`,
/// `0`), [`SKY_DEFAULT`] for `on` or `1`, else `<gain>,<least>[,<power>]`
/// (the power the default's when left out); `Err` for anything else.
fn parse_sky(value: Option<&str>) -> Result<Option<[f32; 3]>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if value.eq_ignore_ascii_case("off") || value == "0" {
        return Ok(None);
    }
    if value.eq_ignore_ascii_case("on") || value == "1" {
        return Ok(Some(SKY_DEFAULT));
    }
    let numbers: Vec<Option<f32>> = value
        .split(',')
        .map(|v| v.trim().parse::<f32>().ok().filter(|n| n.is_finite() && *n >= 0.0))
        .collect();
    match numbers[..] {
        [Some(gain), Some(least)] => Ok(Some([gain, least, SKY_DEFAULT[2]])),
        [Some(gain), Some(least), Some(power)] => Ok(Some([gain, least, power])),
        _ => Err(value.to_owned()),
    }
}

/// The sky's gain, least level and power, from `VICTORY_AMBIENT_SKY` once;
/// `None` if the light keeps the constant (the default).
pub(crate) fn sky() -> Option<[f32; 3]> {
    static SET: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_SKY").ok();
        let follow = parse_sky(set.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_AMBIENT_SKY is not on, off or <gain>,<least>[,<power>]: off");
            None
        });
        if let Some([gain, least, power]) = follow {
            tracing::info!(gain, least, power, "the ambient light follows the sky dome (VICTORY_AMBIENT_SKY)");
        }
        follow
    })
}

/// The sky dome [`SKY`] last drew into: the host copy, held (the title's
/// object may go at any time). The program draws twice a frame, on two
/// lists recorded at once: the dome (128x128, R16G16B16A16_FLOAT) and
/// another image of the sky (R11G11B10); only the dome is taken (following
/// both made the light jump threefold from frame to frame, the fork's run
/// don1).
static SKY_IMAGE: std::sync::Mutex<Option<std::sync::Arc<crate::resource::HostTexture>>> =
    std::sync::Mutex::new(None);

/// A draw of [`SKY`] into `target` (its first render target) is about to
/// be recorded: the dome the light follows from now on, if it is one.
pub(crate) fn sky_drawn(target: This) {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT;
    let Some(copy) = crate::resource::host_copy(target) else {
        return;
    };
    // SAFETY: a live resource.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Format != DXGI_FORMAT_R16G16B16A16_FLOAT || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return;
    }
    let mut held = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner());
    if !held.as_ref().is_some_and(|h| std::sync::Arc::ptr_eq(h, &copy)) {
        if held.is_none() {
            tracing::info!(width = d.Width, height = d.Height, "the sky dome the ambient light follows (first drawn)");
        }
        *held = Some(copy);
    }
}

/// The sky dome to follow now, if the light follows it and it was drawn.
fn sky_image() -> Option<(std::sync::Arc<crate::resource::HostTexture>, [f32; 3])> {
    let follow = sky()?;
    let image = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    Some((image, follow))
}

/// The light's colour at level 1.
const TINT: [f32; 3] = [1.0, 0.98, 0.94];

/// Whether shader container `bytes` is one of the programs [`PROGRAM`]
/// names.
pub(crate) fn resolves_light(bytes: &[u8]) -> bool {
    bytes.windows(PROGRAM.len()).any(|w| w == PROGRAM)
}

/// What the view found at the light's dword is, in a word, for the log
/// line when it is not a texture the image can be set in (a placed one is
/// a texture only once the texture for its memory is made).
pub(crate) fn kind_of(view: Option<&crate::descriptor::View>) -> &'static str {
    use crate::descriptor::View;
    match view {
        None => "none",
        Some(View::Unordered(0, ..)) => "null unordered",
        Some(View::Unordered(..)) => "unordered",
        Some(View::Placed(true, ..)) => "placed unordered without a texture",
        Some(View::Placed(false, ..)) => "placed shader resource",
        Some(View::Shader(..)) => "shader resource",
        Some(View::Constant(..)) => "constant buffer",
        Some(View::Sampler(_) | View::ConsoleSampler(_)) => "sampler",
    }
}

/// The level `VICTORY_AMBIENT`'s value asks for: `None` for `off` (the
/// title's own output), else a level of 0 or more; the default when unset,
/// empty or not a level (`Err` then carries the value, to be logged).
fn parse(value: Option<&str>) -> Result<Option<f32>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(Some(DEFAULT));
    };
    if value.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    match value.parse::<f32>() {
        Ok(level) if level.is_finite() && level >= 0.0 => Ok(Some(level)),
        _ => Err(value.to_owned()),
    }
}

/// The level, from `VICTORY_AMBIENT` once; `None` if off.
pub(crate) fn level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT").ok();
        let level = parse(set.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, default = DEFAULT, "VICTORY_AMBIENT is not a level or off: the default");
            Some(DEFAULT)
        });
        match level {
            Some(level) => tracing::info!(level, "ambient light after the screen probes' resolve (VICTORY_AMBIENT)"),
            None => tracing::info!("ambient light off: the screen probes' resolve keeps its output"),
        }
        level
    })
}

/// One more image to set, for diagnosis (`VICTORY_AMBIENT_ALSO`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Also {
    /// After which program: its shader's hash as the frame listings print
    /// it (`[compute <hash>]`); `None` for the resolve.
    program: Option<String>,
    /// The dword offset of its unordered access view in table 1.
    offset: u32,
    /// The level; `None` for the one `VICTORY_AMBIENT` gives.
    level: Option<f32>,
}

/// `VICTORY_AMBIENT_ALSO`'s value: entries split by commas, each
/// `[<shader hash>:]<dword>[=<level>]`. A bare dword is another image of
/// the resolve (`152` or `160`), set right after it as dword 176 is; with
/// a hash, the image at that dword of table 1 of that program, after each
/// of its dispatches (`6fad2980c2774c90:40` sets dword 152's image again
/// after the pass that writes it last). Without a level an entry takes
/// `VICTORY_AMBIENT`'s, and does nothing while that is `off`; with one it
/// is set even then (`VICTORY_AMBIENT=off VICTORY_AMBIENT_ALSO=152=0` sets
/// only dword 152's image, to no light; dword 176 keeps `VICTORY_AMBIENT`'s
/// level unless that is `off`). The entries it read, and those it did not
/// (to be logged).
pub(crate) fn parse_also(value: &str) -> (Vec<Also>, Vec<String>) {
    let mut good = Vec::new();
    let mut bad = Vec::new();
    for entry in value.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let (target, level) = match entry.split_once('=') {
            Some((target, level)) => match level.trim().parse::<f32>() {
                Ok(level) if level.is_finite() && level >= 0.0 => (target.trim(), Some(level)),
                _ => {
                    bad.push(entry.to_owned());
                    continue;
                }
            },
            None => (entry, None),
        };
        let (program, offset) = match target.split_once(':') {
            Some((hash, offset)) => {
                let hash = hash.trim().to_ascii_lowercase();
                if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                    bad.push(entry.to_owned());
                    continue;
                }
                (Some(hash), offset.trim())
            }
            None => (None, target),
        };
        match offset.parse::<u32>() {
            Ok(offset) => good.push(Also { program, offset, level }),
            Err(_) => bad.push(entry.to_owned()),
        }
    }
    (good, bad)
}

/// The entries of `VICTORY_AMBIENT_ALSO`, read once.
fn also() -> &'static [Also] {
    static ALSO: OnceLock<Vec<Also>> = OnceLock::new();
    ALSO.get_or_init(|| {
        let Ok(value) = std::env::var("VICTORY_AMBIENT_ALSO") else {
            return Vec::new();
        };
        let (good, bad) = parse_also(&value);
        if !bad.is_empty() {
            tracing::warn!(?bad, "VICTORY_AMBIENT_ALSO: entries that are not [<shader hash>:]<dword>[=<level>], left out");
        }
        if !good.is_empty() {
            tracing::info!(?good, "ambient light: more images set (VICTORY_AMBIENT_ALSO)");
        }
        good
    })
}

/// Whether `VICTORY_AMBIENT_ALSO` names programs other than the resolve,
/// whose dispatches must then be looked at too.
pub(crate) fn follows_others() -> bool {
    static OTHERS: OnceLock<bool> = OnceLock::new();
    *OTHERS.get_or_init(|| also().iter().any(|a| a.program.is_some()))
}

/// The images to set after a dispatch of the program whose shader has
/// `hash` (`resolve`: the one [`PROGRAM`] names), as dword offsets in its
/// table 1 and levels.
pub(crate) fn targets(resolve: bool, hash: &str) -> Vec<(u32, f32)> {
    pick(resolve, hash, level(), also())
}

/// [`targets`], with `main` the level of `VICTORY_AMBIENT` and `also` the
/// entries of `VICTORY_AMBIENT_ALSO`.
fn pick(resolve: bool, hash: &str, main: Option<f32>, also: &[Also]) -> Vec<(u32, f32)> {
    let mut targets = Vec::new();
    if resolve && let Some(level) = main {
        targets.push((LIGHT.1, level));
    }
    for a in also {
        let ours = match &a.program {
            None => resolve,
            Some(program) => program == hash,
        };
        if let (true, Some(level)) = (ours, a.level.or(main))
            && !targets.iter().any(|&(offset, _)| offset == a.offset)
        {
            targets.push((a.offset, level));
        }
    }
    targets
}

/// The level (Rec. 709) of the constant light, by which `crate::air_cap`
/// measures its caps: `VICTORY_AMBIENT`'s level times the tint, or the
/// default's where that is `off` or 0 (a cap of no light would black the
/// volumes out).
pub(crate) fn constant_level() -> f32 {
    level_of(level())
}

/// [`constant_level`] for `level` as [`level`] gives it.
fn level_of(level: Option<f32>) -> f32 {
    let level = level.filter(|l| *l > 0.0).unwrap_or(DEFAULT);
    TINT.iter().zip(victory_shader::emit::ours::AMBIENT_LUMA).map(|(t, w)| t * level * w).sum()
}

/// The largest value R9G9B9E5 holds: 511/512 * 2^16.
const SHARED_MAX: f32 = 65408.0;

/// `rgb` as R9G9B9E5_SHAREDEXP bits (red in bits 0-8, green 9-17, blue
/// 18-26, the exponent in 27-31; a channel is its 9 bits times
/// 2^(exponent - 24)), rounded to nearest as D3D's conversion rules (and
/// `EXT_texture_shared_exponent`) do. Negative values and NaN become 0;
/// values past the largest are the largest.
pub(crate) fn r9g9b9e5(rgb: [f32; 3]) -> u32 {
    let c = rgb.map(|v| if v > 0.0 { v.min(SHARED_MAX) } else { 0.0 });
    let most = c[0].max(c[1]).max(c[2]);
    // floor(log2(most)), at least -16 (the bias plus one): from the bits, exact.
    let floor_log2 = if most < f32::powi(2.0, -16) {
        -16
    } else {
        ((most.to_bits() >> 23) & 0xff) as i32 - 127
    };
    let mut exponent = floor_log2 + 16;
    let scale = |e: i32| f32::powi(2.0, 24 - e);
    if (most * scale(exponent) + 0.5).floor() >= 512.0 {
        exponent += 1;
    }
    let m = c.map(|v| ((v * scale(exponent) + 0.5).floor() as u32).min(511));
    m[0] | m[1] << 9 | m[2] << 18 | (exponent as u32) << 27
}

/// The colour R9G9B9E5 bits hold.
#[cfg(test)]
fn from_r9g9b9e5(bits: u32) -> [f32; 3] {
    let scale = f32::powi(2.0, (bits >> 27) as i32 - 24);
    [0, 9, 18].map(|shift| ((bits >> shift) & 511) as f32 * scale)
}

/// The bits the image is set to at `level`.
fn bits(level: f32) -> u32 {
    r9g9b9e5(TINT.map(|t| t * level))
}

/// Views, used in turn: more than the clears of every list in flight.
const SLOTS: u32 = 1024;

/// Our views of the images: one heap shaders see (the clear's GPU handle
/// must be in the list's current heap) and one only the CPU does (its CPU
/// handle must not be in a heap shaders see).
struct Views {
    shown: ID3D12DescriptorHeap,
    hidden: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Views {}
// SAFETY: as above.
unsafe impl Sync for Views {}

fn views(device: &ID3D12Device) -> windows::core::Result<Views> {
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let heap = |flags| D3D12_DESCRIPTOR_HEAP_DESC {
        Type: kind,
        NumDescriptors: SLOTS,
        Flags: flags,
        NodeMask: 0,
    };
    // SAFETY: plain creations.
    unsafe {
        Ok(Views {
            shown: device.CreateDescriptorHeap(&heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE))?,
            hidden: device.CreateDescriptorHeap(&heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE))?,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource (all of them).
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Images set so far.
static SET: AtomicU64 = AtomicU64::new(0);

/// Sets `light`, the image a program just wrote at `offset` of its table
/// 1, to the light of `level`, in `list`, after the program's dispatch.
/// Whether it recorded anything: the list's descriptor heap is then ours,
/// and the caller must set the title's again before its next draw or
/// dispatch.
pub(crate) fn fill(list: &HostList, light: This, offset: u32, level: f32) -> bool {
    let Some(host) = host() else {
        return false;
    };
    let Some(texture) = crate::resource::host_resource(light) else {
        return false;
    };
    static VIEWS: OnceLock<Option<Views>> = OnceLock::new();
    let Some(views) = VIEWS
        .get_or_init(|| {
            views(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient light: no descriptor heaps"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    // One level and one layer: the view below covers no more.
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Format != DXGI_FORMAT_R32_UINT
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || d.DepthOrArraySize != 1
        || d.MipLevels != 1
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                offset,
                dimension = d.Dimension.0,
                format = d.Format.0,
                flags = d.Flags.0,
                layers = d.DepthOrArraySize,
                levels = d.MipLevels,
                "no ambient light: the image is not a one-level R32_UINT 2D texture shaders write (logged once)"
            );
        });
        return false;
    }
    let value = bits(level);
    if SET.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            level,
            bits = format_args!("{value:#010x}"),
            width = d.Width,
            height = d.Height,
            "ambient light: the screen probes' resolve output set"
        );
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "ambient light {level} ({value:#010x}) into {:#x} {}x{} f{} (s1+{offset})",
            light as usize, d.Width, d.Height, d.Format.0
        )
    });
    list.keep(texture);
    // The clear wants the image in the unordered-access state, which the
    // resolve left it in.
    const UNORDERED_ACCESS: u32 = 0x8;
    crate::list::ensure_state(list, light, UNORDERED_ACCESS);
    let slot = views.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    let offset = slot * views.step;
    let l = &list.list;
    // The resolve's writes, before ours.
    uav_barrier(l);
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state; views in a slot of our heaps that no list in
    // flight still reads (more slots than clears in flight); the heaps live
    // as long as the process.
    unsafe {
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let shown_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: views.shown.GetCPUDescriptorHandleForHeapStart().ptr + offset as usize,
        };
        let hidden_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: views.hidden.GetCPUDescriptorHandleForHeapStart().ptr + offset as usize,
        };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: views.shown.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(offset),
        };
        for at in [shown_cpu, hidden_cpu] {
            host.device
                .CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), at);
        }
        l.SetDescriptorHeaps(&[Some(views.shown.clone())]);
        l.ClearUnorderedAccessViewUint(gpu, hidden_cpu, texture, &[value, 0, 0, 0], &[]);
    }
    // Ours, before whatever reads or writes the image next.
    uav_barrier(l);
    true
}

/// The ambient pass (`victory_shader::emit::ours::ambient_cs`) on the
/// host: its root signature (the root constants, views from the heap by
/// index), its four forms, made when first needed, and a heap of views
/// used in turn (two a pass: the light image's and the sky dome's).
struct Pass {
    root: ID3D12RootSignature,
    /// By `2 * sky + hold`.
    forms: [OnceLock<Option<ID3D12PipelineState>>; 4],
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The pass's root signature: its constants at `b0` of the emitter's user
/// data space; the views come from the heap by the indices they give.
#[cfg(not(windows))]
fn pass_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                Num32BitValues: victory_shader::emit::ours::AMBIENT_DWORDS,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    crate::host::own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, "ambient pass")
}

/// Windows: not made (its HLSL is in the emitter's comment; the switches
/// that need it then do nothing).
#[cfg(windows)]
fn pass_root(_: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOTIMPL))
}

fn make_pass(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let root = pass_root(device)?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain creations.
    unsafe {
        Ok(Pass {
            root,
            forms: Default::default(),
            views: device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: SLOTS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

impl Pass {
    /// The form that follows the sky (`sky`) and holds what the image has
    /// (`hold`), else sets it; `None` if the host refuses it (logged).
    fn form(&self, device: &ID3D12Device, sky: bool, hold: bool) -> Option<&ID3D12PipelineState> {
        self.forms[usize::from(sky) * 2 + usize::from(hold)]
            .get_or_init(|| {
                let code = victory_shader::emit::ours::ambient_cs(sky, hold);
                // SAFETY: the description points at live data and never
                // releases its pointer.
                unsafe {
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(sky, hold, error = %e, "the ambient pass is not made"))
                .ok()
            })
            .as_ref()
    }
}

/// Passes recorded so far.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// Runs the ambient pass on `light` (an image a program just wrote, R9G9B9E5
/// bits in a one-level `R32_UINT` 2D texture) in `list`, after the
/// program's dispatch: with `held` (cap, floor) the image is held to those
/// parts of the light around, else set to it; the light around is that
/// of `level` (times the tint), or the sky dome's with `sky`. Whether it
/// recorded anything: the list's descriptor heap, compute root signature
/// and pipeline are then ours, and the caller sets the title's again.
fn run_pass(
    list: &HostList,
    light: This,
    level: f32,
    sky: Option<(std::sync::Arc<crate::resource::HostTexture>, [f32; 3])>,
    held: Option<(f32, f32)>,
) -> bool {
    let Some(host) = host() else {
        return false;
    };
    let Some(texture) = crate::resource::host_resource(light) else {
        return false;
    };
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS
        .get_or_init(|| {
            make_pass(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient pass (VICTORY_AMBIENT_REFLECT, VICTORY_AMBIENT_SKY)"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Format != DXGI_FORMAT_R32_UINT
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || d.DepthOrArraySize != 1
        || d.MipLevels != 1
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                held = held.is_some(),
                dimension = d.Dimension.0,
                format = d.Format.0,
                flags = d.Flags.0,
                "no ambient pass: the image is not a one-level R32_UINT 2D texture shaders write (logged once)"
            );
        });
        return false;
    }
    let Some(pso) = pass.form(&host.device, sky.is_some(), held.is_some()) else {
        return false;
    };
    let width = d.Width as u32;
    if PASSES.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(level, sky = sky.is_some(), ?held, width, height = d.Height, "ambient pass: first");
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "ambient pass level {level} sky {} held {held:?} into {:#x} {width}x{}",
            sky.is_some(),
            light as usize,
            d.Height
        )
    });
    list.keep(texture);
    const UNORDERED_ACCESS: u32 = 0x8;
    crate::list::ensure_state(list, light, UNORDERED_ACCESS);
    if let Some((image, _)) = &sky {
        list.keep(&image.texture);
        const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
        list.settle(image, NON_PIXEL_SHADER_RESOURCE);
    }
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS * 2;
    let [r, g, b] = TINT.map(|t| (t * level).to_bits());
    let (held_part, floor_part) = held.unwrap_or((0.0, 0.0));
    let [gain, least, power] = sky.as_ref().map_or([0.0; 3], |(_, f)| *f).map(f32::to_bits);
    let (sky_w, sky_h) = sky.as_ref().map_or((0, 0), |(image, _)| {
        // SAFETY: a live resource.
        let d = unsafe { image.texture.GetDesc() };
        (d.Width as u32, d.Height)
    });
    let constants: [u32; victory_shader::emit::ours::AMBIENT_DWORDS as usize] = [
        slot,
        slot + 1,
        width,
        d.Height,
        r,
        g,
        b,
        held_part.to_bits(),
        gain,
        least,
        power,
        floor_part.to_bits(),
        sky_w,
        sky_h,
        0,
        0,
    ];
    let l = &list.list;
    // The program's writes, before ours.
    uav_barrier(l);
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state; the sky's copy kept and in a shader-read
    // state; views in a slot of our heap that no list in flight still
    // reads (more slots than passes in flight); the heap, the root
    // signature and the pipelines live as long as the process.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart().ptr;
        let at = |n: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu + (n * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), at(slot));
        if let Some((image, _)) = &sky {
            // SAFETY: a live resource.
            let format = image.texture.GetDesc().Format;
            let around = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            host.device
                .CreateShaderResourceView(&image.texture, Some(&around), at(slot + 1));
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        let group = victory_shader::emit::ours::AMBIENT_GROUP;
        let groups = [width.div_ceil(group), d.Height.div_ceil(group), 1];
        if crate::launches::ours_sent(groups, "ambient pass") {
            l.Dispatch(groups[0], groups[1], groups[2]);
        }
    }
    // Ours, before whatever reads or writes the image next.
    uav_barrier(l);
    true
}

/// The program whose output the bounce estimate (`VICTORY_AMBIENT_GI`)
/// reads, by its name (`Bloom:CS_BloomDownsampleKarisTAAHistory_..._Wrapped`),
/// and where it writes it: root parameter and dword offset in its table
/// (`Uav s1+24`). Late in each frame it makes a quarter-size image of the
/// frame's lit colour (R11G11B10_FLOAT, 320x180 for a 1280x720 frame; a
/// Series S 960x540 frame's would be 240x135, not seen in a listing yet)
/// from the half-size one `CS_BloomDownsampleKarisWithOpticalMask` made of
/// the lit HDR image (frame 1291 of the ebvh-on replay: ops 15622-15623,
/// near the frame's end). The title keeps it: early in the next frame,
/// before the screen probes' resolve, `sr_tracing:CS_ResolveScreenSpace`
/// reads it at its table 1's dword 72 (op 14156; in l48, the image
/// 0x5625c3008690 the picture plan calls the N-1 colour). It is the only
/// lit colour of the previous frame left at the resolve: the full-size HDR
/// image is written again by `CS_ResolveScreenSpace` (its `Uav s1+160`)
/// before it, and the resolve reads no lit colour of its own.
pub(crate) const BOUNCE: &[u8] = b"CS_BloomDownsampleKarisTAAHistory";
pub(crate) const BOUNCE_AT: (u8, u32) = (1, 24);

/// `VICTORY_AMBIENT_GI`'s value: on for `1` or `on`, off for unset, empty,
/// `0` or `off`; `Err` for anything else (to be logged; off then).
fn parse_gi(value: Option<&str>) -> Result<bool, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(false);
    };
    if value == "1" || value.eq_ignore_ascii_case("on") {
        Ok(true)
    } else if value == "0" || value.eq_ignore_ascii_case("off") {
        Ok(false)
    } else {
        Err(value.to_owned())
    }
}

/// Whether the light after the resolve is the bounce estimate
/// (`VICTORY_AMBIENT_GI=1`, off by default), read once.
pub(crate) fn gi() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_gi(std::env::var("VICTORY_AMBIENT_GI").ok().as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_AMBIENT_GI is not 1, on, 0 or off: off");
            false
        });
        if on {
            tracing::info!("ambient light: the bounce estimate from the previous frame's colour (VICTORY_AMBIENT_GI)");
        }
        on
    })
}

/// The gain and the most (times the constant light) when
/// `VICTORY_AMBIENT_GI_FOLLOW` is `on`: half of what the surfaces near a
/// region sent out, up to 8 times the constant (4.8 at the default level:
/// under a third of a wall the sun lights to 16).
const FOLLOW_DEFAULT: (f32, f32) = (0.5, 8.0);

/// `VICTORY_AMBIENT_GI_FOLLOW`'s value: `None` for off (unset, empty, `0`
/// or `off`), the defaults for `1` or `on`, else `<gain>,<most>`: both
/// finite and above 0, the most at least the estimate's own cap; `Err` for
/// anything else (to be logged; off then).
fn parse_follow(value: Option<&str>) -> Result<Option<(f32, f32)>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if value == "0" || value.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    if value == "1" || value.eq_ignore_ascii_case("on") {
        return Ok(Some(FOLLOW_DEFAULT));
    }
    let number = |part: &str| part.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match value.split_once(',').map(|(gain, most)| (number(gain), number(most))) {
        Some((Some(gain), Some(most))) if most >= victory_shader::emit::ours::GI_CAP => Ok(Some((gain, most))),
        _ => Err(value.to_owned()),
    }
}

/// With the bounce estimate on: the gain and the most of the light that
/// follows the picture (`VICTORY_AMBIENT_GI_FOLLOW`, off by default), read
/// once; `None` if off, and without `VICTORY_AMBIENT_GI` (said once).
pub(crate) fn follow() -> Option<(f32, f32)> {
    static FOLLOW: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    *FOLLOW.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_GI_FOLLOW").ok();
        let asked = parse_follow(set.as_deref()).unwrap_or_else(|bad| {
            tracing::warn!(value = %bad, "VICTORY_AMBIENT_GI_FOLLOW is not on, off or <gain>,<most> (the most 1.5 or more): off");
            None
        });
        let (gain, most) = asked?;
        if !gi() {
            tracing::warn!("VICTORY_AMBIENT_GI_FOLLOW needs the bounce estimate (VICTORY_AMBIENT_GI=1): off");
            return None;
        }
        tracing::info!(
            gain,
            most,
            "ambient bounce: each region's light is raised to the gain times the previous frame's colour near it, held \
             to the most times the constant light (VICTORY_AMBIENT_GI_FOLLOW)"
        );
        Some((gain, most))
    })
}

/// Estimates recorded with the follow form of the gather: since the last
/// line, and since the start; and those the rule was asked for but the
/// plain gather ran (the follow pass was not made).
static FOLLOWED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The follow rule's line, every 5 s while the switch is set (`None`
/// else): that its pass ran, and how often.
pub(crate) fn follow_line() -> Option<String> {
    let (gain, most) = follow()?;
    let window = FOLLOWED[0].swap(0, Ordering::Relaxed);
    Some(follow_text(gain, most, [window, FOLLOWED[1].load(Ordering::Relaxed), FOLLOWED[2].load(Ordering::Relaxed)]))
}

/// [`follow_line`]'s text from the counters.
fn follow_text(gain: f32, most: f32, counts: [u64; 3]) -> String {
    format!(
        "ambient bounce follows the picture (VICTORY_AMBIENT_GI_FOLLOW={gain},{most}): estimates raised to the light \
         near each region in 5 s {}, since the start {}; estimates without it, its pass not made, {}",
        counts[0], counts[1], counts[2]
    )
}

/// Whether shader container `bytes` is the program [`BOUNCE`] names, while
/// the bounce estimate is on (else never: no name is looked for).
pub(crate) fn keeps_bounce(bytes: &[u8]) -> bool {
    gi() && bytes.windows(BOUNCE.len()).any(|w| w == BOUNCE)
}

/// The image [`BOUNCE`] last wrote: the host copy, held (the title's object
/// may go at any time), and the frame it was written in.
static HISTORY: std::sync::Mutex<Option<(std::sync::Arc<crate::resource::HostTexture>, u64)>> =
    std::sync::Mutex::new(None);

/// Frames after which the image is too old to stand for the previous
/// frame's colour (the bloom stopped): the constant light then.
const STALE_FRAMES: u64 = 4;

/// Why a resolve kept the constant light with the estimate on, by
/// [`GREY`]'s counter.
const GREY_WHY: [&str; 4] = [
    "no colour of a previous frame yet",
    "the previous frame's colour is older than 4 frames",
    "the previous frame's colour is no float colour texture",
    "the estimate's passes are not made",
];

/// Resolves that kept the constant light with the estimate on, by
/// [`GREY_WHY`].
static GREY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Estimates recorded so far.
static BOUNCED: AtomicU64 = AtomicU64::new(0);

/// A dispatch of [`BOUNCE`] wrote `image` (its UAV at [`BOUNCE_AT`]): the
/// colour the next frames' estimates read.
pub(crate) fn bounce_kept(image: This) {
    let Some(copy) = crate::resource::host_copy(image) else {
        return;
    };
    let frame = crate::frame::current();
    let mut held = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    match held.as_mut() {
        Some((h, at)) if std::sync::Arc::ptr_eq(h, &copy) => *at = frame,
        _ => {
            // SAFETY: a live resource.
            let d = unsafe { copy.texture.GetDesc() };
            tracing::info!(
                width = d.Width,
                height = d.Height,
                format = d.Format.0,
                frame,
                "ambient bounce: the previous frame's colour it reads (a new image)"
            );
            *held = Some((copy, frame));
        }
    }
}

/// Whether `format` is a colour of floats the estimate can read through a
/// float view of its own format (a depth or stencil plane, or a typeless
/// format, never is: the remote fork's floors came out flat from a
/// stencil plane read as depth).
fn bounce_format(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    [DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT].contains(&format)
}

/// The previous frame's colour to read now, or why there is none (an index
/// of [`GREY_WHY`]).
fn history(now: u64) -> Result<std::sync::Arc<crate::resource::HostTexture>, usize> {
    let held = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    let (image, at) = held.as_ref().ok_or(0usize)?;
    if !fresh(*at, now) {
        return Err(1);
    }
    // SAFETY: a live resource.
    let d = unsafe { image.texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !bounce_format(d.Format) || d.Width == 0 || d.Height == 0 {
        return Err(2);
    }
    Ok(image.clone())
}

/// Whether a colour written in frame `at` still stands for the previous
/// frame's in frame `now` (lists of a frame may be recorded a frame or two
/// apart from its count).
fn fresh(at: u64, now: u64) -> bool {
    now.saturating_sub(at) <= STALE_FRAMES
}

/// A resolve kept the constant light with the estimate on, for `why` (an
/// index of [`GREY_WHY`]): counted, the first of each reason logged.
fn grey(why: usize) {
    if GREY[why].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(why = GREY_WHY[why], "ambient bounce: the constant light this time (first)");
    }
    bounce_line();
}

/// The counts line: at the 1st, 2nd, 4th, 8th... resolve with the estimate
/// on, then every 1,024th (the check reads it).
fn bounce_line() {
    let grey: [u64; 4] = std::array::from_fn(|n| GREY[n].load(Ordering::Relaxed));
    let passes = BOUNCED.load(Ordering::Relaxed);
    let all = passes + grey.iter().sum::<u64>();
    if all.is_power_of_two() || all.is_multiple_of(1024) {
        tracing::info!(
            passes,
            no_colour_yet = grey[0],
            stale = grey[1],
            not_float = grey[2],
            not_made = grey[3],
            "ambient bounce: resolves with the estimate, and with the constant light (VICTORY_AMBIENT_GI)"
        );
    }
}

/// Region slots in use in turn: more than the estimates of every list in
/// flight.
const GI_SLOTS: u32 = 64;

/// The bounce estimate's passes on the host
/// (`victory_shader::emit::ours::ambient_gi_gather_cs`, `_apply_cs`): their
/// root signature, pipelines (made when first needed), a heap of views
/// used in turn (two an estimate: the colour's and the light image's) and
/// the buffer of region colours, one slot of [`GI_SLOTS`] an estimate.
struct Gi {
    root: ID3D12RootSignature,
    gather: OnceLock<Option<ID3D12PipelineState>>,
    /// The gather with `VICTORY_AMBIENT_GI_FOLLOW`.
    gather_follow: OnceLock<Option<ID3D12PipelineState>>,
    apply: OnceLock<Option<ID3D12PipelineState>>,
    views: ID3D12DescriptorHeap,
    regions: ID3D12Resource,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Gi {}
// SAFETY: as above.
unsafe impl Sync for Gi {}

/// The bytes of a slot of the region buffer.
const REGION_SLOT: u64 = (victory_shader::emit::ours::GI_CELLS[0] * victory_shader::emit::ours::GI_CELLS[1]) as u64
    * victory_shader::emit::ours::GI_REGION_BYTES as u64;

/// The passes' root signature: their constants at `b0` of the emitter's
/// user data space, the region buffer as a root UAV at its register; the
/// images come from the heap by the indices the constants give.
#[cfg(not(windows))]
fn gi_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    use victory_shader::emit::{ROOT_CBV_SPACE, USER_DATA_SPACE, ours};
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: ours::GI_DWORDS,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: ours::GI_REGIONS.into(),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    crate::host::own_root(device, &params, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, "ambient bounce")
}

/// Windows: not made (`VICTORY_AMBIENT_GI` then keeps the constant).
#[cfg(windows)]
fn gi_root(_: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_NOTIMPL))
}

fn make_gi(host: &crate::host::Host) -> windows::core::Result<Gi> {
    let device = &host.device;
    let root = gi_root(device)?;
    let regions = host
        .uav_buffer(REGION_SLOT * u64::from(GI_SLOTS))
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain creations.
    unsafe {
        Ok(Gi {
            root,
            gather: OnceLock::new(),
            gather_follow: OnceLock::new(),
            apply: OnceLock::new(),
            views: device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: GI_SLOTS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?,
            regions,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

impl Gi {
    /// The gather pass (`apply` false) or the apply pass; `None` if the
    /// host refuses it (logged).
    fn pipeline(&self, device: &ID3D12Device, apply: bool) -> Option<&ID3D12PipelineState> {
        let cell = if apply { &self.apply } else { &self.gather };
        let code = if apply {
            victory_shader::emit::ours::ambient_gi_apply_cs
        } else {
            victory_shader::emit::ours::ambient_gi_gather_cs
        };
        self.made(device, cell, code, Some(apply))
    }

    /// The gather pass of `VICTORY_AMBIENT_GI_FOLLOW`; `None` if the host
    /// refuses it (logged): the plain gather runs then.
    fn follow_pipeline(&self, device: &ID3D12Device) -> Option<&ID3D12PipelineState> {
        self.made(device, &self.gather_follow, victory_shader::emit::ours::ambient_gi_gather_follow_cs, None)
    }

    /// The pipeline of `cell`, made from `code` when first asked for;
    /// `apply` as [`Gi::pipeline`]'s, `None` for the follow gather.
    fn made<'a>(
        &self,
        device: &ID3D12Device,
        cell: &'a OnceLock<Option<ID3D12PipelineState>>,
        code: fn() -> Vec<u8>,
        apply: Option<bool>,
    ) -> Option<&'a ID3D12PipelineState> {
        cell.get_or_init(|| {
            let code = code();
            // SAFETY: the description points at live data and never
            // releases its pointer.
            unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&self.root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            }
            .inspect_err(|e| match apply {
                Some(apply) => tracing::warn!(apply, error = %e, "an ambient bounce pass is not made"),
                None => tracing::warn!(
                    error = %e,
                    "the ambient bounce's follow gather is not made (VICTORY_AMBIENT_GI_FOLLOW): the plain gather runs"
                ),
            })
            .ok()
        })
        .as_ref()
    }
}

/// The bounce estimate into `light` (the resolve's indirect diffuse light,
/// R9G9B9E5 bits in a one-level `R32_UINT` 2D texture) in `list`, after the
/// resolve: the regions of `history` (the previous frame's colour) give the
/// light, around `level` times the tint
/// (`victory_shader::emit::ours::gi_regions`, `gi_texel`). Whether it
/// recorded the passes: the list's descriptor heap, compute root signature
/// and pipeline are then ours, and the caller sets the title's again;
/// else (counted) the caller sets the constant.
fn run_gi(list: &HostList, light: This, level: f32, history: &std::sync::Arc<crate::resource::HostTexture>) -> bool {
    let Some(host) = host() else {
        return false;
    };
    let Some(texture) = crate::resource::host_resource(light) else {
        return false;
    };
    static GI: OnceLock<Option<Gi>> = OnceLock::new();
    let made = GI
        .get_or_init(|| {
            make_gi(host)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient bounce passes (VICTORY_AMBIENT_GI)"))
                .ok()
        })
        .as_ref()
        .and_then(|gi| Some((gi, gi.pipeline(&host.device, false)?, gi.pipeline(&host.device, true)?)));
    let Some((gi, gather, apply)) = made else {
        grey(3);
        return false;
    };
    // With `VICTORY_AMBIENT_GI_FOLLOW`: the gather's follow form and its
    // two constants; the plain gather if the host refused that form.
    let followed = follow().and_then(|rule| Some((rule, gi.follow_pipeline(&host.device)?)));
    // SAFETY: live resources.
    let (d, h) = unsafe { (texture.GetDesc(), history.texture.GetDesc()) };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Format != DXGI_FORMAT_R32_UINT
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || d.DepthOrArraySize != 1
        || d.MipLevels != 1
    {
        // (`fill` logs it once and sets nothing either.)
        return false;
    }
    let (width, height) = (d.Width as u32, d.Height);
    let (from_w, from_h) = (h.Width as u32, h.Height);
    let passes = BOUNCED.fetch_add(1, Ordering::Relaxed);
    if passes == 0 {
        tracing::info!(
            level,
            width,
            height,
            from_width = from_w,
            from_height = from_h,
            from_format = h.Format.0,
            "ambient bounce: first estimate"
        );
    }
    bounce_line();
    if follow().is_some() {
        match followed {
            Some(_) => {
                FOLLOWED[0].fetch_add(1, Ordering::Relaxed);
                FOLLOWED[1].fetch_add(1, Ordering::Relaxed);
            }
            None => {
                FOLLOWED[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        let follows = match followed {
            Some(((gain, most), _)) => format!(", raised to {gain} of the colour near, at most {most} of the level"),
            None => String::new(),
        };
        format!(
            "ambient bounce level {level} from {from_w}x{from_h} f{} into {:#x} {width}x{height}{follows}",
            h.Format.0, light as usize
        )
    });
    list.keep(texture);
    const UNORDERED_ACCESS: u32 = 0x8;
    crate::list::ensure_state(list, light, UNORDERED_ACCESS);
    list.keep(&history.texture);
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    list.settle(history, NON_PIXEL_SHADER_RESOURCE);
    let slot = gi.next.fetch_add(1, Ordering::Relaxed) % GI_SLOTS;
    let [r, g, b] = TINT.map(|t| (t * level).to_bits());
    let (gather, [gain, most]) = match followed {
        Some(((gain, most), pass)) => (pass, [gain.to_bits(), most.to_bits()]),
        None => (gather, [0, 0]),
    };
    let gather_constants: [u32; victory_shader::emit::ours::GI_DWORDS as usize] =
        [slot * 2, from_w, from_h, gain, r, g, b, most];
    let apply_constants: [u32; victory_shader::emit::ours::GI_DWORDS as usize] =
        [slot * 2 + 1, width, height, 0, 0, 0, 0, 0];
    let l = &list.list;
    // The resolve's writes, before ours.
    uav_barrier(l);
    // SAFETY: an open list; a live light texture the list keeps, in the
    // unordered-access state; the colour's copy kept and in a shader-read
    // state; views in a slot of our heap, and regions in a slot of our
    // buffer, that no list in flight still uses (more slots than estimates
    // in flight); the heap, buffer, root signature and pipelines live as
    // long as the process.
    unsafe {
        let cpu = gi.views.GetCPUDescriptorHandleForHeapStart().ptr;
        let at = |n: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu + (n * gi.step) as usize,
        };
        let colour = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: h.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                },
            },
        };
        host.device
            .CreateShaderResourceView(&history.texture, Some(&colour), at(slot * 2));
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), at(slot * 2 + 1));
        l.SetDescriptorHeaps(&[Some(gi.views.clone())]);
        l.SetComputeRootSignature(&gi.root);
        let regions = gi.regions.GetGPUVirtualAddress() + u64::from(slot) * REGION_SLOT;
        l.SetComputeRootUnorderedAccessView(u32::from(victory_shader::emit::ours::GI_REGIONS), regions);
        l.SetPipelineState(gather);
        l.SetComputeRoot32BitConstants(0, gather_constants.len() as u32, gather_constants.as_ptr().cast(), 0);
        l.Dispatch(1, 1, 1);
        // The regions, before the texels read them.
        uav_barrier(l);
        l.SetPipelineState(apply);
        l.SetComputeRoot32BitConstants(0, apply_constants.len() as u32, apply_constants.as_ptr().cast(), 0);
        let group = victory_shader::emit::ours::GI_GROUP;
        let groups = [width.div_ceil(group), height.div_ceil(group), 1];
        if crate::launches::ours_sent(groups, "GI apply") {
            l.Dispatch(groups[0], groups[1], groups[2]);
        }
    }
    // Ours, before whatever reads or writes the image next.
    uav_barrier(l);
    true
}

/// With `VICTORY_AMBIENT_GI`: the estimate into `light` after the resolve,
/// at `level`; whether it recorded it. Not: the caller sets the constant
/// (no previous frame's colour yet, as on the first frame; one older than
/// [`STALE_FRAMES`]; or one it cannot read: counted by reason).
fn bounce(list: &HostList, light: This, level: f32) -> bool {
    match history(crate::frame::current()) {
        Ok(image) => run_gi(list, light, level, &image),
        Err(why) => {
            grey(why);
            false
        }
    }
}

/// After the resolve: sets `light` (its image at dword `offset` of its
/// table 1) to the light of `level`: the bounce estimate with
/// `VICTORY_AMBIENT_GI` once a previous frame's colour is there ([`gi`],
/// two passes), else from the sky dome with `VICTORY_AMBIENT_SKY` once it
/// is drawn (the pass), else by the clear ([`fill`]). Whether it recorded
/// anything, and whether that was a pass of ours (the list's pipeline and
/// root signature are then ours too).
pub(crate) fn fill_light(list: &HostList, light: This, offset: u32, level: f32) -> (bool, bool) {
    if offset == LIGHT.1 && gi() && bounce(list, light, level) {
        return (true, true);
    }
    if offset == LIGHT.1
        && let Some(sky) = sky_image()
        && run_pass(list, light, level, Some(sky), None)
    {
        return (true, true);
    }
    (fill(list, light, offset, level), false)
}

/// After the last pass of the reflections ([`REFLECTED`]): holds `image`
/// to the light around (`VICTORY_AMBIENT_REFLECT`, [`reflect`]), at the
/// level `VICTORY_AMBIENT` gives (or the sky's). Whether it recorded the
/// pass.
pub(crate) fn hold(list: &HostList, image: This) -> bool {
    let (Some(held), Some(level)) = (reflect(), level()) else {
        return false;
    };
    run_pass(list, image, level, sky_image(), Some(held))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_from_the_variable() {
        assert_eq!(parse(None), Ok(Some(DEFAULT)));
        assert_eq!(parse(Some("")), Ok(Some(DEFAULT)));
        assert_eq!(parse(Some(" 0.25 ")), Ok(Some(0.25)));
        assert_eq!(parse(Some("0")), Ok(Some(0.0)));
        assert_eq!(parse(Some("off")), Ok(None));
        assert_eq!(parse(Some("OFF")), Ok(None));
        assert!(parse(Some("-1")).is_err());
        assert!(parse(Some("inf")).is_err());
        assert!(parse(Some("NaN")).is_err());
        assert!(parse(Some("bright")).is_err());
    }

    #[test]
    fn shared_exponent_known_values() {
        // 1.0: exponent 16 (2^(16-24) * 256 = 1), mantissa 256.
        assert_eq!(r9g9b9e5([1.0, 1.0, 1.0]), 256 | 256 << 9 | 256 << 18 | 16 << 27);
        assert_eq!(r9g9b9e5([0.0; 3]), 0);
        assert_eq!(r9g9b9e5([-1.0, f32::NAN, 0.0]), 0);
        // The largest value, and past it.
        let max = 511 | 511 << 9 | 511 << 18 | 31 << 27;
        assert_eq!(r9g9b9e5([SHARED_MAX; 3]), max);
        assert_eq!(r9g9b9e5([f32::INFINITY; 3]), max);
        assert_eq!(from_r9g9b9e5(max), [SHARED_MAX; 3]);
        // Rounding up into the next exponent: just under 1 is 1.
        assert_eq!(r9g9b9e5([0.9999; 3]), r9g9b9e5([1.0; 3]));
    }

    #[test]
    fn shared_exponent_round_trips_closely() {
        for &c in &[
            [0.6, 0.588, 0.564],
            [0.001, 0.5, 2.0],
            [100.0, 3.0, 0.0],
            [1e-6, 1e-6, 1e-6],
            [7.25, 7.25, 7.25],
        ] {
            let bits = r9g9b9e5(c);
            let back = from_r9g9b9e5(bits);
            // Half a step of the shared exponent, at most.
            let step = f32::powi(2.0, (bits >> 27) as i32 - 24);
            for k in 0..3 {
                assert!((back[k] - c[k]).abs() <= step * 0.5 + 1e-12, "{c:?} -> {back:?}");
            }
            // The largest channel keeps 8 bits or more where it can.
            let most = c[0].max(c[1]).max(c[2]);
            if most >= f32::powi(2.0, -16) {
                assert!(back.iter().copied().fold(0.0, f32::max) >= 255.0 * step, "{c:?}");
            }
        }
    }

    #[test]
    fn the_constant_light_s_level() {
        // The default: 0.6 times the tint's level (0.9814).
        assert!((level_of(Some(DEFAULT)) - 0.5888).abs() < 1e-4);
        assert_eq!(level_of(None), level_of(Some(DEFAULT)));
        assert_eq!(level_of(Some(0.0)), level_of(Some(DEFAULT)));
        assert!((level_of(Some(1.2)) - 2.0 * level_of(Some(0.6))).abs() < 1e-6);
    }

    #[test]
    fn the_default_light() {
        let back = from_r9g9b9e5(bits(DEFAULT));
        for (k, t) in TINT.iter().enumerate() {
            assert!((back[k] - t * DEFAULT).abs() < 0.002, "{back:?}");
        }
    }

    #[test]
    fn more_images_from_the_variable() {
        let (good, bad) = parse_also(" 152, 160=0 ,6FAD2980C2774C90:40=0.6,, x, 12=-1, abc:4, 1:2");
        assert_eq!(
            good,
            [
                Also { program: None, offset: 152, level: None },
                Also { program: None, offset: 160, level: Some(0.0) },
                Also { program: Some("6fad2980c2774c90".to_owned()), offset: 40, level: Some(0.6) },
            ]
        );
        assert_eq!(bad, ["x", "12=-1", "abc:4", "1:2"]);
        assert_eq!(parse_also(""), (Vec::new(), Vec::new()));
    }

    #[test]
    fn images_after_each_program() {
        let (also, _) = parse_also("152,160=0,176=2,6fad2980c2774c90:40=0.3,1111111111111111:8");
        let resolve = "34fb51b8a0312e82";
        // The resolve: dword 176 at the main level (an entry for it again
        // changes nothing), then the bare dwords.
        assert_eq!(pick(true, resolve, Some(0.6), &also), [(176, 0.6), (152, 0.6), (160, 0.0)]);
        // Off: only the entries with a level of their own.
        assert_eq!(pick(true, resolve, None, &also), [(160, 0.0), (176, 2.0)]);
        // Another program: only the entries that name it.
        assert_eq!(pick(false, "6fad2980c2774c90", Some(0.6), &also), [(40, 0.3)]);
        assert_eq!(pick(false, "1111111111111111", None, &also), []);
        assert_eq!(pick(false, "0000000000000000", Some(0.6), &also), []);
        // Nothing set: dword 176 only.
        assert_eq!(pick(true, resolve, Some(0.6), &[]), [(176, 0.6)]);
        assert_eq!(pick(true, resolve, None, &[]), []);
    }

    #[test]
    fn views_that_are_not_the_light_are_named() {
        use crate::descriptor::View;
        assert_eq!(kind_of(None), "none");
        assert_eq!(kind_of(Some(&View::Unordered(0, 0, None))), "null unordered");
        assert_eq!(kind_of(Some(&View::Unordered(0x1000, 0, None))), "unordered");
        assert_eq!(kind_of(Some(&View::Placed(true, [0; 14], [0; 16]))), "placed unordered without a texture");
        assert_eq!(kind_of(Some(&View::Placed(false, [0; 14], [0; 16]))), "placed shader resource");
        assert_eq!(kind_of(Some(&View::Shader(0x1000, None))), "shader resource");
        assert_eq!(kind_of(Some(&View::Constant(0x2000, 256))), "constant buffer");
        assert_eq!(kind_of(Some(&View::Sampler([0; 13]))), "sampler");
    }

    #[test]
    fn reflections_cap_from_the_variable() {
        assert_eq!(parse_reflect(None), Ok(None));
        assert_eq!(parse_reflect(Some(" ")), Ok(None));
        assert_eq!(parse_reflect(Some("off")), Ok(None));
        assert_eq!(parse_reflect(Some("0")), Ok(None));
        assert_eq!(parse_reflect(Some("0.5")), Ok(Some((0.5, 0.0))));
        assert_eq!(parse_reflect(Some(" 0.5 , 0.1 ")), Ok(Some((0.5, 0.1))));
        for bad in ["-1", "0.5,", "x", "0.5,-0.1", "inf", "0.5,0.1,2"] {
            assert!(parse_reflect(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn sky_from_the_variable() {
        assert_eq!(parse_sky(None), Ok(None));
        assert_eq!(parse_sky(Some("off")), Ok(None));
        assert_eq!(parse_sky(Some("0")), Ok(None));
        assert_eq!(parse_sky(Some("on")), Ok(Some(SKY_DEFAULT)));
        assert_eq!(parse_sky(Some("1")), Ok(Some(SKY_DEFAULT)));
        assert_eq!(parse_sky(Some("0.5, 0.1")), Ok(Some([0.5, 0.1, SKY_DEFAULT[2]])));
        assert_eq!(parse_sky(Some("0.5,0.1,0.3")), Ok(Some([0.5, 0.1, 0.3])));
        for bad in ["2", "a,b", "0.5,-1", "1,2,3,4", "0.5,"] {
            assert!(parse_sky(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn names_the_reflections_and_the_sky() {
        let history = b"DXBC sr_denoising:CS_UpdateHistory_e877ef6e_Wrapped\0";
        let glass = b"DXBC sr_denoising:CS_TemporalResolve1_Alpha_68979fba_Wrapped\0";
        assert_eq!(reflections_at(history, true), Some(40));
        assert_eq!(reflections_at(history, false), Some(40));
        assert_eq!(reflections_at(glass, true), Some(136));
        assert_eq!(reflections_at(glass, false), None);
        for other in [
            &b"DXBC sr_denoising:CS_BilateralBlurAndUpdateHistory_e877ef6e_Wrapped\0"[..],
            b"DXBC sr_denoising:CS_TemporalResolve1_Opaque_f60c8f41_Wrapped\0",
            b"DXBC sr_denoising:CS_TemporalResolveAlpha_6297ed0c_Wrapped\0",
        ] {
            assert_eq!(reflections_at(other, true), None);
        }
        assert!(draws_sky(b"DXBC ps_sky_paraboloid_reflection_c3dfdbd9_Wrapped\0"));
        assert!(!draws_sky(b"DXBC ps_sky_paraboloid_c3dfdbd9_Wrapped\0"));
    }

    /// The pass's packing, step by step as `ambient_cs` emits it (the
    /// exponent from the float's bits, the scales built as bits, a bump
    /// when the largest channel rounds up to 512), gives the bits the clear
    /// is set with; its unpacking gives back what [`from_r9g9b9e5`] does.
    #[test]
    fn the_pass_packs_as_the_clear() {
        fn pass_pack(c: [f32; 3]) -> u32 {
            let c = c.map(|v| v.max(0.0).min(SHARED_MAX));
            let most = c[0].max(c[1]).max(c[2]);
            let e = ((most.to_bits() >> 23) & 0xff).max(111) - 111;
            let scale = |e: u32| f32::from_bits((151 - e) << 23);
            let e = e + u32::from((most * scale(e) + 0.5).floor() >= 512.0);
            let m = c.map(|v| (((v * scale(e) + 0.5).floor()) as u32).min(511));
            m[0] | m[1] << 9 | m[2] << 18 | e << 27
        }
        fn pass_unpack(bits: u32) -> [f32; 3] {
            let scale = f32::from_bits(((bits >> 27) + 103) << 23);
            [0, 9, 18].map(|at| ((bits >> at) & 511) as f32 * scale)
        }
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut colours = vec![[0.0; 3], [1.0; 3], [0.9999; 3], [SHARED_MAX; 3], [1e-9, 0.0, 0.0], [46.5, 3.0, 0.01]];
        for _ in 0..20_000 {
            // Levels over the range R9G9B9E5 holds, and channels apart.
            let level = f32::powf(2.0, (next() % 4000) as f32 / 100.0 - 24.0);
            colours.push([0, 1, 2].map(|_| level * (next() % 1000) as f32 / 999.0));
        }
        for c in colours {
            assert_eq!(pass_pack(c), r9g9b9e5(c), "{c:?}");
            let bits = next();
            assert_eq!(pass_unpack(bits), from_r9g9b9e5(bits), "{bits:#x}");
        }
    }

    /// The pass's root signature and its four forms are taken by the
    /// host (Linux, with a host GPU; else skipped).
    #[cfg(not(windows))]
    #[test]
    fn the_pass_builds() {
        let Some(host) = host() else {
            return;
        };
        let pass = make_pass(&host.device).expect("the ambient pass's root signature and heap");
        for sky in [false, true] {
            for hold in [false, true] {
                assert!(pass.form(&host.device, sky, hold).is_some(), "{sky} {hold}");
            }
        }
    }

    #[test]
    fn bounce_from_the_variable() {
        assert_eq!(parse_gi(None), Ok(false));
        assert_eq!(parse_gi(Some(" ")), Ok(false));
        assert_eq!(parse_gi(Some("0")), Ok(false));
        assert_eq!(parse_gi(Some("off")), Ok(false));
        assert_eq!(parse_gi(Some("1")), Ok(true));
        assert_eq!(parse_gi(Some(" ON ")), Ok(true));
        for bad in ["2", "yes", "0.5", "1,2"] {
            assert!(parse_gi(Some(bad)).is_err(), "{bad}");
        }
    }

    /// With a grey colour of the previous frame, every texel the estimate
    /// writes holds the bits the clear sets today; a warm one makes them
    /// warmer.
    #[test]
    fn a_grey_frame_gives_the_bits_of_the_clear() {
        use victory_shader::emit::ours::{gi_regions, gi_texel};
        let colour = TINT.map(|t| t * DEFAULT);
        for grey in [0.002, 0.18, 1.0, 12.0] {
            let regions = gi_regions(|_, _| [grey; 3], 240, 135, colour);
            for x in (0..960).step_by(7) {
                for y in (0..540).step_by(11) {
                    assert_eq!(r9g9b9e5(gi_texel(&regions, x, y, 960, 540)), bits(DEFAULT), "{grey} at {x},{y}");
                }
            }
        }
        let regions = gi_regions(|_, _| [0.9, 0.5, 0.25], 240, 135, colour);
        let warm = from_r9g9b9e5(r9g9b9e5(gi_texel(&regions, 480, 270, 960, 540)));
        let today = from_r9g9b9e5(bits(DEFAULT));
        assert!(warm[0] / warm[2] > 1.5 * today[0] / today[2], "{warm:?} {today:?}");
    }

    #[test]
    fn names_the_colour_of_the_previous_frame() {
        assert!(BOUNCE.starts_with(b"CS_BloomDownsampleKarisTAAHistory"));
        let kept = b"DXBC Bloom:CS_BloomDownsampleKarisTAAHistory_d9c717d8_Wrapped\0";
        let named = |bytes: &[u8]| bytes.windows(BOUNCE.len()).any(|w| w == BOUNCE);
        assert!(named(kept));
        assert!(!named(b"DXBC Bloom:CS_BloomDownsampleKarisWithOpticalMask_d9c717d8_Wrapped\0"));
        assert!(!named(b"DXBC Bloom:CS_BloomDownsampleKaris_d9c717d8_Wrapped\0"));
        // The image is in the same table as the light's.
        assert_eq!(BOUNCE_AT.0, LIGHT.0);
    }

    #[test]
    fn the_colour_is_fresh_for_a_few_frames_and_a_float_colour() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert!(fresh(10, 10) && fresh(10, 14) && fresh(12, 10));
        assert!(!fresh(10, 15));
        for good in [DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT] {
            assert!(bounce_format(good), "{good:?}");
        }
        for bad in [
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R16G16B16A16_TYPELESS,
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ] {
            assert!(!bounce_format(bad), "{bad:?}");
        }
    }

    /// The estimate's root signature and both passes are taken by the host
    /// (Linux, with a host GPU; else skipped).
    #[cfg(not(windows))]
    #[test]
    fn the_bounce_passes_build() {
        let Some(host) = host() else {
            return;
        };
        let gi = make_gi(host).expect("the bounce passes' root signature, heap and buffer");
        assert!(gi.pipeline(&host.device, false).is_some());
        assert!(gi.pipeline(&host.device, true).is_some());
    }

    #[test]
    fn follow_from_the_variable() {
        for off in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("OFF")] {
            assert_eq!(parse_follow(off), Ok(None), "{off:?}");
        }
        assert_eq!(parse_follow(Some("1")), Ok(Some(FOLLOW_DEFAULT)));
        assert_eq!(parse_follow(Some(" On ")), Ok(Some((0.5, 8.0))));
        assert_eq!(parse_follow(Some("1,6")), Ok(Some((1.0, 6.0))));
        assert_eq!(parse_follow(Some(" 0.25 , 1.5 ")), Ok(Some((0.25, 1.5))));
        // One number alone, a most under the estimate's own cap, no gain,
        // or no number: refused.
        for bad in ["0.5", "2", "0.5,1.4", "0,8", "-1,8", "0.5,inf", "nan,8", "0.5,8,2", "yes"] {
            assert_eq!(parse_follow(Some(bad)), Err(bad.to_owned()), "{bad}");
        }
    }

    #[test]
    fn the_follow_line_says_what_ran() {
        assert_eq!(
            follow_text(0.5, 8.0, [31, 912, 0]),
            "ambient bounce follows the picture (VICTORY_AMBIENT_GI_FOLLOW=0.5,8): estimates raised to the light near \
             each region in 5 s 31, since the start 912; estimates without it, its pass not made, 0"
        );
    }

    /// The follow gather too is taken by the host (Linux, with a host GPU;
    /// else skipped).
    #[cfg(not(windows))]
    #[test]
    fn the_follow_gather_builds() {
        let Some(host) = host() else {
            return;
        };
        let gi = make_gi(host).expect("the bounce passes' root signature, heap and buffer");
        assert!(gi.follow_pipeline(&host.device).is_some());
    }

    #[test]
    fn names_the_resolve() {
        let mut bytes = b"DXBC....indirect_diffuse_lighting:".to_vec();
        bytes.extend_from_slice(b"CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped\0");
        assert!(resolves_light(&bytes));
        assert!(!resolves_light(b"DXBC CS_ScreenProbes_Inject_19876d57_Wrapped"));
    }
}
