//! Sightings: a key in the title's window saves what is on screen, so that
//! what a player sees becomes evidence at once (until now they took a
//! screenshot of the window and described the moment, and unattended runs
//! had to hunt for the frame).
//!
//! F9, or both sticks pressed together on a gamepad: the next frame
//! presented is saved at full size as `<date>-<time>-f<frame>.png` (local
//! time, the present's number), the window's picture before the frame-rate
//! counter and the settings menu are drawn over it, and one log line says
//! the frame, the wall time and the file. In every build.
//!
//! With diagnostics the frame after it is listed as well, as
//! `VICTORY_LIST_FRAMES` lists a frame (a frame is listed while it is
//! recorded, so the one being recorded at the press has lost its first
//! operations): its operations go to `<date>-<time>-f<frame>-ops.txt` and
//! its picture is saved too, so the listing has a picture of the same
//! frame. F10 (diagnostics only) does all of that and also dumps that
//! frame's targets, as `VICTORY_DUMP_TARGETS` does, into
//! `<date>-<time>-f<frame>-targets/`.
//!
//! The files go to the `sightings` folder of the data directory the
//! launcher gives the run (`VICTORY_DATA_DIR`), or of the run's own folder
//! when it has one (`VICTORY_CAPTURE`, which test runs set); the names are
//! made of numbers only, so nothing is written outside that folder.
//!
//! Nothing happens until a key is pressed: a present loads three atomics
//! and a poll of the keyboard looks at the keys held. The frame that is
//! saved is presented the waited way (not sent ahead) and its picture is
//! written before the present returns, so it is on disk whatever follows;
//! that frame takes longer. The keys never reach the title or the settings
//! menu. `VICTORY_SIGHTING=0` leaves all of it out (F9 then reaches the
//! title).

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const VK_F9: u8 = 0x78;
const VK_F10: u8 = 0x79;

/// What a press asks for: a picture, and (F10) the listed frame's targets.
const PICTURE: u8 = 1;
const TARGETS: u8 = 2;

/// Our keys held at a poll: F9, F10.
const HELD_F9: u8 = 1;
const HELD_F10: u8 = 2;

/// The bit of key `vk` among our keys held (0: not one of ours). F10 is
/// ours only with `diagnostics`.
fn held_bit(vk: u8, diagnostics: bool) -> u8 {
    match vk {
        VK_F9 => HELD_F9,
        VK_F10 if diagnostics => HELD_F10,
        _ => 0,
    }
}

/// What the keys `pressed` ask for.
fn asked_by(pressed: u8) -> u8 {
    let picture = if pressed != 0 { PICTURE } else { 0 };
    let targets = if pressed & HELD_F10 != 0 { TARGETS } else { 0 };
    picture | targets
}

/// What was held at the last poll: a key held down is one press.
struct Held(AtomicU8);

impl Held {
    /// The keys pressed at this poll: held `now`, not at the poll before.
    fn step(&self, now: u8) -> u8 {
        now & !self.0.swap(now, Relaxed)
    }
}

/// "No frame".
const NONE: u64 = u64::MAX;

/// What is asked for and what is armed. Presses come from the input
/// thread, the rest happens at presents; the hot reads are single loads.
struct Arming {
    /// Asked for by key since the last present ([`PICTURE`], [`TARGETS`]).
    asked: AtomicU8,
    /// A picture is owed: the next frame shown is saved.
    owed: AtomicBool,
    /// The frame that is listed and whose picture is saved (diagnostics).
    listed: AtomicU64,
    /// The frame whose targets are dumped (diagnostics, F10).
    targets: AtomicU64,
}

/// What a present armed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Armed {
    /// The frame listed, with diagnostics.
    listed: Option<u64>,
    /// Whether that frame's targets are dumped.
    targets: bool,
}

impl Arming {
    const fn new() -> Arming {
        Arming {
            asked: AtomicU8::new(0),
            owed: AtomicBool::new(false),
            listed: AtomicU64::new(NONE),
            targets: AtomicU64::new(NONE),
        }
    }

    fn ask(&self, what: u8) {
        self.asked.fetch_or(what, Relaxed);
    }

    /// Before the count of presented frames moves to `frame` (the frame
    /// recorded so far is about to be shown; what is recorded from now on
    /// is frame `frame + 1`): arms what was asked for, if anything. The
    /// picture of `frame` is owed; with `diagnostics`, frame `frame + 1`
    /// is listed, whole, and its picture saved.
    ///
    /// A press while a listed frame has not been presented yet adds
    /// nothing: that frame's picture is saved anyway, and its listing and
    /// its targets must not change under it.
    fn presenting(&self, frame: u64, diagnostics: bool) -> Option<Armed> {
        if self.asked.load(Relaxed) == 0 {
            return None;
        }
        let asked = self.asked.swap(0, Relaxed);
        let listed = self.listed.load(Relaxed);
        if asked == 0 || listed != NONE && listed >= frame {
            return None;
        }
        self.owed.store(true, Relaxed);
        if !diagnostics {
            return Some(Armed { listed: None, targets: false });
        }
        let targets = asked & TARGETS != 0;
        if targets {
            self.targets.store(frame + 1, Relaxed);
        }
        self.listed.store(frame + 1, Relaxed);
        Some(Armed { listed: Some(frame + 1), targets })
    }

    /// Whether the picture of `frame`, shown now, is saved.
    fn shot(&self, frame: u64) -> bool {
        self.owed.load(Relaxed) || self.listed.load(Relaxed) == frame
    }

    /// A picture was read back (or could not be): none is owed.
    fn took(&self) {
        self.owed.store(false, Relaxed);
    }

    /// Whether the operations recorded for `frame` are listed.
    #[cfg(any(feature = "diagnostics", test))]
    fn listing(&self, frame: u64) -> bool {
        self.listed.load(Relaxed) == frame
    }

    /// Whether the targets of `frame` are noted and dumped.
    #[cfg(any(feature = "diagnostics", test))]
    fn dumping(&self, frame: u64) -> bool {
        self.targets.load(Relaxed) == frame
    }
}

/// A wall-clock time, as the file names and the log line say it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    year: i64,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    /// Seconds east of UTC.
    offset: i32,
}

impl Stamp {
    /// `unix` seconds since 1970 (UTC), shown `offset` seconds east of UTC.
    fn of(unix: i64, offset: i32) -> Stamp {
        let local = unix + i64::from(offset);
        let (days, second_of_day) = (local.div_euclid(86_400), local.rem_euclid(86_400) as u32);
        // Days to a civil date (the proleptic Gregorian calendar; years
        // counted from March, in eras of 400).
        let z = days + 719_468;
        let (era, day_of_era) = (z.div_euclid(146_097), z.rem_euclid(146_097));
        let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month_from_march = (5 * day_of_year + 2) / 153;
        let day = (day_of_year - (153 * month_from_march + 2) / 5 + 1) as u32;
        let month = if month_from_march < 10 { month_from_march + 3 } else { month_from_march - 9 } as u32;
        let year = year_of_era + era * 400 + i64::from(month <= 2);
        Stamp {
            year,
            month,
            day,
            hour: second_of_day / 3600,
            minute: second_of_day / 60 % 60,
            second: second_of_day % 60,
            offset,
        }
    }

    /// Now, in local time (UTC where the offset is not known).
    fn now() -> Stamp {
        let unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        Stamp::of(unix, local_offset(unix))
    }

    /// The head of a file name: `20261201-143507`.
    fn stem(&self) -> String {
        let Stamp { year, month, day, hour, minute, second, .. } = *self;
        format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
    }

    /// For the log: `2026-12-01 14:35:07 +01:00`.
    fn wall(&self) -> String {
        let Stamp { year, month, day, hour, minute, second, offset } = *self;
        let (sign, east) = (if offset < 0 { '-' } else { '+' }, offset.unsigned_abs());
        format!(
            "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} {sign}{:02}:{:02}",
            east / 3600,
            east / 60 % 60
        )
    }
}

/// Seconds east of UTC at `unix`, from the system's time zone.
#[cfg(not(windows))]
fn local_offset(unix: i64) -> i32 {
    let time = unix as libc::time_t;
    // SAFETY: `tm` is plain data, written by the call; both pointers are
    // to live locals.
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&time, &mut tm).is_null() { 0 } else { tm.tm_gmtoff as i32 }
    }
}

/// UTC: the stamps of a Windows build say `+00:00`.
#[cfg(windows)]
fn local_offset(_unix: i64) -> i32 {
    0
}

/// The picture of frame `frame`: date, time and the present's number.
fn picture_name(stamp: &Stamp, frame: u64) -> String {
    format!("{}-f{frame:07}.png", stamp.stem())
}

/// The listing of frame `frame`'s operations.
#[cfg(any(feature = "diagnostics", test))]
fn ops_name(stamp: &Stamp, frame: u64) -> String {
    format!("{}-f{frame:07}-ops.txt", stamp.stem())
}

/// The folder of frame `frame`'s target dumps.
#[cfg(any(feature = "diagnostics", test))]
fn targets_name(stamp: &Stamp, frame: u64) -> String {
    format!("{}-f{frame:07}-targets", stamp.stem())
}

/// Where sightings go: `sightings` in the run's own folder (`capture`,
/// `VICTORY_CAPTURE`) if it has one, else in the data directory.
fn folder_for(capture: Option<PathBuf>, data: &Path) -> PathBuf {
    capture.unwrap_or_else(|| data.to_owned()).join("sightings")
}

/// The sightings folder; unset: no sightings (`VICTORY_SIGHTING=0`, or a
/// start that gave none).
static FOLDER: OnceLock<PathBuf> = OnceLock::new();
static ARMING: Arming = Arming::new();
static KEYS: Held = Held(AtomicU8::new(0));
static PAD: AtomicBool = AtomicBool::new(false);

/// The last press armed: its time names every file of the sighting.
#[derive(Clone, Copy)]
struct Record {
    stamp: Stamp,
    listed: Option<u64>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    targets: bool,
}

static RECORD: Mutex<Option<Record>> = Mutex::new(None);

fn record() -> Option<Record> {
    *RECORD.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Since the last 5 s line: presses, pictures saved, pictures not saved,
/// frames listed.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const ASKED: usize = 0;
const SAVED: usize = 1;
const FAILED: usize = 2;
const LISTED: usize = 3;
/// Pictures saved since the start.
static TOTAL: AtomicU64 = AtomicU64::new(0);

/// The start of a run of the title: sightings go to `sightings` under
/// `data` (the data directory), or under the run's own folder
/// (`VICTORY_CAPTURE`). Nothing is made there until a key is pressed.
pub fn use_data_folder(data: &Path) {
    if std::env::var("VICTORY_SIGHTING").is_ok_and(|v| v.trim() == "0") {
        tracing::info!("no sightings (VICTORY_SIGHTING=0): F9 goes to the title");
        return;
    }
    let capture = std::env::var_os("VICTORY_CAPTURE").filter(|c| !c.is_empty()).map(PathBuf::from);
    let folder = FOLDER.get_or_init(|| folder_for(capture, data));
    tracing::info!(
        folder = %folder.display(),
        diagnostics = cfg!(feature = "diagnostics"),
        "sightings: F9 in the window, or both sticks pressed on a pad, saves the picture on screen there as \
         <date>-<time>-f<frame>.png and logs its frame; with diagnostics the frame after it is listed too (its \
         operations and its picture), and F10 also dumps that frame's targets (VICTORY_SIGHTING=0 leaves it out)"
    );
}

/// Whether sightings are in this run.
pub(crate) fn enabled() -> bool {
    FOLDER.get().is_some()
}

/// Whether key `vk` is one of ours: it reaches neither the settings menu
/// nor the title.
pub fn is_key(vk: u8) -> bool {
    enabled() && held_bit(vk, cfg!(feature = "diagnostics")) != 0
}

/// Takes one poll of the keyboard (the virtual keys held down, the
/// title's window focused): a press of one of ours asks for a sighting.
/// Whether any of ours is held ([`is_key`] says which). Called by
/// victory-hle's input poll, before the settings menu sees the keys.
pub fn take_keys(down: impl IntoIterator<Item = u8>) -> bool {
    if !enabled() {
        return false;
    }
    let diagnostics = cfg!(feature = "diagnostics");
    let now = down.into_iter().fold(0, |held, vk| held | held_bit(vk, diagnostics));
    let pressed = KEYS.step(now);
    if pressed != 0 {
        ARMING.ask(asked_by(pressed));
        COUNTS[ASKED].fetch_add(1, Relaxed);
    }
    now != 0
}

/// Takes one poll of the gamepads: `held` when both sticks of one are
/// pressed, which asks for a picture as F9 does (the title sees the
/// buttons all the same).
pub fn take_pad(held: bool) {
    if held != PAD.load(Relaxed) && enabled() {
        PAD.store(held, Relaxed);
        if held {
            ARMING.ask(PICTURE);
            COUNTS[ASKED].fetch_add(1, Relaxed);
        }
    }
}

/// At a present, before the count of presented frames moves to `frame`:
/// arms what a key asked for. One atomic load when nothing was.
pub(crate) fn presenting(frame: u64) {
    if let Some(armed) = ARMING.presenting(frame, cfg!(feature = "diagnostics")) {
        arm(frame, armed);
    }
}

#[cold]
fn arm(frame: u64, armed: Armed) {
    let stamp = Stamp::now();
    let Some(folder) = FOLDER.get() else { return };
    if let Err(e) = std::fs::create_dir_all(folder) {
        tracing::warn!(error = %e, folder = %folder.display(), "sightings: the folder was not made");
    }
    *RECORD.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
        Some(Record { stamp, listed: armed.listed, targets: armed.targets });
    #[cfg(feature = "diagnostics")]
    if let Some(listed) = armed.listed {
        COUNTS[LISTED].fetch_add(1, Relaxed);
        tracing::info!(
            frame,
            listed,
            wall = %stamp.wall(),
            ops = %folder.join(ops_name(&stamp, listed)).display(),
            targets = %if armed.targets { folder.join(targets_name(&stamp, listed)).display().to_string() } else { String::new() },
            "sighting armed: the picture of the frame presented now is saved; the next frame is listed whole (its \
             operations, its picture and, with F10, its targets)"
        );
    }
    let _ = frame;
}

/// Whether the picture of `frame`, presented now, is saved: the frame is
/// then presented the waited way and [`taken`] gets its read back.
pub(crate) fn shot(frame: u64) -> bool {
    ARMING.shot(frame)
}

/// The back buffer of `frame` was read back into `read` (`None`: it could
/// not be) and the copy has run: saved, and said on one log line.
pub(crate) fn taken(frame: u64, read: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>) {
    ARMING.took();
    let (Some(folder), Some(record)) = (FOLDER.get(), record()) else {
        return;
    };
    let path = folder.join(picture_name(&record.stamp, frame));
    let saved = match &read {
        Some((buffer, footprint)) => save(&path, buffer, footprint),
        None => Err("the back buffer was not read back".to_owned()),
    };
    let (wall, listed) = (record.stamp.wall(), record.listed == Some(frame));
    match saved {
        Ok((width, height, format)) => {
            COUNTS[SAVED].fetch_add(1, Relaxed);
            TOTAL.fetch_add(1, Relaxed);
            tracing::info!(
                frame,
                wall = %wall,
                path = %path.display(),
                width,
                height,
                format,
                listed,
                "sighting saved: the picture of this presented frame, before the counter and the menu"
            );
        }
        Err(why) => {
            COUNTS[FAILED].fetch_add(1, Relaxed);
            tracing::warn!(frame, wall = %wall, path = %path.display(), why, "sighting not saved");
        }
    }
}

/// Writes the read back picture to `path`; its width, height and format.
fn save(
    path: &Path,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> Result<(u32, u32, i32), String> {
    let f = footprint.Footprint;
    let (width, height, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let Some(bytes) = texel_bytes(f.Format.0).filter(|_| width > 0 && height > 0) else {
        return Err(format!("a {width}x{height} picture of format {} is not one we save", f.Format.0));
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (the present's list was waited for); the
    // mapping spans the footprint's rows, the last one without its padding.
    unsafe {
        buffer.Map(0, None, Some(&mut data)).map_err(|e| format!("the read back was not mapped: {e}"))?;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (height - 1) + width * bytes);
        let written = write(path, f.Format.0, width, height, pitch, rows);
        buffer.Unmap(0, None);
        written?;
    }
    Ok((f.Width, f.Height, f.Format.0))
}

/// Writes a back buffer's rows (`pitch` bytes apart) to `path` as a PNG.
fn write(path: &Path, format: i32, width: usize, height: usize, pitch: usize, rows: &[u8]) -> Result<(), String> {
    let raw = rgb_rows(format, width, height, pitch, rows).ok_or("the read back does not hold the picture")?;
    std::fs::write(path, crate::shot::png(width as u32, height as u32, &raw)).map_err(|e| e.to_string())
}

const RGBA8: i32 = DXGI_FORMAT_R8G8B8A8_UNORM.0;
const RGBA8_SRGB: i32 = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB.0;
const BGRA8: i32 = DXGI_FORMAT_B8G8R8A8_UNORM.0;
const BGRA8_SRGB: i32 = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB.0;
const RGB10: i32 = DXGI_FORMAT_R10G10B10A2_UNORM.0;
const HALF: i32 = DXGI_FORMAT_R16G16B16A16_FLOAT.0;

/// Bytes a texel of a back buffer takes (the formats a window is made in,
/// `crate::host`'s `swap_format`); `None` for any other format.
fn texel_bytes(format: i32) -> Option<usize> {
    match format {
        RGBA8 | RGBA8_SRGB | BGRA8 | BGRA8_SRGB | RGB10 => Some(4),
        HALF => Some(8),
        _ => None,
    }
}

/// A back buffer's rows (`pitch` bytes apart) as a PNG's 8-bit RGB rows,
/// each after a filter byte 0. 8-bit pictures as they are; 10-bit ones
/// rounded to 8; a float picture (linear, 1.0 white) clamped and encoded
/// as sRGB. `None`: not such a format, or `rows` is too short.
fn rgb_rows(format: i32, width: usize, height: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let bytes = texel_bytes(format)?;
    if width == 0 || height == 0 || pitch < width * bytes || rows.len() < pitch * (height - 1) + width * bytes {
        return None;
    }
    let mut raw = Vec::with_capacity((width * 3 + 1) * height);
    for y in 0..height {
        raw.push(0);
        for t in rows[y * pitch..][..width * bytes].chunks_exact(bytes) {
            raw.extend(match format {
                RGBA8 | RGBA8_SRGB => [t[0], t[1], t[2]],
                BGRA8 | BGRA8_SRGB => [t[2], t[1], t[0]],
                RGB10 => {
                    let word = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                    [0, 10, 20].map(|shift| (((word >> shift & 0x3ff) * 255 + 511) / 1023) as u8)
                }
                _ => [0, 2, 4].map(|at| srgb(crate::primitive::half_to_f32(u16::from_le_bytes([t[at], t[at + 1]])))),
            });
        }
    }
    Some(raw)
}

/// A linear value as an 8-bit sRGB one (a NaN is black).
fn srgb(linear: f32) -> u8 {
    let v = if linear.is_nan() { 0.0 } else { linear.clamp(0.0, 1.0) };
    let encoded = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (encoded * 255.0).round() as u8
}

/// Whether the operations recorded for `frame` are listed for a sighting
/// (one atomic load).
#[cfg(feature = "diagnostics")]
pub(crate) fn listing(frame: u64) -> bool {
    ARMING.listing(frame)
}

/// The file the listing of `frame` goes to, if a sighting lists it.
#[cfg(feature = "diagnostics")]
pub(crate) fn ops_file(frame: u64) -> Option<PathBuf> {
    let record = record().filter(|r| r.listed == Some(frame))?;
    Some(FOLDER.get()?.join(ops_name(&record.stamp, frame)))
}

/// Whether the targets of `frame` are noted and dumped for a sighting
/// (one atomic load).
#[cfg(feature = "diagnostics")]
pub(crate) fn dumping(frame: u64) -> bool {
    ARMING.dumping(frame)
}

/// The folder the target dumps of `frame` go to, if a sighting dumps them.
#[cfg(feature = "diagnostics")]
pub(crate) fn targets_folder(frame: u64) -> Option<PathBuf> {
    let record = record().filter(|r| r.targets && r.listed == Some(frame) && ARMING.dumping(frame))?;
    Some(FOLDER.get()?.join(targets_name(&record.stamp, frame)))
}

/// The counters line, in the 5 s in which a sighting was asked for or
/// taken (`None` otherwise: a run without a press says nothing).
pub(crate) fn line() -> Option<String> {
    let counts = [ASKED, SAVED, FAILED, LISTED].map(|i| COUNTS[i].swap(0, Relaxed));
    counts.iter().any(|&c| c > 0).then(|| text(counts, TOTAL.load(Relaxed)))
}

/// [`line`]'s text from the counters.
fn text([asked, saved, failed, listed]: [u64; 4], total: u64) -> String {
    format!(
        "sightings (F9; VICTORY_SIGHTING=0 leaves them out): asked for in 5 s {asked}, pictures saved {saved}, not \
         saved {failed}, frames listed {listed}; pictures saved since the start {total}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_are_civil_dates_in_local_time() {
        let at = |unix, offset| {
            let s = Stamp::of(unix, offset);
            (s.stem(), s.wall())
        };
        assert_eq!(at(0, 0), ("19700101-000000".to_owned(), "1970-01-01 00:00:00 +00:00".to_owned()));
        // 2026-12-01 13:35:07 UTC, seen an hour east of it.
        assert_eq!(at(1_796_132_107, 3600), ("20261201-143507".to_owned(), "2026-12-01 14:35:07 +01:00".to_owned()));
        // A leap day, and the last second before it.
        assert_eq!(at(1_835_395_200, 0).0, "20280229-000000");
        assert_eq!(at(1_835_395_199, 0).0, "20280228-235959");
        // West of UTC the date can be the day before; half hours show.
        assert_eq!(at(1_796_083_200, -12_600), ("20261130-203000".to_owned(), "2026-11-30 20:30:00 -03:30".to_owned()));
        // Before 1970 too (a clock that was never set).
        assert_eq!(at(-1, 0).0, "19691231-235959");
        // A century year that is not a leap year, and one that is.
        assert_eq!(at(4_107_542_400, 0).0, "21000301-000000");
        assert_eq!(at(951_782_400, 0).0, "20000229-000000");
    }

    #[test]
    fn names_hold_date_time_and_frame_and_stay_in_the_folder() {
        let stamp = Stamp::of(1_796_132_107, 3600);
        assert_eq!(picture_name(&stamp, 1234), "20261201-143507-f0001234.png");
        assert_eq!(ops_name(&stamp, 1235), "20261201-143507-f0001235-ops.txt");
        assert_eq!(targets_name(&stamp, 1235), "20261201-143507-f0001235-targets");
        // Frames of one sighting sort in order; a long run's numbers fit.
        assert!(picture_name(&stamp, 999) < picture_name(&stamp, 1000));
        assert_eq!(picture_name(&stamp, 123_456_789), "20261201-143507-f123456789.png");
        // Whatever the clock and the frame: one plain component, so a
        // file is never outside the folder.
        let folder = folder_for(None, Path::new("/data"));
        assert_eq!(folder, Path::new("/data/sightings"));
        for stamp in [stamp, Stamp::of(i64::MIN / 4, -86_399), Stamp::of(i64::MAX / 4, 86_399)] {
            for frame in [0, 1, u64::MAX] {
                for name in [picture_name(&stamp, frame), ops_name(&stamp, frame), targets_name(&stamp, frame)] {
                    assert!(name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.'), "{name}");
                    assert!(!name.starts_with('.') && !name.contains(".."), "{name}");
                    assert_eq!(folder.join(&name).parent(), Some(folder.as_path()), "{name}");
                }
            }
        }
    }

    #[test]
    fn a_run_folder_takes_the_sightings_before_the_data_directory() {
        assert_eq!(folder_for(None, Path::new("/home/u/victory-native/data")), Path::new("/home/u/victory-native/data/sightings"));
        assert_eq!(
            folder_for(Some("/home/u/repro/run-1".into()), Path::new("/home/u/victory-native/data")),
            Path::new("/home/u/repro/run-1/sightings")
        );
    }

    #[test]
    fn f9_is_a_key_in_every_build_and_f10_with_diagnostics() {
        for diagnostics in [false, true] {
            assert_eq!(held_bit(VK_F9, diagnostics), HELD_F9);
            assert_eq!(held_bit(VK_F10, diagnostics), if diagnostics { HELD_F10 } else { 0 });
            // F1 is the settings menu's; the rest are the title's.
            for vk in (0..=255u8).filter(|&vk| vk != VK_F9 && vk != VK_F10) {
                assert_eq!(held_bit(vk, diagnostics), 0, "{vk:#x}");
            }
        }
        assert_eq!(asked_by(0), 0);
        assert_eq!(asked_by(HELD_F9), PICTURE);
        assert_eq!(asked_by(HELD_F10), PICTURE | TARGETS);
        assert_eq!(asked_by(HELD_F9 | HELD_F10), PICTURE | TARGETS);
    }

    #[test]
    fn a_key_held_down_is_one_press() {
        let held = Held(AtomicU8::new(0));
        assert_eq!(held.step(0), 0);
        assert_eq!(held.step(HELD_F9), HELD_F9);
        // Held over the next polls (8 ms apart): nothing more.
        assert_eq!(held.step(HELD_F9), 0);
        assert_eq!(held.step(HELD_F9), 0);
        // The other key pressed while the first is held: that one only.
        assert_eq!(held.step(HELD_F9 | HELD_F10), HELD_F10);
        assert_eq!(held.step(HELD_F10), 0);
        // Let go and pressed again: a press again.
        assert_eq!(held.step(0), 0);
        assert_eq!(held.step(HELD_F9), HELD_F9);
    }

    /// What the present path asks of `arming` at `frame`.
    fn asks(arming: &Arming, frame: u64) -> (bool, bool, bool) {
        (arming.shot(frame), arming.listing(frame), arming.dumping(frame))
    }

    #[test]
    fn nothing_is_armed_until_a_key_is_pressed() {
        let arming = Arming::new();
        for frame in [0, 1, 2, 1000, u64::MAX - 1] {
            for diagnostics in [false, true] {
                assert_eq!(arming.presenting(frame, diagnostics), None);
            }
            assert_eq!(asks(&arming, frame), (false, false, false), "{frame}");
        }
    }

    #[test]
    fn without_diagnostics_a_press_saves_the_frame_presented_next_and_no_more() {
        let arming = Arming::new();
        arming.ask(PICTURE | TARGETS);
        // Not until a present: frame 99 was shown before the press.
        assert_eq!(asks(&arming, 99), (false, false, false));
        assert_eq!(arming.presenting(100, false), Some(Armed { listed: None, targets: false }));
        assert_eq!(asks(&arming, 100), (true, false, false));
        arming.took();
        for frame in 100..104 {
            assert_eq!(arming.presenting(frame, false), None);
            assert_eq!(asks(&arming, frame), (false, false, false), "{frame}");
        }
    }

    #[test]
    fn with_diagnostics_the_next_frame_is_listed_and_its_picture_saved() {
        let arming = Arming::new();
        arming.ask(PICTURE);
        assert_eq!(arming.presenting(100, true), Some(Armed { listed: Some(101), targets: false }));
        // Frame 100 is shown now: its picture, no listing (its recording
        // began before the press).
        assert_eq!(asks(&arming, 100), (true, false, false));
        arming.took();
        // Frame 101 is recorded from here on: listed whole, no targets.
        assert_eq!(asks(&arming, 101), (true, true, false));
        assert_eq!(arming.presenting(101, true), None);
        assert_eq!(asks(&arming, 101), (true, true, false));
        arming.took();
        // And that is all.
        for frame in 102..106 {
            assert_eq!(arming.presenting(frame, true), None);
            assert_eq!(asks(&arming, frame), (false, false, false), "{frame}");
        }
    }

    #[test]
    fn f10_dumps_the_listed_frames_targets() {
        let arming = Arming::new();
        // F9 and F10 before the same present are one sighting with targets.
        arming.ask(PICTURE);
        arming.ask(PICTURE | TARGETS);
        assert_eq!(arming.presenting(7, true), Some(Armed { listed: Some(8), targets: true }));
        assert_eq!(asks(&arming, 7), (true, false, false));
        arming.took();
        assert_eq!(asks(&arming, 8), (true, true, true));
        // A later F9 lists another frame; no targets are dumped for it.
        arming.took();
        arming.ask(PICTURE);
        assert_eq!(arming.presenting(20, true), Some(Armed { listed: Some(21), targets: false }));
        assert_eq!(asks(&arming, 21), (true, true, false));
        assert!(!arming.listing(8));
    }

    #[test]
    fn a_press_while_a_listed_frame_is_recorded_changes_nothing() {
        let arming = Arming::new();
        arming.ask(PICTURE);
        assert_eq!(arming.presenting(50, true), Some(Armed { listed: Some(51), targets: false }));
        arming.took();
        // Pressed again (F10) while frame 51 is recorded: at its present
        // the press is dropped, and frame 51 stays listed without targets.
        arming.ask(PICTURE | TARGETS);
        assert_eq!(arming.presenting(51, true), None);
        assert_eq!(asks(&arming, 51), (true, true, false));
        arming.took();
        assert_eq!(asks(&arming, 52), (false, false, false));
        assert_eq!(arming.presenting(52, true), None);
        // The next press counts again.
        arming.ask(PICTURE | TARGETS);
        assert_eq!(arming.presenting(52, true), Some(Armed { listed: Some(53), targets: true }));
        assert_eq!(asks(&arming, 53), (true, true, true));
    }

    #[test]
    fn a_picture_stays_owed_until_a_frame_is_shown() {
        let arming = Arming::new();
        arming.ask(PICTURE);
        assert_eq!(arming.presenting(10, false), Some(Armed { listed: None, targets: false }));
        // Frame 10's present showed nothing (no plane): frame 11 is saved.
        assert_eq!(arming.presenting(11, false), None);
        assert!(arming.shot(11));
        arming.took();
        assert!(!arming.shot(11) && !arming.shot(12));
    }

    #[test]
    fn back_buffers_become_rgb_rows() {
        // Two texels a row, a pitch with padding, two rows.
        let rows = [1, 2, 3, 255, 4, 5, 6, 255, 99, 99, 7, 8, 9, 255, 10, 11, 12, 255];
        let rgb = vec![0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12];
        let bgr = vec![0, 3, 2, 1, 6, 5, 4, 0, 9, 8, 7, 12, 11, 10];
        for format in [RGBA8, RGBA8_SRGB] {
            assert_eq!(rgb_rows(format, 2, 2, 10, &rows), Some(rgb.clone()));
        }
        for format in [BGRA8, BGRA8_SRGB] {
            assert_eq!(rgb_rows(format, 2, 2, 10, &rows), Some(bgr.clone()));
        }
        // 10 bits a channel, red in the low bits: full, half, none.
        let word = (1023u32 | 512 << 10 | 3 << 30).to_le_bytes();
        assert_eq!(rgb_rows(RGB10, 1, 1, 4, &word), Some(vec![0, 255, 128, 0]));
        // Half floats, linear: 1.0, 0.5 and a value over white (and alpha).
        let half = [0x00, 0x3c, 0x00, 0x38, 0x00, 0x44, 0x00, 0x3c];
        assert_eq!(rgb_rows(HALF, 1, 1, 8, &half), Some(vec![0, 255, 188, 255]));
        assert_eq!(srgb(f32::NAN), 0);
        assert_eq!(srgb(-1.0), 0);
        // Not a window's format; rows that do not hold the picture.
        assert_eq!(rgb_rows(DXGI_FORMAT_R32G32B32A32_FLOAT.0, 1, 1, 16, &[0; 16]), None);
        assert_eq!(rgb_rows(RGBA8, 2, 2, 10, &rows[..17]), None);
        assert_eq!(rgb_rows(RGBA8, 2, 2, 7, &rows), None);
        assert_eq!(rgb_rows(RGBA8, 0, 2, 8, &rows), None);
    }

    #[test]
    fn a_picture_is_written_into_the_sightings_folder_as_a_png() {
        let data = tempfile::tempdir().unwrap();
        let folder = folder_for(None, data.path());
        let path = folder.join(picture_name(&Stamp::of(1_796_132_107, 3600), 321));
        let rows = [10, 20, 30, 255, 40, 50, 60, 255];
        // The folder is made at the press, not before: without it nothing
        // is written, and the failure is said.
        assert!(write(&path, BGRA8, 2, 1, 8, &rows).is_err());
        assert!(std::fs::read_dir(data.path()).unwrap().next().is_none());
        std::fs::create_dir_all(&folder).unwrap();
        assert_eq!(write(&path, BGRA8, 2, 1, 8, &rows), Ok(()));
        let png = std::fs::read(data.path().join("sightings/20261201-143507-f0000321.png")).unwrap();
        assert_eq!(png, crate::shot::png(2, 1, &[0, 30, 20, 10, 60, 50, 40]));
        // Rows that do not hold the picture: no file.
        let other = folder.join(picture_name(&Stamp::of(0, 0), 1));
        assert!(write(&other, BGRA8, 2, 2, 8, &rows).is_err());
        assert!(!other.exists());
    }

    #[test]
    fn the_line_names_the_key_and_the_counts() {
        assert_eq!(
            text([2, 3, 1, 2], 9),
            "sightings (F9; VICTORY_SIGHTING=0 leaves them out): asked for in 5 s 2, pictures saved 3, not saved 1, \
             frames listed 2; pictures saved since the start 9"
        );
    }
}
