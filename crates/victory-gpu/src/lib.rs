//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees; with
//! diagnostics, `replay` captures frames and replays them. Planned:
//! `present` (swap chain).

// The `windows` crate's D3D12 and DXGI bindings, generated for Linux.
#[cfg(not(windows))]
extern crate victory_windows as windows;

mod ambient;
mod cache_rooms;
mod bound_slots;
// Card time stamps at our sends (`VICTORY_CARD_STAMPS=1`, diagnostics).
mod card_stamp;
#[cfg(feature = "diagnostics")]
mod capture;
pub mod console;
#[cfg(feature = "diagnostics")]
mod copystat;
pub mod descriptor;
pub mod device;
mod draw;
#[cfg(feature = "diagnostics")]
mod draw_probe;
pub mod dxgi;
pub mod fence;
mod feedback;
mod filled;
mod fps_overlay;
#[cfg(feature = "diagnostics")]
mod geo_lag;
pub mod frame;
mod host;
pub mod host_rt;
#[cfg(feature = "diagnostics")]
mod host_rt_light;
#[cfg(feature = "diagnostics")]
mod host_rt_lookup;
mod host_rt_probes;
mod indirect;
#[cfg(windows)]
mod inplace;
// The rings and submissions are kept in diagnostics builds only.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod launches;
mod keep;
mod levels;
#[cfg(not(windows))]
pub mod linux;
pub mod list;
pub mod object;
pub mod pipeline;
mod present;
mod primitive;
pub mod query;
pub mod queue;
mod relook;
#[cfg(feature = "diagnostics")]
pub mod replay;
pub mod resource;
mod room;
pub mod root;
mod sampler;
pub mod shader_cache;
mod memory;
// The settings menu (F1): its keys come from victory-hle's `gameinput`.
pub mod menu;
mod ped_watch;
mod pick_fresh;
mod popout;
mod shadow;
pub mod signature;
mod slot_now;
#[cfg(feature = "diagnostics")]
mod slot_trace;
#[cfg(feature = "diagnostics")]
mod stale_probe;
mod stall;
mod standin;
mod swap;
mod texture;
#[cfg(feature = "diagnostics")]
mod title_race;
mod vram;
mod wait_order;
mod watch;

/// The program's name as the user sees it: the window's title and caption,
/// and (Linux) the app id the compositor knows the window by.
pub(crate) const APP_NAME: &str = "VIctory";

pub use host::on_failure;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
pub use watch::{
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_written, title_writes_begin, title_writes_end,
    title_writes_tracked, kernel_will_write, geometry_check_on, files_wrote, file_read_faulted, file_reads_begin,
    file_reads_end,
};
