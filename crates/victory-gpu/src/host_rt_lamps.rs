//! The lamp shadow tracer's and the laser's side of the host
//! (`VICTORY_HOST_RT_LAMPS=shadows,laser`, with `VICTORY_HOST_RT=probes`;
//! `victory_shader::splice::lamps`): a child of `host_rt_probes`, whose
//! binding, counts and read-back of the committed hits serve every
//! spliced view.
//!
//! Each of the two programs traces one top level: the lamp shadow tracer
//! `559d9f0184e15fe3` its view [`SHADOW_VIEW`] (the title's t353), the
//! laser's `32ed072b9f845048` its view [`LASER_VIEW`] (t354). They are
//! bound as the irradiance cache shadow trace's views are, bind at
//! submission included: no say in the probes' light, the previous top
//! level not stretched, and given whatever order the title's newest build
//! gives its instances (both read only whether a ray hit and how far:
//! `super::reads_instances` is false for them). A view given none leaves
//! its rays unoccluded, as without the switch.
//!
//! Each is counted on a line of its own every 5 s while it dispatches
//! ([`dispatched`]): its dispatches, its view's binds by what they were
//! given, what those left to the submission were given there, and
//! (diagnostics builds) the committed hits, the rays traced and the rays
//! asked.

use super::{COUNTS, REPORT};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use victory_shader::splice::Spliced;
use victory_shader::splice::lamps::{LAMP_SHADOWS_PROGRAM, LASER_PROGRAM};

/// The lamp shadow tracer's view (t353) and the laser's (t354).
pub(crate) const SHADOW_VIEW: usize = LAMP_SHADOWS_PROGRAM.first_view as usize;
pub(crate) const LASER_VIEW: usize = LASER_PROGRAM.first_view as usize;

/// One of the family's tracers: its dispatches since its line, and when
/// that was.
struct Tracer {
    dispatches: AtomicU64,
    last: Mutex<Option<Instant>>,
}

static SHADOWS: Tracer = Tracer { dispatches: AtomicU64::new(0), last: Mutex::new(None) };
static LASER: Tracer = Tracer { dispatches: AtomicU64::new(0), last: Mutex::new(None) };

/// A dispatch of spliced program `p` of this family: counted, and its line
/// every 5 s.
pub(crate) fn dispatched(p: &'static Spliced) {
    let laser = std::ptr::eq(p, &LASER_PROGRAM);
    let (tracer, k) = if laser { (&LASER, LASER_VIEW) } else { (&SHADOWS, SHADOW_VIEW) };
    tracer.dispatches.fetch_add(1, Relaxed);
    let mut last = tracer.last.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(was) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(was) < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let counts = taken(tracer, k);
    if laser {
        tracing::info!(
            dispatches = counts.dispatches,
            view = %counts.view,
            at_submission = %counts.at_submission,
            hits = counts.hits,
            rays_traced = counts.rays_traced,
            rays_asked = counts.rays_asked,
            "host rt laser: spliced laser tracer 32ed072b9f845048 dispatches (VICTORY_HOST_RT_LAMPS=laser; its view \
             t354, as on the probes line: binds addressed/given the host top level named there/given the previous \
             one/never built/not submitted yet/retired/invalid/of the previous ones given older than usual/none as \
             the previous one's instances are ordered otherwise/left to their list's submission; of those left to \
             the submission, given there the one named there at the record/a newer one named there since/the \
             previous one (whatever order the title's newest build gives its instances: only the nearest hit's \
             distance is read)/none/with the one named there at the record then still not submitted/with another \
             named there since the record; the committed hits (lasers that end on a surface, diagnostics builds), \
             the rays traced (a walk begun on a top level given) and asked (a query reached), from the probes \
             line's copies)"
        );
    } else {
        tracing::info!(
            dispatches = counts.dispatches,
            view = %counts.view,
            at_submission = %counts.at_submission,
            hits = counts.hits,
            rays_traced = counts.rays_traced,
            rays_asked = counts.rays_asked,
            "host rt lamp shadows: spliced lamp shadow tracer 559d9f0184e15fe3 dispatches \
             (VICTORY_HOST_RT_LAMPS=shadows; its view t353, as on the probes line: binds addressed/given the host \
             top level named there/given the previous one/never built/not submitted yet/retired/invalid/of the \
             previous ones given older than usual/none as the previous one's instances are ordered otherwise/left \
             to their list's submission; of those left to the submission, given there the one named there at the \
             record/a newer one named there since/the previous one (whatever order the title's newest build gives \
             its instances: only hit or miss and the hit's distance are read)/none/with the one named there at the \
             record then still not submitted/with another named there since the record; the committed hits (rays \
             in shadow, diagnostics builds), the rays traced (a walk begun on a top level given) and asked (a \
             query reached), from the probes line's copies)"
        );
    }
}

/// What a line says, taken (and zeroed) from the counts of view `k`.
struct Taken {
    dispatches: u64,
    view: String,
    at_submission: String,
    hits: u64,
    rays_traced: u64,
    rays_asked: u64,
}

fn taken(tracer: &Tracer, k: usize) -> Taken {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let join = |n: &[u64]| n.iter().map(u64::to_string).collect::<Vec<_>>().join("/");
    Taken {
        dispatches: take(&tracer.dispatches),
        view: join(&COUNTS.binds[k].each_ref().map(take)),
        at_submission: join(&COUNTS.at_submission[k].each_ref().map(take)),
        hits: take(&COUNTS.hits[k]),
        rays_traced: take(&COUNTS.rays[0][k]),
        rays_asked: take(&COUNTS.rays[1][k]),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        AT_KINDS, AT_NONE, AtSubmission, Fill, KINDS, Miss, RTAS_DIMENSION, Resolved, Taken as Given, VIEWS, View,
        bind_in, probe_view, reads_instances, tally,
    };
    use super::*;

    /// A title view of a ray tracing structure at `at`.
    fn view(at: u64) -> View {
        let mut d = [0u32; 10];
        d[1] = RTAS_DIMENSION;
        d[4] = at as u32;
        d[5] = (at >> 32) as u32;
        View::Shader(0, Some(d))
    }

    /// The family's views are counted on their own, asked without
    /// stretching and without the instances' order (only hit or miss and a
    /// distance are read), and have no say in the probes' light; a line
    /// takes its view's counts and leaves the others'.
    #[test]
    fn the_lamp_tracers_binds_are_counted_apart() {
        assert_eq!([SHADOW_VIEW, LASER_VIEW], [15, 16]);
        assert!(SHADOW_VIEW < VIEWS && LASER_VIEW < VIEWS);
        for k in [SHADOW_VIEW, LASER_VIEW] {
            assert!(!probe_view(k) && !reads_instances(k));
        }
        let v = view(0x5200);
        let k = SHADOW_VIEW;
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let other = COUNTS.binds[LASER_VIEW].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 44, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Err(Miss::NotSubmitted)
        });
        assert_eq!((host, asked), (None, Some((0x5200, false))));
        assert_eq!(bind_in(1 << 44, k, Some(&v), |_, _| Ok((0x8_0000, Given::Now))), Some(0x8_0000));
        assert_eq!(bind_in(1 << 44, k, Some(&v), |_, _| Ok((0x8_0000, Given::Deferred(1 << 16)))), Some(0x8_0000));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [3, 1, 0, 0, 1, 0, 0, 0, 0, 1]);
        assert_eq!(added.len(), KINDS);
        let fill = Fill {
            address: 0x7100_0000,
            gpu: 0x9100_0000,
            len: 1 << 16,
            stretch: false,
            ordered: false,
            view: k,
            pending: None,
            frame: 0,
        };
        let none =
            Resolved { given: AtSubmission::None(Miss::NotSubmitted), source: None, later: false, replaced: false };
        let at_before = COUNTS.at_submission[k][AT_NONE].load(Relaxed);
        assert_eq!(tally(&[(fill, none)]), None);
        assert_eq!(COUNTS.at_submission[k][AT_NONE].load(Relaxed), at_before + 1);
        // The line's counts: this view's, zeroed; the laser's left alone.
        let tracer = Tracer { dispatches: AtomicU64::new(7), last: Mutex::new(None) };
        COUNTS.hits[k].fetch_add(5, Relaxed);
        let line = taken(&tracer, k);
        assert_eq!(line.dispatches, 7);
        assert_eq!(line.view.split('/').count(), KINDS);
        assert_eq!(line.at_submission.split('/').count(), AT_KINDS);
        assert!(line.hits >= 5);
        assert_eq!(tracer.dispatches.load(Relaxed), 0);
        assert!(COUNTS.binds[k].iter().all(|a| a.load(Relaxed) == 0));
        assert_eq!(COUNTS.binds[LASER_VIEW].each_ref().map(|a| a.load(Relaxed)), other);
    }
}
