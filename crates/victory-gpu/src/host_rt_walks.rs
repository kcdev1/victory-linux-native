//! The distant sun family's other walks on the host's side
//! (`VICTORY_HOST_RT_WALKS`, with `VICTORY_HOST_RT=probes`;
//! `victory_shader::splice::walks`): a child of `host_rt_probes`, whose
//! binding, counts and read-back of the committed hits serve every
//! spliced view.
//!
//! The temporal upsample trace `17829ac71aab4e8d` (`upsample`) traces two
//! top levels, as the sun trace does: its views 24 (the title's t356, walk
//! U2) and 25 (t355, walk U1). They are bound as the sun trace's views
//! are, bind at submission included: no say in the probes' light, the
//! previous top level not stretched, and given whatever order the title's
//! newest build gives its instances (the walks read whether a ray hit, the
//! hit's distance, and of the hit's instance only what the host instance
//! itself holds: `super::reads_instances` is false for them). A view given
//! none leaves its rays unoccluded, as without the switch.
//!
//! The leak plug trace `e8c962358d862e3f` (`leak`) traces three: its views
//! 26 (t357, the far walk L0), 27 (t356, walks L2, L4) and 28 (t355, walks
//! L1, L3), bound the same way (only hit or miss and a distance are read).
//!
//! The leak plug upsample trace `afeea48bbb9913ad` (`leakup`) likewise:
//! views 29 (t357, F0), 30 (t356, F2) and 31 (t355, F1).
//!
//! Each program is counted on a line of its own every 5 s while it
//! dispatches ([`dispatched`]): its dispatches, per view its binds by what
//! they were given and what those left to the submission were given
//! there, and (diagnostics builds) per view the committed hits, the rays
//! traced and asked, and those that met a candidate facing front and back.

use super::{COUNTS, REPORT};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use victory_shader::splice::Spliced;
use victory_shader::splice::walks::{LEAK_PROGRAM, LEAK_UPSAMPLE_PROGRAM, UPSAMPLE_PROGRAM};

/// The upsample trace's views: t356 (walk U2), t355 (walk U1).
pub(crate) const UPSAMPLE_VIEWS: [usize; 2] =
    [UPSAMPLE_PROGRAM.first_view as usize, UPSAMPLE_PROGRAM.first_view as usize + 1];

/// One of the family's tracers: its dispatches since its line, and when
/// that was.
struct Tracer {
    dispatches: AtomicU64,
    last: Mutex<Option<Instant>>,
}

/// The leak plug trace's views: t357 (walk L0), t356 (walks L2, L4), t355
/// (walks L1, L3).
pub(crate) const LEAK_VIEWS: [usize; 3] =
    [LEAK_PROGRAM.first_view as usize, LEAK_PROGRAM.first_view as usize + 1, LEAK_PROGRAM.first_view as usize + 2];

static UPSAMPLE: Tracer = Tracer { dispatches: AtomicU64::new(0), last: Mutex::new(None) };
static LEAK: Tracer = Tracer { dispatches: AtomicU64::new(0), last: Mutex::new(None) };

/// The leak plug upsample trace's views: t357 (walk F0), t356 (walk F2),
/// t355 (walk F1).
pub(crate) const LEAKUP_VIEWS: [usize; 3] = [
    LEAK_UPSAMPLE_PROGRAM.first_view as usize,
    LEAK_UPSAMPLE_PROGRAM.first_view as usize + 1,
    LEAK_UPSAMPLE_PROGRAM.first_view as usize + 2,
];

static LEAKUP: Tracer = Tracer { dispatches: AtomicU64::new(0), last: Mutex::new(None) };

/// A dispatch of spliced program `p` of this family: counted, and its line
/// every 5 s.
pub(crate) fn dispatched(p: &'static Spliced) {
    let tracer = if std::ptr::eq(p, &UPSAMPLE_PROGRAM) {
        &UPSAMPLE
    } else if std::ptr::eq(p, &LEAK_PROGRAM) {
        &LEAK
    } else if std::ptr::eq(p, &LEAK_UPSAMPLE_PROGRAM) {
        &LEAKUP
    } else {
        return;
    };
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
    if std::ptr::eq(p, &LEAK_UPSAMPLE_PROGRAM) {
        let c = taken(tracer, &LEAKUP_VIEWS);
        tracing::info!(
            dispatches = c.dispatches,
            far = %c.views[0],
            main = %c.views[1],
            field = %c.views[2],
            far_at_submission = %c.at_submission[0],
            main_at_submission = %c.at_submission[1],
            field_at_submission = %c.at_submission[2],
            hits = %c.hits,
            rays_traced = %c.rays_traced,
            rays_asked = %c.rays_asked,
            rays_met_front = %c.met_front,
            rays_met_back = %c.met_back,
            "host rt walks leakup: spliced distant sun leak plug upsample trace afeea48bbb9913ad dispatches \
             (VICTORY_HOST_RT_WALKS=leakup; per view t357 far (walk F0), t356 main (walk F2), t355 near field (walk \
             F1), counted as on the host rt walks leak line)"
        );
        return;
    }
    if std::ptr::eq(p, &LEAK_PROGRAM) {
        let c = taken(tracer, &LEAK_VIEWS);
        tracing::info!(
            dispatches = c.dispatches,
            far = %c.views[0],
            main = %c.views[1],
            field = %c.views[2],
            far_at_submission = %c.at_submission[0],
            main_at_submission = %c.at_submission[1],
            field_at_submission = %c.at_submission[2],
            hits = %c.hits,
            rays_traced = %c.rays_traced,
            rays_asked = %c.rays_asked,
            rays_met_front = %c.met_front,
            rays_met_back = %c.met_back,
            "host rt walks leak: spliced distant sun leak plug trace e8c962358d862e3f dispatches \
             (VICTORY_HOST_RT_WALKS=leak; per view t357 far (walk L0), t356 main (walks L2, L4), t355 near field \
             (walks L1, L3), as on the probes line: binds addressed/given the host top level named there/given the \
             previous one/never built/not submitted yet/retired/invalid/of the previous ones given older than \
             usual/none as the previous one's instances are ordered otherwise/left to their list's submission; of \
             those left to the submission, given there the one named there at the record/a newer one named there \
             since/the previous one (whatever order the title's newest build gives its instances)/none/with the one \
             named there at the record then still not submitted/with another named there since the record; per view \
             far/main/field the committed hits (rays that met an occluder, diagnostics builds), the rays traced (a \
             walk begun on a top level given) and asked (a query reached), from the probes line's copies, and those \
             that met a candidate (a triangle not opaque, which the title's candidate code and alpha test see; none \
             on the far view, whose walk culls them) facing front and back)"
        );
        return;
    }
    let c = taken(tracer, &UPSAMPLE_VIEWS);
    tracing::info!(
        dispatches = c.dispatches,
        main = %c.views[0],
        field = %c.views[1],
        main_at_submission = %c.at_submission[0],
        field_at_submission = %c.at_submission[1],
        hits = %c.hits,
        rays_traced = %c.rays_traced,
        rays_asked = %c.rays_asked,
        rays_met_front = %c.met_front,
        rays_met_back = %c.met_back,
        "host rt walks upsample: spliced distant sun temporal upsample trace 17829ac71aab4e8d dispatches \
         (VICTORY_HOST_RT_WALKS=upsample; per view t356 main (walk U2), t355 near field (walk U1), as on the \
         probes line: binds addressed/given the host top level named there/given the previous one/never \
         built/not submitted yet/retired/invalid/of the previous ones given older than usual/none as the previous \
         one's instances are ordered otherwise/left to their list's submission; of those left to the submission, \
         given there the one named there at the record/a newer one named there since/the previous one (whatever \
         order the title's newest build gives its instances)/none/with the one named there at the record then \
         still not submitted/with another named there since the record; per view main/field the committed hits \
         (rays toward the sun that met an occluder, diagnostics builds), the rays traced (a walk begun on a top \
         level given) and asked (a query reached), from the probes line's copies, and those that met a candidate \
         (a triangle not opaque, which the title's candidate code and alpha test see) facing front and back)"
    );
}

/// What a line says, taken (and zeroed) from the counts of its views.
struct Taken {
    dispatches: u64,
    views: Vec<String>,
    at_submission: Vec<String>,
    hits: String,
    rays_traced: String,
    rays_asked: String,
    met_front: String,
    met_back: String,
}

fn taken(tracer: &Tracer, views: &[usize]) -> Taken {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let join = |n: &[u64]| n.iter().map(u64::to_string).collect::<Vec<_>>().join("/");
    let per = |a: &[AtomicU64]| join(&views.iter().map(|&k| take(&a[k])).collect::<Vec<_>>());
    Taken {
        dispatches: take(&tracer.dispatches),
        views: views.iter().map(|&k| join(&COUNTS.binds[k].each_ref().map(take))).collect(),
        at_submission: views.iter().map(|&k| join(&COUNTS.at_submission[k].each_ref().map(take))).collect(),
        hits: per(&COUNTS.hits),
        rays_traced: per(&COUNTS.rays[0]),
        rays_asked: per(&COUNTS.rays[1]),
        met_front: per(&COUNTS.faces[0]),
        met_back: per(&COUNTS.faces[1]),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AT_KINDS, KINDS, Miss, RTAS_DIMENSION, VIEWS, View, bind_in, probe_view, reads_instances};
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
    /// stretching and without the instances' order, and have no say in the
    /// probes' light; a line takes its views' counts and leaves the others'.
    #[test]
    fn the_upsample_traces_binds_are_counted_apart() {
        assert_eq!(UPSAMPLE_VIEWS, [24, 25]);
        assert_eq!(LEAK_VIEWS, [26, 27, 28]);
        assert_eq!(LEAKUP_VIEWS, [29, 30, 31]);
        for k in UPSAMPLE_VIEWS.into_iter().chain(LEAK_VIEWS).chain(LEAKUP_VIEWS) {
            assert!(k < VIEWS && !probe_view(k) && !reads_instances(k));
        }
        let v = view(0x5200);
        let k = UPSAMPLE_VIEWS[1];
        let before = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let mut asked = None;
        let host = bind_in(1 << 44, k, Some(&v), |title, stretch| {
            asked = Some((title, stretch));
            Err(Miss::NotSubmitted)
        });
        assert_eq!((host, asked), (None, Some((0x5200, false))));
        let after = COUNTS.binds[k].each_ref().map(|a| a.load(Relaxed));
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [1, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(added.len(), KINDS);
        let tracer = Tracer { dispatches: AtomicU64::new(3), last: Mutex::new(None) };
        COUNTS.hits[k].fetch_add(5, Relaxed);
        let line = taken(&tracer, &UPSAMPLE_VIEWS);
        assert_eq!(line.dispatches, 3);
        assert!(line.views.iter().all(|v| v.split('/').count() == KINDS));
        assert!(line.at_submission.iter().all(|v| v.split('/').count() == AT_KINDS));
        let field_hits: u64 = line.hits.split('/').nth(1).unwrap().parse().unwrap();
        assert!(field_hits >= 5);
        assert_eq!(tracer.dispatches.load(Relaxed), 0);
        assert!(COUNTS.binds[k].iter().all(|a| a.load(Relaxed) == 0));
    }
}
