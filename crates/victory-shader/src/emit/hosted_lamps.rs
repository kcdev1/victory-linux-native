//! The stand-ins of the lamp shadow tracer's and the laser's regions
//! (`crate::splice::lamps`, `VICTORY_HOST_RT_LAMPS`): one host ray query a
//! lane in place of the wave's walk.
//!
//! Neither walk has candidate code: no triangle's or instance's opacity is
//! read, no material is looked up, no texture is sampled (`FORCE_OPAQUE`,
//! so no candidate reaches the loop's body). Both cull back faces as the
//! instance's flags say (the cull sign times 1, 0x1ba0 and 0x7f0, the
//! probe tracer's L1-L3 likewise) and take `0 <= t < TMax` (TMin 0).
//! - Lamp shadows: the first triangle taken ends the walk
//!   (`ACCEPT_FIRST_HIT_AND_END_SEARCH`), instance mask 0xc0.
//! - The laser: the nearest triangle, instance mask 0xd5.
//!
//! Each writes the hit as 1 or 0 (the title tests its triangle node
//! pointer against 0), the committed distance (the ray's TMax on a miss:
//! the title's register holds TMax until a triangle narrows it) and 0 for
//! the node visits.
//! A ray whose TMax is not above 0 (or NaN) is not traced, a miss: the
//! console finds nothing either (`0 <= t < TMax`).
//! shortcut: the console's node-visit budget is never reached here; a ray
//! not traced for another reason (no top level given, a NaN or infinite
//! component of the origin or direction, a zero direction) is a miss, as
//! the other stand-ins'.

use super::{Bin, Cast, Inst, Lower, Ray, Reg, V, Why, pred};
use crate::emit::ray_query::{RAY_FLAG_ACCEPT_FIRST_HIT, RAY_FLAG_CULL_BACK_FACING, RAY_FLAG_FORCE_OPAQUE};
use crate::splice::lamps::{
    LASER_DIRECTION, LASER_ORIGIN, LASER_TMAX, SHADOW_DIRECTION, SHADOW_ORIGIN, SHADOW_TMAX,
};
use crate::splice::{Out, Query};

/// Lamp shadows: every triangle opaque, the first one taken ends the walk
/// (0x1eb8, 0x1fc8), back faces culled (0x1ba0: `* 1`), the instance mask
/// 0xc0 (`inst+48 > 0x3fffffff`, 0x16f0).
pub(in crate::emit) const SHADOW_FLAGS: u32 =
    RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT | RAY_FLAG_CULL_BACK_FACING;
pub(in crate::emit) const SHADOW_MASK: u32 = 0xc0;
/// The laser: every triangle opaque, the nearest kept (0xaf8-0xb04), back
/// faces culled (0x7f0: `* 1`), the instance mask 0xd5 (`inst+48 &
/// 0xd5000000`, 0x3bc).
pub(in crate::emit) const LASER_FLAGS: u32 = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING;
pub(in crate::emit) const LASER_MASK: u32 = 0xd5;

/// A region's live-ins ([`Lower::lamps_inputs`]): the ray.
pub(super) struct LampsIn {
    origin: [V; 3],
    direction: [V; 3],
    t_max: V,
}

impl Lower<'_> {
    /// The live-ins of region `query` (`splice::lamps`' registers), as
    /// floats.
    pub(super) fn lamps_inputs(&mut self, inst: &Inst, query: Query) -> Result<LampsIn, Why> {
        let float = |l: &mut Self, reg: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
            l.float_of(v)
        };
        let (origins, directions, t_max) = match query {
            Query::LampShadow => (SHADOW_ORIGIN, SHADOW_DIRECTION, SHADOW_TMAX),
            Query::Laser => (LASER_ORIGIN, LASER_DIRECTION, LASER_TMAX),
            _ => return Err("a lamp tracer's region"),
        };
        let zero = self.s.m.f32(0);
        let (mut origin, mut direction) = ([zero; 3], [zero; 3]);
        for a in 0..3 {
            origin[a] = float(self, origins[a])?;
            direction[a] = float(self, directions[a])?;
        }
        let t_max = float(self, t_max)?;
        Ok(LampsIn { origin, direction, t_max })
    }

    /// The lamp shadow tracer's walk (0x1404-0x20b8, on t353) or the
    /// laser's (0xb0-0xcc8, on t354) as one query on view `view`: the hit
    /// (1 or 0), its distance (TMax on a miss) and 0 for the node visits.
    pub(super) fn hosted_lamps(
        &mut self,
        query: Query,
        input: &LampsIn,
        view: u8,
        present: V,
    ) -> Result<Vec<(Out, V)>, Why> {
        let (flags, mask) = match query {
            Query::LampShadow => (SHADOW_FLAGS, SHADOW_MASK),
            Query::Laser => (LASER_FLAGS, LASER_MASK),
            _ => return Err("a lamp tracer's region"),
        };
        let t_min = self.s.m.f32(0);
        // A ray whose TMax is not above 0 is not traced: the console takes
        // a triangle only for `0 <= t < TMax` (0x1e98-0x1eb4, 0xaec-0xafc),
        // so nothing is hit there; the lamp shadow tracer gives every lane
        // it decided before the walk (facing away from the lamp) such a
        // TMax (0x13e0, 0x13f8).
        let positive = self.s.m.cmp(self.cur, pred::OGT, input.t_max, t_min);
        let present = self.s.m.bin(self.cur, Bin::And, present, positive);
        let ray = Ray {
            view,
            flags,
            mask,
            mask_value: None,
            origin: input.origin,
            t_min,
            direction: input.direction,
            t_max: input.t_max,
        };
        // No candidate reaches the body (every triangle is opaque); one
        // that did would be taken, as the title takes every triangle.
        let (hit, _) = self.host_query(&ray, present, &[], &mut |l, _, _| Ok((Vec::new(), l.s.m.bool(true))))?;
        let i32t = self.s.t.i32;
        let status = self.s.m.cast(self.cur, Cast::ZExt, hit.hit, i32t);
        let t = self.as_int(hit.t);
        let zero = self.s.m.i32(0);
        Ok(vec![(Out::Hit, status), (Out::T, t), (Out::Zero, zero)])
    }
}
