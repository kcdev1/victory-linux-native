//! Inline ray tracing (DXR 1.1 `RayQuery`, shader model 6.5 on) in the
//! DXIL we write by hand: the `dx.op` calls a ray query is made of, for a
//! host pass that traces against a host acceleration structure (the host
//! ray tracing route: one ray query in place of a tracer's whole loop).
//!
//! A ray query is an `i32` handle that `dx.op.allocateRayQuery` returns
//! (with the ray flags it is declared with, a constant); the other calls
//! take it as their first operand. The structure is an SRV of the kind
//! `RTAccelerationStructure` (16): a root SRV ([`Shader::root_rtas_handle`])
//! or a view from the heap (`Shader::heap_handle` with [`RTAS_PROPS`]).
//! The probe tracer's splice (`crate::splice`, `hosted.rs`) and the
//! probe shader use them; a shader that does not call them is written as
//! before.
//!
//! Opcodes, operands and overloads are DXIL's (DXC's `DXIL.rst`; the
//! numbers are those of dxil-spirv's `dxil.hpp`, which turns them into
//! `SPV_KHR_ray_query`). The attributes are DXC's: the calls that change
//! the query's state (allocate, trace, proceed, abort, commit) have none
//! but `nounwind` and so stay where they are; the state reads are
//! `readonly`, which the clean-up (`bitcode/opt.rs`) merges only within a
//! block and never across a call with an effect, so a read after a
//! `Proceed` is never taken for one before it.

// The matrices and some constants are only the probe's (tests and
// diagnostics builds).
#![cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]

use super::bitcode::{Attr, Ty, V};
use super::shader::{Shader, flags};

/// The `dx.op` opcodes of the ray query operations emitted here.
pub mod op {
    pub const ALLOCATE_RAY_QUERY: u32 = 178;
    pub const TRACE_RAY_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
    pub const COMMIT_NON_OPAQUE_TRIANGLE_HIT: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_TYPE: u32 = 185;
    pub const COMMITTED_OBJECT_TO_WORLD_3X4: u32 = 188;
    pub const COMMITTED_WORLD_TO_OBJECT_3X4: u32 = 189;
    pub const COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
    pub const COMMITTED_RAY_T: u32 = 200;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    pub const CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
    pub const CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
    pub const CANDIDATE_INSTANCE_ID: u32 = 202;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const CANDIDATE_INSTANCE_CONTRIBUTION: u32 = 214;
    pub const COMMITTED_INSTANCE_CONTRIBUTION: u32 = 215;
}

/// `RayQuery_CommittedStatus`: nothing committed.
pub const COMMITTED_NOTHING: u32 = 0;
/// `RayQuery_CommittedStatus`: a triangle hit committed.
pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
/// `RayQuery_CandidateType`: a triangle that is not opaque.
pub const CANDIDATE_NON_OPAQUE_TRIANGLE: u32 = 0;

/// `D3D12_RAY_FLAG_FORCE_OPAQUE`.
pub const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1;
/// `D3D12_RAY_FLAG_FORCE_NON_OPAQUE`.
pub const RAY_FLAG_FORCE_NON_OPAQUE: u32 = 0x2;
/// `D3D12_RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`.
pub const RAY_FLAG_ACCEPT_FIRST_HIT: u32 = 0x4;
/// `D3D12_RAY_FLAG_CULL_BACK_FACING_TRIANGLES`.
pub const RAY_FLAG_CULL_BACK_FACING: u32 = 0x10;
/// `D3D12_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES`.
pub const RAY_FLAG_CULL_FRONT_FACING: u32 = 0x20;

/// The annotation of an acceleration structure's handle: the resource
/// kind `RTAccelerationStructure` (16), an SRV, no other properties.
pub const RTAS_PROPS: (u32, u32) = (16, 0);
/// The DXIL resource kind of an acceleration structure.
pub const RTAS_KIND: u32 = 16;

/// A state read of a ray query that gives one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum State {
    /// [`COMMITTED_NOTHING`], [`COMMITTED_TRIANGLE_HIT`] or 2 (procedural).
    CommittedStatus,
    /// Inside the `Proceed` loop: [`CANDIDATE_NON_OPAQUE_TRIANGLE`] or 1.
    CandidateType,
    /// The committed hit's distance (f32).
    CommittedRayT,
    /// The committed instance's index in the top level (DXR `InstanceIndex`).
    CommittedInstanceIndex,
    /// The committed instance's 24-bit `InstanceID` from its desc.
    CommittedInstanceId,
    /// The committed geometry's index in its bottom level.
    CommittedGeometryIndex,
    /// The committed triangle's index in its geometry.
    CommittedPrimitiveIndex,
    /// Whether the committed triangle faces the ray (i1).
    CommittedFrontFace,
    /// The committed instance's `InstanceContributionToHitGroupIndex`.
    CommittedContribution,
    /// Inside the `Proceed` loop, of the candidate triangle: its distance
    /// (f32), whether it faces the ray (i1), its instance's `InstanceID`
    /// and contribution to the hit group index, its geometry's index, its
    /// own index.
    CandidateRayT,
    CandidateFrontFace,
    CandidateInstanceId,
    CandidateContribution,
    CandidateGeometryIndex,
    CandidatePrimitiveIndex,
}

impl State {
    /// The opcode, and the overload: 0 `i32`, 1 `f32`, 2 `i1`.
    fn op(self) -> (u32, u8) {
        match self {
            State::CommittedStatus => (op::COMMITTED_STATUS, 0),
            State::CandidateType => (op::CANDIDATE_TYPE, 0),
            State::CommittedRayT => (op::COMMITTED_RAY_T, 1),
            State::CommittedInstanceIndex => (op::COMMITTED_INSTANCE_INDEX, 0),
            State::CommittedInstanceId => (op::COMMITTED_INSTANCE_ID, 0),
            State::CommittedGeometryIndex => (op::COMMITTED_GEOMETRY_INDEX, 0),
            State::CommittedPrimitiveIndex => (op::COMMITTED_PRIMITIVE_INDEX, 0),
            State::CommittedFrontFace => (op::COMMITTED_TRIANGLE_FRONT_FACE, 2),
            State::CommittedContribution => (op::COMMITTED_INSTANCE_CONTRIBUTION, 0),
            State::CandidateRayT => (op::CANDIDATE_TRIANGLE_RAY_T, 1),
            State::CandidateFrontFace => (op::CANDIDATE_TRIANGLE_FRONT_FACE, 2),
            State::CandidateInstanceId => (op::CANDIDATE_INSTANCE_ID, 0),
            State::CandidateContribution => (op::CANDIDATE_INSTANCE_CONTRIBUTION, 0),
            State::CandidateGeometryIndex => (op::CANDIDATE_GEOMETRY_INDEX, 0),
            State::CandidatePrimitiveIndex => (op::CANDIDATE_PRIMITIVE_INDEX, 0),
        }
    }
}

impl Shader {
    /// A new ray query (`dx.op.allocateRayQuery`), declared with the ray
    /// flags `const_flags` (HLSL's `RayQuery<flags>`; ORed into those the
    /// trace gives). The shader then declares ray tracing tier 1.1.
    pub fn ray_query(&mut self, block: usize, const_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let (i32t, f) = (self.t.i32, self.m.i32(const_flags));
        self.op(block, "allocateRayQuery", Attr::NoUnwind, i32t, op::ALLOCATE_RAY_QUERY, &[f])
    }

    /// `RayQuery.TraceRayInline`: starts the query's walk of the
    /// structure `rtas` (a handle annotated with [`RTAS_PROPS`]) for the ray
    /// `origin + t * direction`, `t_min <= t <= t_max`. `ray_flags` and
    /// `mask` (the instance inclusion mask, low 8 bits) are `i32` values,
    /// the rest `f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_ray_inline(
        &mut self,
        block: usize,
        query: V,
        rtas: V,
        ray_flags: V,
        mask: V,
        origin: [V; 3],
        t_min: V,
        direction: [V; 3],
        t_max: V,
    ) {
        let void = self.t.void;
        let mut args = vec![query, rtas, ray_flags, mask];
        args.extend(origin);
        args.push(t_min);
        args.extend(direction);
        args.push(t_max);
        self.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, void, op::TRACE_RAY_INLINE, &args);
    }

    /// `RayQuery.Proceed`: one more step of the walk; false (an `i1`) when
    /// it is over and the committed hit is final.
    pub fn ray_query_proceed(&mut self, block: usize, query: V) -> V {
        let i1 = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, op::PROCEED, &[query])
    }

    /// `RayQuery.Abort`: the walk ends; the next `Proceed` gives false.
    pub fn ray_query_abort(&mut self, block: usize, query: V) {
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, op::ABORT, &[query]);
    }

    /// `RayQuery.CommitNonOpaqueTriangleHit`: the candidate (a triangle
    /// that is not opaque) becomes the committed hit.
    pub fn ray_query_commit_triangle(&mut self, block: usize, query: V) {
        let void = self.t.void;
        let code = op::COMMIT_NON_OPAQUE_TRIANGLE_HIT;
        self.op(block, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, code, &[query]);
    }

    /// A state read of one value (`rayQuery_StateScalar`).
    pub(crate) fn ray_query_state(&mut self, block: usize, query: V, state: State) -> V {
        let (code, overload) = state.op();
        let (name, ty): (&str, Ty) = match overload {
            0 => ("rayQuery_StateScalar.i32", self.t.i32),
            1 => ("rayQuery_StateScalar.f32", self.t.f32),
            _ => ("rayQuery_StateScalar.i1", self.t.i1),
        };
        self.op(block, name, Attr::ReadOnly, ty, code, &[query])
    }

    /// The candidate triangle's barycentrics (u, v), as `f32`
    /// (`rayQuery_StateVector`, one call a component).
    pub fn ray_query_candidate_barycentrics(&mut self, block: usize, query: V) -> [V; 2] {
        let f32t = self.t.f32;
        let code = op::CANDIDATE_TRIANGLE_BARYCENTRICS;
        [0u8, 1].map(|c| {
            let c = self.m.i8(c);
            self.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, code, &[query, c])
        })
    }

    /// The committed triangle hit's barycentrics (u, v), as `f32`
    /// (`rayQuery_StateVector`, one call a component).
    pub fn ray_query_barycentrics(&mut self, block: usize, query: V) -> [V; 2] {
        let f32t = self.t.f32;
        let code = op::COMMITTED_TRIANGLE_BARYCENTRICS;
        [0u8, 1].map(|c| {
            let c = self.m.i8(c);
            self.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, code, &[query, c])
        })
    }

    /// The committed instance's object-to-world transform, or with
    /// `world_to_object` its inverse, as 3 rows of 4 `f32`
    /// (`rayQuery_StateMatrix`, one call an element: row `i32`, column `i8`).
    pub fn ray_query_matrix(&mut self, block: usize, query: V, world_to_object: bool) -> [[V; 4]; 3] {
        let f32t = self.t.f32;
        let code = if world_to_object {
            op::COMMITTED_WORLD_TO_OBJECT_3X4
        } else {
            op::COMMITTED_OBJECT_TO_WORLD_3X4
        };
        [0u32, 1, 2].map(|row| {
            [0u8, 1, 2, 3].map(|col| {
                let (r, c) = (self.m.i32(row), self.m.i8(col));
                self.op(block, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, code, &[query, r, c])
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Term;

    /// Each operation is the `dx.op` it should be: name and overload, in
    /// the order called; a ray query declares tier 1.1, a shader without
    /// one does not.
    #[test]
    fn the_ray_query_operations_are_their_dx_ops() {
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        assert_eq!(s.flags & flags::RAYTRACING_TIER_1_1, 0);
        let rtas = s.root_rtas_handle(1);
        let b = s.entry;
        let q = s.ray_query(b, 0);
        assert_ne!(s.flags & flags::RAYTRACING_TIER_1_1, 0);
        let (f, z) = (s.m.i32(0), s.m.f32(0));
        s.trace_ray_inline(b, q, rtas, f, f, [z; 3], z, [z; 3], z);
        s.ray_query_proceed(b, q);
        s.ray_query_state(b, q, State::CandidateType);
        s.ray_query_commit_triangle(b, q);
        s.ray_query_abort(b, q);
        for state in [
            State::CommittedStatus,
            State::CommittedRayT,
            State::CommittedInstanceIndex,
            State::CommittedInstanceId,
            State::CommittedGeometryIndex,
            State::CommittedPrimitiveIndex,
            State::CommittedFrontFace,
        ] {
            s.ray_query_state(b, q, state);
        }
        s.ray_query_barycentrics(b, q);
        s.ray_query_matrix(b, q, false);
        s.m.terminate(b, Term::Ret);
        let ops: Vec<&str> = s.ops.iter().map(String::as_str).collect();
        let mut want = vec![
            "createHandleFromBinding",
            "annotateHandle",
            "allocateRayQuery",
            "rayQuery_TraceRayInline",
            "rayQuery_Proceed.i1",
            "rayQuery_StateScalar.i32",
            "rayQuery_CommitNonOpaqueTriangleHit",
            "rayQuery_Abort",
            "rayQuery_StateScalar.i32",
            "rayQuery_StateScalar.f32",
            "rayQuery_StateScalar.i32",
            "rayQuery_StateScalar.i32",
            "rayQuery_StateScalar.i32",
            "rayQuery_StateScalar.i32",
            "rayQuery_StateScalar.i1",
            "rayQuery_StateVector.f32",
            "rayQuery_StateVector.f32",
        ];
        want.extend(["rayQuery_StateMatrix.f32"; 12]);
        assert_eq!(ops, want);
        // The structure's handle: an SRV of kind 16.
        assert_eq!(s.annotations, [RTAS_PROPS]);
        let code = s.finish();
        assert!(!code.is_empty());
    }

    /// The opcodes are DXIL's (DXC's `DXIL.rst`, dxil-spirv's `dxil.hpp`).
    #[test]
    fn the_ray_query_opcodes_are_dxil_s() {
        assert_eq!(
            [op::ALLOCATE_RAY_QUERY, op::TRACE_RAY_INLINE, op::PROCEED, op::ABORT, op::COMMIT_NON_OPAQUE_TRIANGLE_HIT],
            [178, 179, 180, 181, 182]
        );
        assert_eq!([op::COMMITTED_STATUS, op::CANDIDATE_TYPE], [184, 185]);
        assert_eq!([op::COMMITTED_OBJECT_TO_WORLD_3X4, op::COMMITTED_WORLD_TO_OBJECT_3X4], [188, 189]);
        assert_eq!([op::COMMITTED_TRIANGLE_FRONT_FACE, op::COMMITTED_TRIANGLE_BARYCENTRICS], [192, 194]);
        assert_eq!(
            [
                op::CANDIDATE_TRIANGLE_FRONT_FACE,
                op::CANDIDATE_TRIANGLE_RAY_T,
                op::CANDIDATE_INSTANCE_ID,
                op::CANDIDATE_GEOMETRY_INDEX,
                op::CANDIDATE_PRIMITIVE_INDEX,
                op::CANDIDATE_INSTANCE_CONTRIBUTION,
                op::COMMITTED_INSTANCE_CONTRIBUTION
            ],
            [191, 199, 202, 203, 204, 214, 215]
        );
        assert_eq!(
            [
                op::COMMITTED_RAY_T,
                op::COMMITTED_INSTANCE_INDEX,
                op::COMMITTED_INSTANCE_ID,
                op::COMMITTED_GEOMETRY_INDEX,
                op::COMMITTED_PRIMITIVE_INDEX
            ],
            [200, 207, 208, 209, 210]
        );
    }
}
