//! Which views a program's stores go through: a census. Nothing the
//! translator emits depends on it.
//!
//! The host learns what a draw or dispatch writes from the program's
//! used-resource entries: the unordered views at its tables' slots and its
//! root views (`victory-gpu`'s `draw.rs`: `State::table_entry`,
//! `State::root_uav`). Their ranges are declared, and what the card wrote
//! there comes back to title memory. A view the program loads from the view
//! heap at an index it computes (SM 6.6 dynamic resources, a `ResourceHeap`
//! parameter) is one of the heap's that no entry names: what the program
//! writes through it stays in the host copy, and a later refresh puts title
//! memory's older bytes over it (`State::heap_buffers` states the gap).
//!
//! [`stores`] sorts every store and atomic a program runs through a
//! descriptor (buffer, typed buffer and image instructions) by where the
//! descriptor comes from ([`Via`]), from the tracking the translator has
//! anyway ([`crate::resource::track`]). [`Stores::picked`] is the question
//! "does this program store through a view it picks from the heap by an
//! index it computes"; the other classes say what else the entries do not
//! name. Stores by address (scalar, flat and global ones) go through no
//! view and are not counted here.
//!
//! An index made of root constants alone ([`Via::HeapRoot`]) is told apart
//! from one out of memory or a lane's own values ([`Via::HeapPicked`]):
//! the first names any of the heap's views too, but the bind holds the
//! numbers that say which.
//!
//! In Grand Theft Auto VI (`shaders.rpf`, 26,084 programs of 26,503
//! containers; `tools/census/picked-stores.sh` makes the list under
//! `target/census/`: it is made from the title's archive, so it is not kept
//! in the repository, `docs/asset-policy.md`) 5,087 programs store through
//! descriptors, 4,898 of them only through views an entry names. The other
//! 189 (191 containers) all pick views from the heap, 187 of them by an
//! index out of memory or a lane's own, and no store is of another class;
//! none is untraced, and [`of`] agrees with the census's own tracking for
//! every program:
//! - 37 compute programs store to buffers so, all of `bvh_skinning`: the
//!   35 skinning, cable, rope and tree programs by an index out of memory
//!   (`CSComputeSkinningPedBlendShapesSecMotionVelocity` 82a2ad6d07417d36
//!   through 13 of its 20 stores), and `CSUnpackIB`, `CSUnpackIB_CCW` by
//!   root constants alone. (mandy and revictory count the same 37.)
//! - 4 compute programs of `terrain_indirection_texture` and 148 pixel
//!   programs store to a texture so, one store each (`PS_TexturedDeferred`,
//!   `PS_PuddleDetect`, `PS_MirrorReflectionTexturedDeferred`,
//!   `PS_TexturedLit_ReflectionMap`, `PS_TexturedLit_8`,
//!   `PS_VoxelizeVisiblity`, `PS_RasterizePatches`,
//!   `PS_RasterizeGeomImageTerrainIndirectHW`); mandy's query leaves
//!   texture stores out.
//!
//! The mechanism after mandy 8fb974878
//! (`d3d12/crates/leonida-gpu/src/picked.rs`, `stores_picked`, and
//! `pipeline.rs`, `stores_in_bound_views`) and revictory d5de284
//! (`crates/victory-gpu/src/picked.rs`); written afresh here. They count a
//! table at a computed offset with the heap's views; here the two are
//! apart ([`Via::TableComputed`], [`Via::HeapPicked`]).

use std::collections::{HashMap, HashSet};

use crate::gfx10::Fields;
use crate::ir::{Inst, Program, Value};
use crate::native::{NativeProgram, ResourceType, RootParam, RootType, UsedResource};
use crate::resource::{Address, Resources, Role, Source};

/// Where the descriptor of a store comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Via {
    /// A table's slot that a used-resource entry of unordered access
    /// names, or a root view such an entry names: the host declares it.
    Bound,
    /// A table's slot at an offset fixed in the code that no entry of
    /// unordered access names (a slot past the first of an entry's range,
    /// say), or a root view without such an entry.
    Unlisted,
    /// A table's slot at an offset the program computes.
    TableComputed,
    /// The view heap's slot at an offset fixed in the code: known at the
    /// bind (`VICTORY_HEAP_ENTRIES`), not one of a table's.
    HeapFixed,
    /// The view heap's slot at an index the program computes from root
    /// constants alone (scalar arithmetic on them and on numbers in the
    /// code): any of the heap's views, which one the bind could tell.
    HeapRoot,
    /// The view heap's slot at any other index the program computes (out
    /// of memory, a lane's own): any of the heap's views, and nothing but
    /// the program's run says which.
    HeapPicked,
    /// Anything else: a descriptor built around an address that is no
    /// root view's, loaded from memory by address, or fixed in the code.
    Elsewhere,
}

impl Via {
    pub const ALL: [Via; 7] = [
        Via::Bound,
        Via::Unlisted,
        Via::TableComputed,
        Via::HeapFixed,
        Via::HeapRoot,
        Via::HeapPicked,
        Via::Elsewhere,
    ];

    /// A word for a census column.
    pub fn name(self) -> &'static str {
        match self {
            Via::Bound => "bound",
            Via::Unlisted => "unlisted",
            Via::TableComputed => "table_computed",
            Via::HeapFixed => "heap_fixed",
            Via::HeapRoot => "heap_root",
            Via::HeapPicked => "heap_picked",
            Via::Elsewhere => "elsewhere",
        }
    }
}

/// What a store writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    Buffer,
    Texture,
}

/// What `inst` writes through a descriptor, if it is a store or an atomic
/// of a buffer or an image.
pub fn target(inst: &Inst) -> Option<Target> {
    let name = inst.name();
    if !(name.contains("store") || name.contains("atomic")) {
        return None;
    }
    match &inst.fields {
        Fields::Buffer { .. } => Some(Target::Buffer),
        Fields::Smem { .. } if name.starts_with("s_buffer_") => Some(Target::Buffer),
        Fields::Image { .. } => Some(Target::Texture),
        _ => None,
    }
}

/// Whether `p` has a store or an atomic through a descriptor at all.
pub fn any(p: &Program) -> bool {
    p.blocks.iter().flat_map(|b| &b.insts).any(|i| target(i).is_some())
}

/// A program's stores and atomics through descriptors, counted by target
/// and by where the descriptor comes from. An instruction whose descriptor
/// is one of several (chosen by control flow, by a select or per lane)
/// counts once in each class one of them is in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stores {
    /// By [`Target`], then by [`Via`].
    counts: [[u32; 7]; 2],
}

impl Stores {
    pub fn count(&self, target: Target, via: Via) -> u32 {
        self.counts[target as usize][via as usize]
    }

    /// Stores to buffers and textures through descriptors of `via`.
    pub fn through(&self, via: Via) -> u32 {
        self.count(Target::Buffer, via) + self.count(Target::Texture, via)
    }

    /// Stores through views picked from the view heap by an index the
    /// program computes, of either kind ([`Via::HeapRoot`],
    /// [`Via::HeapPicked`]).
    pub fn picked_stores(&self) -> u32 {
        self.through(Via::HeapRoot) + self.through(Via::HeapPicked)
    }

    /// Whether the program stores through a buffer or texture view it
    /// picks from the view heap by an index it computes.
    pub fn picked(&self) -> bool {
        self.picked_stores() != 0
    }

    /// Whether some store goes through a view the host is not told of by
    /// a used-resource entry (every class but [`Via::Bound`]).
    pub fn undeclared(&self) -> bool {
        Via::ALL.iter().any(|&v| v != Via::Bound && self.through(v) != 0)
    }

    /// For a census line: each class that has stores, as
    /// `heap_picked=2+1` (buffer stores, then texture stores).
    pub fn columns(&self) -> Vec<String> {
        Via::ALL
            .iter()
            .filter(|&&v| self.through(v) != 0)
            .map(|&v| {
                let (b, t) = (self.count(Target::Buffer, v), self.count(Target::Texture, v));
                format!("{}={b}+{t}", v.name())
            })
            .collect()
    }
}

/// Sorts the stores of `p`, whose descriptors and addresses `res` holds
/// (the tracking of `p` against `layout`), by where their descriptors come
/// from; `used` is the program's used-resource entries.
pub fn stores(p: &Program, layout: &[RootParam], used: &[UsedResource], res: &Resources) -> Stores {
    let address = |load| res.scalar.iter().find(|s| s.0 == load).map(|s| s.1);
    // The 32-byte slot of a table or of the heap an entry of unordered
    // access names (`State::table_entry` and `State::heap_entry` take an
    // entry's first descriptor, nothing past it).
    let named = |rp: &RootParam, dword: u32| {
        used.iter().any(|u| {
            u.root == rp.root
                && u.user_data == rp.user_data
                && u.kind == ResourceType::Uav
                && u.table_offset_dwords / 8 == dword / 8
        })
    };
    let made = RootMade::new(p, layout, res);
    let loaded = |a: Option<Address>, first: u8| {
        let Some(a) = a else { return Via::Elsewhere };
        let Some(rp) = layout.get(a.param) else {
            // (the code's own table, or title memory by address)
            return Via::Elsewhere;
        };
        match (rp.root, a.dynamic) {
            (RootType::ResourceHeap, Some(index)) if made.of_root_constants(index) => Via::HeapRoot,
            (RootType::ResourceHeap, Some(_)) => Via::HeapPicked,
            (RootType::ResourceHeap, None) => Via::HeapFixed,
            (RootType::Table, Some(_)) => Via::TableComputed,
            (RootType::Table, None) if named(rp, a.offset / 4 + u32::from(first)) => Via::Bound,
            (RootType::Table, None) => Via::Unlisted,
            _ => Via::Elsewhere,
        }
    };
    let via = |leaf: &Source| match leaf {
        Source::Loaded { load, first } | Source::Fetched { load, first } => loaded(address(*load), *first),
        Source::Built { address, .. } => match layout.get(address.param) {
            // A root view is declared from its address to the end of its
            // host copy, whatever the program adds to it.
            Some(rp) if rp.root == RootType::Descriptor => {
                let listed = used.iter().any(|u| {
                    u.root == RootType::Descriptor && u.user_data == rp.user_data && u.kind == ResourceType::Uav
                });
                if listed { Via::Bound } else { Via::Unlisted }
            }
            _ => Via::Elsewhere,
        },
        _ => Via::Elsewhere,
    };
    let mut out = Stores::default();
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let Some(target) = p.blocks.get(d.site.0).and_then(|b| b.insts.get(d.site.1)).and_then(target) else {
            continue;
        };
        let mut seen = [false; 7];
        for leaf in d.source.leaves() {
            seen[via(leaf) as usize] = true;
        }
        for (n, _) in out.counts[target as usize].iter_mut().zip(seen).filter(|(_, s)| *s) {
            *n += 1;
        }
    }
    out
}

/// Which values a program makes of root constants alone.
struct RootMade<'a> {
    p: &'a Program,
    /// The values root constants arrive in.
    constants: HashSet<Value>,
    /// The instruction or phi that makes each value, made at the first
    /// question (most programs ask none).
    defs: std::cell::OnceCell<HashMap<Value, Def>>,
}

/// Where a value is made: an instruction (block, index) or a phi (block,
/// index).
#[derive(Clone, Copy)]
enum Def {
    Inst(usize, usize),
    Phi(usize, usize),
}

impl<'a> RootMade<'a> {
    /// Values looked at for one index before the answer is "no".
    const LIMIT: usize = 256;

    fn new(p: &'a Program, layout: &[RootParam], res: &Resources) -> Self {
        let constants = res
            .params
            .iter()
            .filter(|&&(_, param, _)| layout.get(param).is_some_and(|l| l.root == RootType::Constants))
            .map(|&(v, ..)| v)
            .collect();
        RootMade { p, constants, defs: std::cell::OnceCell::new() }
    }

    fn defs(&self) -> &HashMap<Value, Def> {
        self.defs.get_or_init(|| {
            let mut defs = HashMap::new();
            for (b, block) in self.p.blocks.iter().enumerate() {
                for (i, phi) in block.phis.iter().enumerate() {
                    defs.insert(phi.value, Def::Phi(b, i));
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    for &(_, v) in &inst.writes {
                        defs.insert(v, Def::Inst(b, i));
                    }
                }
            }
            defs
        })
    }

    /// Whether `v` is a root constant, or made of root constants and of
    /// numbers in the code by scalar instructions alone (no memory read,
    /// no lane's value, no other register as the hardware set it up),
    /// along every path.
    fn of_root_constants(&self, v: Value) -> bool {
        let mut seen = HashSet::new();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if self.constants.contains(&v) || !seen.insert(v) {
                continue;
            }
            if seen.len() > Self::LIMIT {
                return false;
            }
            match self.defs().get(&v) {
                Some(&Def::Phi(b, i)) => todo.extend(&self.p.blocks[b].phis[i].args),
                Some(&Def::Inst(b, i)) => {
                    let inst = &self.p.blocks[b].insts[i];
                    if !matches!(inst.fields, Fields::Sop { .. }) {
                        return false;
                    }
                    todo.extend(inst.reads.iter().map(|r| r.1));
                }
                // (an input that is no root constant)
                None => return false,
            }
        }
        true
    }
}

/// [`stores`] of a console program by itself: its code built and tracked
/// here. None where that cannot be told (code that does not build, a
/// descriptor the tracking does not follow): a caller that must not miss a
/// store takes it as "it may". A program without a store through a
/// descriptor is not tracked at all.
///
/// The per-lane form of the program is made only where plain tracking
/// needs it (it is what takes the time).
pub fn of(native: &NativeProgram) -> Option<Stores> {
    let p = crate::spill::build(native).ok()?;
    if !any(&p) {
        return Some(Stores::default());
    }
    let res = crate::resource::track(&p, &native.layout, native.stage, None)
        .or_else(|_| {
            let lanes = crate::structure::structure(&p);
            crate::resource::track(&p, &native.layout, native.stage, lanes.as_ref().ok())
        })
        .ok()?;
    Some(stores(&p, &native.layout, &native.used, &res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::HwStage;
    use crate::native::RootType::*;

    const S_ENDPGM: u32 = 0xBF81_0000;
    // (a compute program's user data n is sgpr n)
    const INDEX: u8 = 14;
    const VIEWS: u8 = 18;

    fn param(root: RootType, user_data: u8) -> RootParam {
        RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot: 0 }
    }

    fn entry(root: RootType, kind: ResourceType, user_data: u8, table_offset_dwords: u32) -> UsedResource {
        UsedResource { kind, root, table_offset_dwords, lower_bound: 0, stride: 0, dwords: 4, user_data, slot: 0 }
    }

    fn sorted(words: &[u32], layout: &[RootParam], used: &[UsedResource]) -> (Vec<&'static str>, Stores) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, false, 256).unwrap();
        let lanes = crate::structure::structure(&p).ok();
        let res = crate::resource::track(&p, layout, HwStage::Cs, lanes.as_ref()).unwrap();
        let names = p.blocks.iter().flat_map(|b| &b.insts).filter(|i| target(i).is_some()).map(|i| i.name()).collect();
        (names, stores(&p, layout, used, &res))
    }

    /// One buffer instruction through four dwords loaded from the views
    /// parameter: at `index << 5`, or at byte `fixed`.
    fn buffer(op: u32, fixed: Option<u32>) -> Vec<u32> {
        let load = match fixed {
            // s_load_dwordx4 s[8:11], s[18:19], null, fixed
            Some(at) => [0xF408_0209, 0xFA00_0000 | at],
            // s_load_dwordx4 s[8:11], s[18:19], s8
            None => [0xF408_0209, 0x1000_0000],
        };
        vec![
            0x8F08_850E, // s_lshl_b32 s8, s14, 5
            0xBE93_0380, // s_mov_b32 s19, 0
            load[0],
            load[1],
            0xE000_2000 | op << 18,
            0x8002_0400, // buffer_<op> v4, v0, s[8:11], 0 idxen
            S_ENDPGM,
        ]
    }

    const LOAD_FORMAT_X: u32 = 0x00;
    const STORE_DWORD: u32 = 0x1C;
    const ATOMIC_ADD: u32 = 0x32;

    #[test]
    fn a_store_through_a_view_picked_from_the_heap_is_told() {
        let layout = [param(Constants, INDEX), param(ResourceHeap, VIEWS)];
        for (op, name) in [(STORE_DWORD, "buffer_store_dword"), (ATOMIC_ADD, "buffer_atomic_add")] {
            let (names, s) = sorted(&buffer(op, None), &layout, &[]);
            assert_eq!(names, [name]);
            assert!(s.picked() && s.undeclared());
            assert_eq!(s.count(Target::Buffer, Via::HeapRoot), 1);
            assert_eq!(s.picked_stores(), 1);
            assert_eq!(s.columns(), ["heap_root=1+0"]);
        }
    }

    #[test]
    fn an_index_out_of_memory_is_apart_from_one_made_of_root_constants() {
        // The index is a root constant shifted (`buffer`): the bind could
        // tell the view.
        let layout = [param(Constants, INDEX), param(ResourceHeap, VIEWS)];
        let (_, s) = sorted(&buffer(STORE_DWORD, None), &layout, &[]);
        assert_eq!((s.through(Via::HeapRoot), s.through(Via::HeapPicked)), (1, 0));
        // The same register holding something that is no root constant (a
        // table's address here): not the bind's to tell.
        let layout = [param(Table, INDEX), param(ResourceHeap, VIEWS)];
        let (_, s) = sorted(&buffer(STORE_DWORD, None), &layout, &[]);
        assert_eq!((s.through(Via::HeapRoot), s.through(Via::HeapPicked)), (0, 1));
        // An index loaded from the heap's own memory.
        let code = [
            0xBE93_0380, // s_mov_b32 s19, 0
            0xF400_0209,
            0xFA00_0000, // s_load_dword s8, s[18:19], null
            0x8F08_8508, // s_lshl_b32 s8, s8, 5
            0xF408_0209,
            0x1000_0000, // s_load_dwordx4 s[8:11], s[18:19], s8
            0xE070_2000,
            0x8002_0400, // buffer_store_dword v4, v0, s[8:11], 0 idxen
            S_ENDPGM,
        ];
        let layout = [param(ResourceHeap, VIEWS)];
        let (names, s) = sorted(&code, &layout, &[]);
        assert_eq!(names, ["buffer_store_dword"]);
        assert!(s.picked());
        assert_eq!(s.picked_stores(), 1);
        assert_eq!(s.columns(), ["heap_picked=1+0"]);
    }

    #[test]
    fn a_read_through_a_picked_view_is_no_store() {
        let layout = [param(Constants, INDEX), param(ResourceHeap, VIEWS)];
        let (names, s) = sorted(&buffer(LOAD_FORMAT_X, None), &layout, &[]);
        assert!(names.is_empty());
        assert_eq!(s, Stores::default());
        assert!(!s.picked() && !s.undeclared());
    }

    #[test]
    fn a_table_at_a_computed_offset_is_apart_from_the_heap() {
        let layout = [param(Constants, INDEX), param(Table, VIEWS)];
        let used = [entry(Table, ResourceType::Uav, VIEWS, 0)];
        let (_, s) = sorted(&buffer(STORE_DWORD, None), &layout, &used);
        assert!(!s.picked() && s.undeclared());
        assert_eq!(s.columns(), ["table_computed=1+0"]);
    }

    #[test]
    fn a_table_slot_is_bound_only_where_an_entry_of_unordered_access_names_it() {
        let layout = [param(Constants, INDEX), param(Table, VIEWS)];
        // The second slot of the table (32 bytes each).
        let code = buffer(STORE_DWORD, Some(32));
        let (_, s) = sorted(&code, &layout, &[entry(Table, ResourceType::Uav, VIEWS, 8)]);
        assert_eq!(s.columns(), ["bound=1+0"]);
        assert!(!s.picked() && !s.undeclared());
        // An entry names its first descriptor only, and one that is read is no write.
        for used in [
            vec![entry(Table, ResourceType::Uav, VIEWS, 0)],
            vec![entry(Table, ResourceType::Srv, VIEWS, 8)],
            vec![entry(Table, ResourceType::Uav, VIEWS + 1, 8)],
            vec![],
        ] {
            let (_, s) = sorted(&code, &layout, &used);
            assert_eq!(s.columns(), ["unlisted=1+0"], "{used:?}");
            assert!(!s.picked() && s.undeclared());
        }
    }

    #[test]
    fn a_heap_slot_fixed_in_the_code_is_not_a_picked_one() {
        let layout = [param(Constants, INDEX), param(ResourceHeap, VIEWS)];
        let (_, s) = sorted(&buffer(STORE_DWORD, Some(64)), &layout, &[]);
        assert_eq!(s.columns(), ["heap_fixed=1+0"]);
        assert!(!s.picked() && s.undeclared());
    }

    #[test]
    fn a_texture_store_through_a_picked_view_is_told() {
        let code = [
            0x8F08_850E, // s_lshl_b32 s8, s14, 5
            0xBE93_0380, // s_mov_b32 s19, 0
            0xF40C_0009,
            0x1000_0000, // s_load_dwordx8 s[0:7], s[18:19], s8
            0xF020_0F08,
            0x0000_0402, // image_store v[4:7], v[2:3], s[0:7]
            S_ENDPGM,
        ];
        let layout = [param(Constants, INDEX), param(ResourceHeap, VIEWS)];
        let (names, s) = sorted(&code, &layout, &[]);
        assert_eq!(names, ["image_store"]);
        assert!(s.picked());
        assert_eq!(s.count(Target::Texture, Via::HeapRoot), 1);
        assert_eq!(s.columns(), ["heap_root=0+1"]);
    }

    #[test]
    fn a_store_through_a_root_view_is_bound_where_an_entry_lists_it() {
        let code = [
            0x8801_FF0B,
            0x0010_0000, // s_or_b32 s1, s11, 0x100000
            0xBE80_030A, // s_mov_b32 s0, s10
            0xBE82_03C1, // s_mov_b32 s2, -1
            0xBE83_03FF,
            0x1101_4FAC, // s_mov_b32 s3, 0x11014fac
            0xE070_2000,
            0x8000_0400, // buffer_store_dword v4, v0, s[0:3], 0 idxen
            S_ENDPGM,
        ];
        let layout = [RootParam { sgprs: 2, ..param(Descriptor, 10) }];
        let (names, s) = sorted(&code, &layout, &[entry(Descriptor, ResourceType::Uav, 10, 0)]);
        assert_eq!(names, ["buffer_store_dword"]);
        assert_eq!(s.columns(), ["bound=1+0"]);
        let (_, s) = sorted(&code, &layout, &[entry(Descriptor, ResourceType::Srv, 10, 0)]);
        assert_eq!(s.columns(), ["unlisted=1+0"]);
    }
}
