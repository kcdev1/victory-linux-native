//! The capture file's layout (`docs/replay.md`, "Format"): chunks, the
//! records inside stream chunks, and nodes (bytes with fix-ups). Writing
//! and reading only; what the records mean is the recorder's and the
//! replayer's. Everything read is checked: a capture is untrusted input.
// The reading half serves the replayer, which is Linux only.
#![cfg_attr(windows, allow(dead_code))]

pub(crate) const MAGIC: &[u8; 8] = b"VICREPL1";
/// The format this build writes. 2 added [`REC_SNAPSHOT`], 3
/// [`REC_COPY_PAGE`], 4 [`REC_PLACED_SNAPSHOT`], 5 [`SNAP_LATE`]; captures
/// of older formats (without them) are read as before.
pub(crate) const VERSION: u32 = 5;
/// The oldest format this build reads.
pub(crate) const OLDEST: u32 = 1;
pub(crate) const TRAILER_MAGIC: &[u8; 8] = b"VICREPLE";
pub(crate) const HEADER_LEN: usize = 12;
pub(crate) const TRAILER_LEN: usize = 16;

/// Chunk kinds.
pub(crate) const STREAM: u8 = 1;
pub(crate) const BLOB: u8 = 2;
pub(crate) const FOOTER: u8 = 3;
/// Chunk flag: the payload is deflated.
pub(crate) const DEFLATED: u8 = 1;
/// Kind, flags, raw and stored lengths.
pub(crate) const CHUNK_HEADER: usize = 10;
/// The largest chunk payload, raw or stored.
pub(crate) const CHUNK_LIMIT: usize = 64 << 20;

/// Record tags.
pub(crate) const REC_NAME: u8 = 1;
pub(crate) const REC_CALL: u8 = 2;
pub(crate) const REC_PAGE: u8 = 3;
pub(crate) const REC_ZERO: u8 = 4;
pub(crate) const REC_FRAME: u8 = 5;
pub(crate) const REC_WINDOW: u8 = 6;
pub(crate) const REC_DEVICE: u8 = 7;
pub(crate) const REC_END: u8 = 8;
/// A list's commands from before the frames follow (its id).
pub(crate) const REC_LIST: u8 = 9;
/// Every live list's earlier commands were written.
pub(crate) const REC_LISTS_DONE: u8 = 10;
/// The next call (a list's earlier command) was made after this many
/// calls of the stream: where the replay plays it.
pub(crate) const REC_AT: u8 = 11;
/// A wait for a memory value was looked at during the next call: its
/// address and whether it was met (the replay answers the same).
pub(crate) const REC_WAIT: u8 = 12;
/// A host texture's contents as the GPU had written them before the
/// frames ([`Snapshot`]; format 2).
pub(crate) const REC_SNAPSHOT: u8 = 13;
/// A page as a copy of title memory had it before the frames where only
/// the GPU had written it (page number, blob hash; format 3): written
/// before the frames, as a page, unless the replay leaves snapshots out.
pub(crate) const REC_COPY_PAGE: u8 = 14;
/// A snapshot of the texture of a view the title placed in its memory (no
/// title object names it): the view's address and resource description
/// (14 words), then the snapshot (format 4).
pub(crate) const REC_PLACED_SNAPSHOT: u8 = 15;

/// Argument tags in a call.
pub(crate) const ARG_VALUE: u8 = 0;
pub(crate) const ARG_OBJECT: u8 = 1;
pub(crate) const ARG_UNKNOWN: u8 = 2;
pub(crate) const ARG_NULL: u8 = 3;
pub(crate) const ARG_NODE: u8 = 4;
pub(crate) const ARG_OUT: u8 = 5;

/// Fix-up tags in a node.
pub(crate) const FIX_OBJECT: u8 = 0;
pub(crate) const FIX_UNKNOWN: u8 = 1;
pub(crate) const FIX_NODE: u8 = 2;
pub(crate) const FIX_NULL: u8 = 3;

/// Nodes nest at most this deep (a pipeline stream's input layout's
/// semantic names are three levels down).
pub(crate) const NODE_DEPTH: usize = 6;
/// The bytes of one node held inline; more go to the blob store.
pub(crate) const INLINE_LIMIT: usize = 512;
/// The most bytes one node may say it has.
pub(crate) const NODE_LIMIT: usize = 64 << 20;

pub(crate) type Hash = [u8; 32];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Error(pub(crate) String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub(crate) fn error(what: impl Into<String>) -> Error {
    Error(what.into())
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

/// Appends LEB128 varints and raw bytes.
#[derive(Default, Debug, Clone)]
pub(crate) struct Enc(pub(crate) Vec<u8>);

impl Enc {
    pub(crate) fn u8(&mut self, v: u8) {
        self.0.push(v);
    }

    pub(crate) fn var(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(byte);
                return;
            }
            self.0.push(byte | 0x80);
        }
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.var(b.len() as u64);
        self.0.extend_from_slice(b);
    }

    pub(crate) fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

/// Reads what [`Enc`] wrote, checking every length against what is left.
#[derive(Debug, Clone)]
pub(crate) struct Dec<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Dec<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Dec { data, at: 0 }
    }

    pub(crate) fn done(&self) -> bool {
        self.at >= self.data.len()
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.at).ok_or_else(|| error("record cut short"))?;
        self.at += 1;
        Ok(b)
    }

    pub(crate) fn var(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                if shift == 63 && b > 1 {
                    return Err(error("varint overflows 64 bits"));
                }
                return Ok(v);
            }
        }
        Err(error("varint longer than 10 bytes"))
    }

    /// A varint that must fit `usize` and stay at most `limit`.
    pub(crate) fn len(&mut self, limit: usize) -> Result<usize> {
        let v = self.var()?;
        usize::try_from(v)
            .ok()
            .filter(|&n| n <= limit)
            .ok_or_else(|| error(format!("length {v} over the limit of {limit}")))
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or_else(|| error("record cut short"))?;
        let b = &self.data[self.at..end];
        self.at = end;
        Ok(b)
    }

    pub(crate) fn bytes(&mut self, limit: usize) -> Result<&'a [u8]> {
        let n = self.len(limit)?;
        self.take(n)
    }

    pub(crate) fn hash(&mut self) -> Result<Hash> {
        Ok(self.take(32)?.try_into().expect("32 bytes"))
    }
}

/// Bytes a pointer names, and where in them other objects or pointers sit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Node {
    pub(crate) data: NodeData,
    pub(crate) fixes: Vec<(u32, Fix)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NodeData {
    Inline(Vec<u8>),
    /// Kept in the blob store: hash and length.
    Blob(Hash, u32),
}

impl Default for NodeData {
    fn default() -> Self {
        NodeData::Inline(Vec::new())
    }
}

impl NodeData {
    pub(crate) fn len(&self) -> usize {
        match self {
            NodeData::Inline(b) => b.len(),
            NodeData::Blob(_, n) => *n as usize,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Fix {
    /// An object, by id.
    Object(u32),
    /// A pointer the capture knew no object for (its value).
    Unknown(u64),
    /// A pointer to more bytes.
    Node(Node),
    /// A pointer field set to null in the replay.
    Null,
}

impl Node {
    pub(crate) fn inline(bytes: Vec<u8>) -> Self {
        Node {
            data: NodeData::Inline(bytes),
            fixes: Vec::new(),
        }
    }

    pub(crate) fn put(&self, e: &mut Enc) {
        match &self.data {
            NodeData::Inline(b) => {
                e.u8(0);
                e.bytes(b);
            }
            NodeData::Blob(h, n) => {
                e.u8(1);
                e.raw(h);
                e.var(u64::from(*n));
            }
        }
        e.var(self.fixes.len() as u64);
        for (offset, fix) in &self.fixes {
            e.var(u64::from(*offset));
            match fix {
                Fix::Object(id) => {
                    e.u8(FIX_OBJECT);
                    e.var(u64::from(*id));
                }
                Fix::Unknown(v) => {
                    e.u8(FIX_UNKNOWN);
                    e.var(*v);
                }
                Fix::Node(n) => {
                    e.u8(FIX_NODE);
                    n.put(e);
                }
                Fix::Null => e.u8(FIX_NULL),
            }
        }
    }

    /// Reads a node, checking that every fix-up's eight bytes lie inside
    /// it and that nodes nest at most [`NODE_DEPTH`] deep.
    pub(crate) fn get(d: &mut Dec<'_>, depth: usize) -> Result<Node> {
        if depth > NODE_DEPTH {
            return Err(error("nodes nested too deep"));
        }
        let data = match d.u8()? {
            0 => NodeData::Inline(d.bytes(NODE_LIMIT)?.to_vec()),
            1 => {
                let h = d.hash()?;
                let n = d.len(NODE_LIMIT)?;
                NodeData::Blob(h, n as u32)
            }
            other => return Err(error(format!("node form {other}"))),
        };
        let len = data.len();
        let count = d.len(len / 8 + 1)?;
        let mut fixes = Vec::with_capacity(count);
        let mut last = None;
        for _ in 0..count {
            let offset = d.len(len)?;
            if offset + 8 > len {
                return Err(error(format!("fix-up at {offset} outside a node of {len} bytes")));
            }
            // In order and apart: no two fix-ups write the same bytes.
            if last.is_some_and(|l: usize| offset < l + 8) {
                return Err(error("fix-ups overlap or are out of order"));
            }
            last = Some(offset);
            let fix = match d.u8()? {
                FIX_OBJECT => Fix::Object(u32::try_from(d.var()?).map_err(|_| error("object id"))?),
                FIX_UNKNOWN => Fix::Unknown(d.var()?),
                FIX_NODE => Fix::Node(Node::get(d, depth + 1)?),
                FIX_NULL => Fix::Null,
                other => return Err(error(format!("fix-up kind {other}"))),
            };
            fixes.push((offset as u32, fix));
        }
        Ok(Node { data, fixes })
    }
}

/// Snapshot sides: which host texture of a title texture.
pub(crate) const SIDE_COPY: u8 = 0;
/// The colour twin of a depth texture shaders write (`resource::Twin`).
pub(crate) const SIDE_TWIN: u8 = 1;
/// The twin of the depth plane of a depth texture with a stencil plane.
pub(crate) const SIDE_PLANE: u8 = 2;
/// Snapshot flag: a texture the title fills that the host wrote by a copy
/// or resolve (`texture::host_written`): its contents are the host's.
pub(crate) const SNAP_HOST_WROTE: u8 = 1;
/// Snapshot flag: taken at the capture's end, for a texture the frames
/// did not change (format 5): the replay puts it back before the frames,
/// not where the record is.
pub(crate) const SNAP_LATE: u8 = 2;
/// The bytes of one piece of a snapshot's subresource (a blob each).
pub(crate) const PIECE: usize = 1 << 20;
/// The most bytes one subresource of a snapshot may have.
pub(crate) const SUB_LIMIT: u64 = 512 << 20;
/// The most subresources one snapshot may have (a cube array of 16 mips
/// and 2,048 layers is 32,768).
const SUBS_LIMIT: usize = 1 << 16;

/// A host texture's contents at the capture's start (`REC_SNAPSHOT`): what
/// the GPU wrote to a render target, depth or unordered access texture (or
/// copied into one the title fills) before the frames, which no recorded
/// page holds (`docs/replay.md`, "GPU-written history").
#[derive(Clone, PartialEq, Eq, Default)]
pub(crate) struct Snapshot {
    /// The title texture's id.
    pub(crate) object: u32,
    /// `SIDE_*`.
    pub(crate) side: u8,
    /// The host texture's description: dimension, width, height, depth or
    /// layers, mips, format. The replay's must be the same.
    pub(crate) desc: [u64; 6],
    /// For the host copy of a depth texture with a twin: `Twin::behind`.
    pub(crate) behind: u32,
    /// `SNAP_*`.
    pub(crate) flags: u8,
    pub(crate) subs: Vec<SnapSub>,
    /// For the texture of a placed view: its address and description words
    /// (in [`REC_PLACED_SNAPSHOT`], ahead of the rest; `object` is 0).
    pub(crate) placed: Option<(u64, [u32; 14])>,
}

/// One subresource of a [`Snapshot`]: its rows packed tightly (`rows`
/// rows of `row_bytes` in each of `depth` slices), in pieces of at most
/// [`PIECE`] bytes kept in the blob store.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct SnapSub {
    pub(crate) index: u32,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) depth: u32,
    pub(crate) pieces: Vec<(Hash, u32)>,
}

impl SnapSub {
    /// The bytes it holds.
    pub(crate) fn bytes(&self) -> u64 {
        u64::from(self.row_bytes) * u64::from(self.rows) * u64::from(self.depth)
    }
}

impl Snapshot {
    /// The bytes it holds (raw).
    pub(crate) fn bytes(&self) -> u64 {
        self.subs.iter().map(SnapSub::bytes).sum()
    }

    pub(crate) fn put(&self, e: &mut Enc) {
        e.var(u64::from(self.object));
        e.u8(self.side);
        for v in self.desc {
            e.var(v);
        }
        e.var(u64::from(self.behind));
        e.u8(self.flags);
        e.var(self.subs.len() as u64);
        for s in &self.subs {
            e.var(u64::from(s.index));
            e.var(u64::from(s.row_bytes));
            e.var(u64::from(s.rows));
            e.var(u64::from(s.depth));
            e.var(s.pieces.len() as u64);
            for (hash, len) in &s.pieces {
                e.raw(hash);
                e.var(u64::from(*len));
            }
        }
    }

    /// Reads a snapshot (after its tag), checking that every subresource's
    /// pieces add up to its rows, each at most [`PIECE`] bytes.
    pub(crate) fn get(d: &mut Dec<'_>) -> Result<Snapshot> {
        let u32_of = |v: u64, what: &str| u32::try_from(v).map_err(|_| error(format!("snapshot {what}")));
        let object = u32_of(d.var()?, "object")?;
        let side = d.u8()?;
        if side > SIDE_PLANE {
            return Err(error(format!("snapshot side {side}")));
        }
        let mut desc = [0u64; 6];
        for v in &mut desc {
            *v = d.var()?;
        }
        let behind = u32_of(d.var()?, "twin state")?;
        let flags = d.u8()?;
        let n = d.len(SUBS_LIMIT)?;
        let mut subs = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            let index = u32_of(d.var()?, "subresource")?;
            let row_bytes = u32_of(d.var()?, "row")?;
            let rows = u32_of(d.var()?, "rows")?;
            let depth = u32_of(d.var()?, "depth")?;
            let total = u64::from(row_bytes)
                .checked_mul(u64::from(rows))
                .and_then(|b| b.checked_mul(u64::from(depth)))
                .filter(|&b| b <= SUB_LIMIT)
                .ok_or_else(|| error("a snapshot's subresource is too big"))?;
            let count = d.len(total.div_ceil(PIECE as u64) as usize)?;
            let mut pieces = Vec::with_capacity(count);
            let mut sum = 0u64;
            for _ in 0..count {
                let hash = d.hash()?;
                let len = d.len(PIECE)?;
                sum += len as u64;
                pieces.push((hash, len as u32));
            }
            if sum != total {
                return Err(error(format!("a snapshot's subresource holds {sum} bytes, not {total}")));
            }
            subs.push(SnapSub {
                index,
                row_bytes,
                rows,
                depth,
                pieces,
            });
        }
        Ok(Snapshot {
            object,
            side,
            desc,
            behind,
            flags,
            subs,
            placed: None,
        })
    }

    /// A placed view's texture: its key, then [`Snapshot::put`].
    pub(crate) fn put_placed(&self, e: &mut Enc) {
        let (address, desc) = self.placed.unwrap_or_default();
        e.var(address);
        for w in desc {
            e.var(u64::from(w));
        }
        self.put(e);
    }

    /// What [`Snapshot::put_placed`] wrote.
    pub(crate) fn get_placed(d: &mut Dec<'_>) -> Result<Snapshot> {
        let address = d.var()?;
        let mut desc = [0u32; 14];
        for w in &mut desc {
            *w = u32::try_from(d.var()?).map_err(|_| error("placed view description"))?;
        }
        let mut s = Snapshot::get(d)?;
        s.placed = Some((address, desc));
        Ok(s)
    }
}

/// Short: the pieces are many.
impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Snapshot {{ object: {}, side: {}, {}x{}x{} mips {} format {}, {} subresources, {} bytes }}",
            self.object,
            self.side,
            self.desc[1],
            self.desc[2],
            self.desc[3],
            self.desc[4],
            self.desc[5],
            self.subs.len(),
            self.bytes()
        )
    }
}

/// `bytes` cut into [`PIECE`]s.
pub(crate) fn pieces(bytes: &[u8]) -> std::slice::Chunks<'_, u8> {
    bytes.chunks(PIECE)
}

/// Deflates `raw` unless that saves too little to be worth inflating.
pub(crate) fn pack(raw: &[u8], level: u8) -> (u8, std::borrow::Cow<'_, [u8]>) {
    let packed = miniz_oxide::deflate::compress_to_vec(raw, level);
    if packed.len() + packed.len() / 8 < raw.len() {
        (DEFLATED, packed.into())
    } else {
        (0, raw.into())
    }
}

/// A chunk's header and, for blobs, hash, followed by its payload.
pub(crate) fn chunk_header(kind: u8, flags: u8, raw: usize, stored: usize, hash: Option<&Hash>) -> Vec<u8> {
    let mut h = Vec::with_capacity(CHUNK_HEADER + 32);
    h.push(kind);
    h.push(flags);
    h.extend((raw as u32).to_le_bytes());
    h.extend((stored as u32).to_le_bytes());
    if let Some(hash) = hash {
        h.extend_from_slice(hash);
    }
    h
}

/// A chunk found in a file: where its payload is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub(crate) kind: u8,
    pub(crate) flags: u8,
    pub(crate) raw: usize,
    pub(crate) stored: usize,
    pub(crate) hash: Option<Hash>,
    /// Payload offset in the file.
    pub(crate) at: usize,
}

impl Chunk {
    /// The chunk at `at` of `file`; `None` past the last whole one.
    pub(crate) fn at(file: &[u8], at: usize) -> Result<Option<Chunk>> {
        let Some(head) = file.get(at..at + CHUNK_HEADER) else {
            return Ok(None);
        };
        let kind = head[0];
        let flags = head[1];
        let raw = u32::from_le_bytes(head[2..6].try_into().expect("4 bytes")) as usize;
        let stored = u32::from_le_bytes(head[6..10].try_into().expect("4 bytes")) as usize;
        if !matches!(kind, STREAM | BLOB | FOOTER) {
            return Err(error(format!("chunk kind {kind} at {at}")));
        }
        if raw > CHUNK_LIMIT || stored > CHUNK_LIMIT || flags & !DEFLATED != 0 {
            return Err(error(format!("chunk at {at} is malformed")));
        }
        if flags & DEFLATED == 0 && raw != stored {
            return Err(error(format!("stored chunk at {at} has two lengths")));
        }
        let mut payload = at + CHUNK_HEADER;
        let hash = if kind == BLOB {
            let Some(h) = file.get(payload..payload + 32) else {
                return Ok(None);
            };
            payload += 32;
            Some(h.try_into().expect("32 bytes"))
        } else {
            None
        };
        if payload + stored > file.len() {
            return Ok(None);
        }
        Ok(Some(Chunk {
            kind,
            flags,
            raw,
            stored,
            hash,
            at: payload,
        }))
    }

    pub(crate) fn end(&self) -> usize {
        self.at + self.stored
    }

    /// The payload, inflated (bounded by the raw length it claims).
    pub(crate) fn payload<'a>(&self, file: &'a [u8]) -> Result<std::borrow::Cow<'a, [u8]>> {
        let stored = &file[self.at..self.end()];
        if self.flags & DEFLATED == 0 {
            return Ok(stored.into());
        }
        let raw = miniz_oxide::inflate::decompress_to_vec_with_limit(stored, self.raw)
            .map_err(|e| error(format!("chunk at {} does not inflate: {e:?}", self.at)))?;
        if raw.len() != self.raw {
            return Err(error(format!("chunk at {} inflates to {} bytes, not {}", self.at, raw.len(), self.raw)));
        }
        Ok(raw.into())
    }
}

/// The footer: address ranges to reserve (page-aligned, apart, in order)
/// and totals.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Footer {
    pub(crate) ranges: Vec<(u64, u64)>,
    pub(crate) calls: u64,
    pub(crate) pages: u64,
    pub(crate) blobs: u64,
    pub(crate) blob_bytes: u64,
}

impl Footer {
    pub(crate) fn put(&self, e: &mut Enc) {
        e.var(self.ranges.len() as u64);
        let mut last = 0;
        for &(a, b) in &self.ranges {
            e.var(a - last);
            e.var(b - a);
            last = b;
        }
        e.var(self.calls);
        e.var(self.pages);
        e.var(self.blobs);
        e.var(self.blob_bytes);
    }

    pub(crate) fn get(d: &mut Dec<'_>) -> Result<Footer> {
        let n = d.len(1 << 24)?;
        let mut ranges = Vec::with_capacity(n);
        let mut last = 0u64;
        for _ in 0..n {
            let a = last.checked_add(d.var()?).ok_or_else(|| error("range overflows"))?;
            let b = a.checked_add(d.var()?).ok_or_else(|| error("range overflows"))?;
            if b <= a || ranges.last().is_some_and(|&(_, e)| a < e) {
                return Err(error("footer ranges empty or out of order"));
            }
            ranges.push((a, b));
            last = b;
        }
        Ok(Footer {
            ranges,
            calls: d.var()?,
            pages: d.var()?,
            blobs: d.var()?,
            blob_bytes: d.var()?,
        })
    }
}

/// The footer chunk's offset, from a file's trailer.
pub(crate) fn trailer(file: &[u8]) -> Option<usize> {
    let t = file.get(file.len().checked_sub(TRAILER_LEN)?..)?;
    (&t[8..] == TRAILER_MAGIC)
        .then(|| u64::from_le_bytes(t[..8].try_into().expect("8 bytes")) as usize)
        .filter(|&at| at >= HEADER_LEN && at < file.len() - TRAILER_LEN)
}

/// Checks the header; the offset of the first chunk.
pub(crate) fn header(file: &[u8]) -> Result<usize> {
    let h = file.get(..HEADER_LEN).ok_or_else(|| error("not a capture: too short"))?;
    if &h[..8] != MAGIC {
        return Err(error("not a VIctory capture"));
    }
    let version = u32::from_le_bytes(h[8..12].try_into().expect("4 bytes"));
    if !(OLDEST..=VERSION).contains(&version) {
        return Err(error(format!("capture format {version}; this build reads {OLDEST} to {VERSION}")));
    }
    Ok(HEADER_LEN)
}

pub(crate) fn header_bytes() -> Vec<u8> {
    let mut h = MAGIC.to_vec();
    h.extend(VERSION.to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_round_trip_and_reject_overlong() {
        let mut e = Enc::default();
        let values = [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX];
        for v in values {
            e.var(v);
        }
        let mut d = Dec::new(&e.0);
        for v in values {
            assert_eq!(d.var().unwrap(), v);
        }
        assert!(d.done());
        assert!(Dec::new(&[0xff; 11]).var().is_err());
        assert!(Dec::new(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]).var().is_err());
        assert!(Dec::new(&[0x80]).var().is_err(), "cut short");
    }

    #[test]
    fn lengths_are_bounded_by_the_limit_and_the_data() {
        let mut e = Enc::default();
        e.bytes(b"abc");
        e.var(1000);
        let mut d = Dec::new(&e.0);
        assert_eq!(d.bytes(10).unwrap(), b"abc");
        assert!(d.clone().len(999).is_err());
        assert!(d.bytes(2000).is_err(), "longer than what is left");
    }

    fn sample() -> Node {
        let mut code = Node::inline(vec![1, 2, 3]);
        code.data = NodeData::Blob([7; 32], 4096);
        let name = Node::inline(b"POSITION\0".to_vec());
        let mut elements = Node::inline(vec![0; 32]);
        elements.fixes.push((0, Fix::Node(name)));
        let mut root = Node::inline(vec![0; 40]);
        root.fixes = vec![
            (0, Fix::Object(5)),
            (8, Fix::Node(code)),
            (16, Fix::Unknown(0xdead_beef)),
            (24, Fix::Null),
            (32, Fix::Node(elements)),
        ];
        root
    }

    #[test]
    fn nodes_round_trip() {
        let node = sample();
        let mut e = Enc::default();
        node.put(&mut e);
        let mut d = Dec::new(&e.0);
        assert_eq!(Node::get(&mut d, 0).unwrap(), node);
        assert!(d.done());
    }

    #[test]
    fn malformed_nodes_are_refused() {
        // A fix-up that would write past the node's end.
        let mut bad = Node::inline(vec![0; 12]);
        bad.fixes.push((8, Fix::Null));
        let mut e = Enc::default();
        bad.put(&mut e);
        assert!(Node::get(&mut Dec::new(&e.0), 0).is_err());
        // Overlapping fix-ups.
        let mut bad = Node::inline(vec![0; 32]);
        bad.fixes = vec![(0, Fix::Null), (4, Fix::Null)];
        let mut e = Enc::default();
        bad.put(&mut e);
        assert!(Node::get(&mut Dec::new(&e.0), 0).is_err());
        // Nested too deep.
        let mut deep = Node::inline(vec![0; 8]);
        for _ in 0..=NODE_DEPTH {
            let mut outer = Node::inline(vec![0; 8]);
            outer.fixes.push((0, Fix::Node(deep)));
            deep = outer;
        }
        let mut e = Enc::default();
        deep.put(&mut e);
        assert!(Node::get(&mut Dec::new(&e.0), 0).is_err());
        // Every prefix of a good node is cut short, never accepted.
        let mut e = Enc::default();
        sample().put(&mut e);
        for n in 0..e.0.len() {
            assert!(Node::get(&mut Dec::new(&e.0[..n]), 0).is_err(), "prefix of {n}");
        }
    }

    #[test]
    fn chunks_are_found_and_checked() {
        let raw = vec![42u8; 5000];
        let (flags, stored) = pack(&raw, 1);
        assert_eq!(flags, DEFLATED);
        let mut file = header_bytes();
        let at = file.len();
        file.extend(chunk_header(BLOB, flags, raw.len(), stored.len(), Some(&[9; 32])));
        file.extend_from_slice(&stored);
        let c = Chunk::at(&file, at).unwrap().unwrap();
        assert_eq!((c.kind, c.raw, c.hash), (BLOB, 5000, Some([9; 32])));
        assert_eq!(c.payload(&file).unwrap().as_ref(), raw.as_slice());
        assert_eq!(Chunk::at(&file, c.end()).unwrap(), None);
        // Cut short: not a chunk yet.
        assert_eq!(Chunk::at(&file[..file.len() - 1], at).unwrap(), None);
        // A deflated chunk claiming fewer raw bytes than it holds.
        let mut lying = file.clone();
        lying[at + 2..at + 6].copy_from_slice(&100u32.to_le_bytes());
        let c = Chunk::at(&lying, at).unwrap().unwrap();
        assert!(c.payload(&lying).is_err());
        // An unknown kind.
        let mut odd = file.clone();
        odd[at] = 9;
        assert!(Chunk::at(&odd, at).is_err());
        assert_eq!(header(&file), Ok(HEADER_LEN));
        assert!(header(b"VICREPL1\x09\0\0\0").is_err());
    }

    fn snapshot() -> Snapshot {
        // 10,500 rows of 100 bytes: two pieces.
        let rows = vec![7u8; 1_050_000];
        let sub = |index, row_bytes, rows, depth, bytes: &[u8]| SnapSub {
            index,
            row_bytes,
            rows,
            depth,
            pieces: pieces(bytes).map(|p| (*blake3::hash(p).as_bytes(), p.len() as u32)).collect(),
        };
        Snapshot {
            object: 42,
            side: SIDE_TWIN,
            desc: [3, 1920, 1080, 1, 2, 10],
            behind: 2,
            flags: SNAP_HOST_WROTE,
            // A sub of two pieces, one of a single short piece, an empty one.
            subs: vec![sub(0, 100, 10_500, 1, &rows), sub(1, 16, 2, 3, &[1; 96]), sub(2, 0, 0, 1, &[])],
            placed: None,
        }
    }

    #[test]
    fn snapshots_round_trip() {
        let s = snapshot();
        assert_eq!(s.subs[0].pieces.len(), 2);
        assert_eq!(s.bytes(), 1_050_000 + 96);
        let mut e = Enc::default();
        e.u8(REC_SNAPSHOT);
        s.put(&mut e);
        let mut d = Dec::new(&e.0);
        assert_eq!(d.u8().unwrap(), REC_SNAPSHOT);
        assert_eq!(Snapshot::get(&mut d).unwrap(), s);
        assert!(d.done());
        // Every prefix is cut short, never accepted.
        for n in 1..e.0.len() {
            assert!(Snapshot::get(&mut Dec::new(&e.0[1..n])).is_err(), "prefix of {n}");
        }
        assert!(format!("{s:?}").contains("1920x1080x1"), "short debug: {s:?}");
    }

    #[test]
    fn placed_snapshots_round_trip() {
        let mut s = snapshot();
        s.object = 0;
        s.placed = Some((0x11ab_b500_00, [7; 14]));
        let mut e = Enc::default();
        s.put_placed(&mut e);
        let mut d = Dec::new(&e.0);
        assert_eq!(Snapshot::get_placed(&mut d).unwrap(), s);
        assert!(d.done());
        assert!(Snapshot::get_placed(&mut Dec::new(&e.0[..e.0.len() - 1])).is_err());
    }

    #[test]
    fn malformed_snapshots_are_refused() {
        let encode = |s: &Snapshot| {
            let mut e = Enc::default();
            s.put(&mut e);
            e.0
        };
        // Pieces that do not add up to the rows.
        let mut short = snapshot();
        short.subs[1].rows = 3;
        assert!(Snapshot::get(&mut Dec::new(&encode(&short))).is_err());
        // A piece over the limit.
        let mut big = snapshot();
        big.subs[0].pieces = vec![([0; 32], PIECE as u32 + 100)];
        assert!(Snapshot::get(&mut Dec::new(&encode(&big))).is_err());
        // A subresource over the limit, and rows whose product overflows.
        let mut huge = snapshot();
        huge.subs[2] = SnapSub { index: 2, row_bytes: u32::MAX, rows: u32::MAX, depth: u32::MAX, pieces: Vec::new() };
        assert!(Snapshot::get(&mut Dec::new(&encode(&huge))).is_err());
        // An unknown side.
        let mut odd = snapshot();
        odd.side = 9;
        assert!(Snapshot::get(&mut Dec::new(&encode(&odd))).is_err());
    }

    #[test]
    fn older_formats_are_read_and_newer_refused() {
        assert_eq!(header(b"VICREPL1\x01\0\0\0"), Ok(HEADER_LEN));
        assert_eq!(header(&header_bytes()), Ok(HEADER_LEN));
        let mut newer = MAGIC.to_vec();
        newer.extend((VERSION + 1).to_le_bytes());
        assert!(header(&newer).is_err());
        assert!(header(b"VICREPL1\0\0\0\0").is_err());
    }

    #[test]
    fn footers_round_trip_and_trailers_are_found() {
        let footer = Footer {
            ranges: vec![(0x1000, 0x3000), (0x10_0000, 0x20_0000)],
            calls: 5,
            pages: 6,
            blobs: 7,
            blob_bytes: 8,
        };
        let mut e = Enc::default();
        footer.put(&mut e);
        assert_eq!(Footer::get(&mut Dec::new(&e.0)).unwrap(), footer);
        // The encoding is relative, so overlap cannot be written; a
        // zero-length range can, and is refused.
        let mut empty = Enc::default();
        empty.var(1);
        empty.var(0x1000);
        empty.var(0);
        assert!(Footer::get(&mut Dec::new(&empty.0)).is_err());
        let mut file = header_bytes();
        file.extend([0; 20]);
        file.extend(12u64.to_le_bytes());
        file.extend(TRAILER_MAGIC);
        assert_eq!(trailer(&file), Some(12));
        assert_eq!(trailer(&file[..file.len() - 1]), None);
    }
}
