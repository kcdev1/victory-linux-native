//! A capture read without a GPU (`victory replay <file> --inspect a-b`,
//! `docs/replay.md`, "Inspecting a capture"): the records `a` to `b` with
//! the objects they name (made where, freed where) and the memory their
//! addresses fall in; for each submission among them, every command of its
//! lists since their last reset that names an object already freed, or an
//! address no live object holds; and, for `--writes`, every record that
//! puts a value at the addresses given (bottom-of-pipe writes, recorded
//! pages, memory copies) or waits for one there.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use super::{Arg, Call, Capture, Rec};
use crate::object;
use crate::replay::format::{Fix, Node, NodeData};
use crate::replay::memory::PAGE;
use crate::replay::methods;

/// An object of the capture: what made it, when, and when it was freed.
struct Life {
    kind: Option<usize>,
    by: String,
    made: usize,
    freed: Option<usize>,
}

/// The kinds by name, as `object::KINDS` has them.
fn kind_name(kind: Option<usize>) -> &'static str {
    match kind {
        Some(object::DEVICE) => "device",
        Some(object::HEAP) => "heap",
        Some(object::RESOURCE) => "resource",
        Some(object::FENCE) => "fence",
        Some(object::QUEUE) => "queue",
        Some(object::ALLOCATOR) => "allocator",
        Some(object::LIST) => "list",
        Some(object::DESCRIPTOR_HEAP) => "descriptor heap",
        Some(object::ROOT_SIGNATURE) => "root signature",
        Some(object::QUERY_HEAP) => "query heap",
        Some(object::COMMAND_SIGNATURE) => "command signature",
        Some(object::PIPELINE) => "pipeline",
        _ => "object",
    }
}

struct Index<'a> {
    capture: &'a Capture<'a>,
    lives: HashMap<u32, Life>,
    /// Memory spans of objects, by start: (end, id).
    spans: BTreeMap<u64, Vec<(u64, u32)>>,
}

impl<'a> Index<'a> {
    fn new(capture: &'a Capture<'a>) -> Index<'a> {
        let mut lives = HashMap::new();
        let mut spans: BTreeMap<u64, Vec<(u64, u32)>> = BTreeMap::new();
        lives.insert(
            super::DEVICE_ID,
            Life { kind: Some(object::DEVICE), by: "the device".into(), made: 0, freed: None },
        );
        for (i, rec) in capture.records.iter().enumerate() {
            let Rec::Call(c) = rec else { continue };
            let name = capture.name(c);
            if name == methods::release_info().name {
                if let Some(Arg::Object(id)) = c.args.first()
                    && let Some(l) = lives.get_mut(id)
                {
                    l.freed = Some(i);
                }
                continue;
            }
            let kind = capture.method(c).and_then(|m| m.info.creates);
            for m in &c.made {
                lives.insert(m.id, Life { kind, by: name.to_owned(), made: i, freed: None });
                for &(at, len, _) in &m.spans {
                    spans.entry(at).or_default().push((at.saturating_add(len), m.id));
                }
            }
        }
        Index { capture, lives, spans }
    }

    fn name(&self, c: &Call) -> &str {
        self.capture.name(c)
    }

    fn live(&self, id: u32, at: usize) -> bool {
        self.lives.get(&id).is_some_and(|l| l.made <= at && l.freed.is_none_or(|f| f > at))
    }

    /// `#id kind (made @i, freed @j)`.
    fn object(&self, id: u32, at: usize) -> String {
        match self.lives.get(&id) {
            Some(l) => {
                let state = match l.freed {
                    Some(f) if f <= at => format!(", FREED @{f}"),
                    Some(f) => format!(", freed @{f}"),
                    None => String::new(),
                };
                let early = if l.made > at { ", NOT MADE YET" } else { "" };
                format!("#{id} {} (made @{} by {}{state}{early})", kind_name(l.kind), l.made, l.by)
            }
            None => format!("#{id} (never made in the capture)"),
        }
    }

    /// The object whose memory holds `address` at record `at`, with the
    /// offset into it.
    fn holder(&self, address: u64, at: usize) -> Option<(u32, u64)> {
        for (&start, list) in self.spans.range(..=address).rev().take(200_000) {
            for &(end, id) in list {
                if address < end && self.live(id, at) {
                    return Some((id, address - start));
                }
            }
        }
        None
    }

    /// An address-like value, with what holds it.
    fn address(&self, v: u64, at: usize) -> String {
        match self.holder(v, at) {
            Some((id, off)) => format!("{v:#x} (in #{id} {} +{off:#x})", kind_name(self.lives[&id].kind)),
            None => format!("{v:#x} (IN NO LIVE OBJECT)"),
        }
    }

    fn node_objects(&self, n: &Node, out: &mut Vec<u32>) {
        for (_, f) in &n.fixes {
            match f {
                Fix::Object(id) => out.push(*id),
                Fix::Node(child) => self.node_objects(child, out),
                _ => {}
            }
        }
    }

    fn bytes(&self, n: &Node) -> Vec<u8> {
        match &n.data {
            NodeData::Inline(b) => b.clone(),
            NodeData::Blob(h, len) => self.capture.blob(h, *len as usize).map(|b| b.into_owned()).unwrap_or_default(),
        }
    }

    /// The addresses a call names: argument values of the methods that take
    /// addresses, and the addresses in index and vertex buffer views.
    fn addresses(&self, c: &Call) -> Vec<u64> {
        let word = |i: usize| match c.args.get(i) {
            Some(Arg::Value(v)) => Some(*v),
            _ => None,
        };
        let node = |i: usize| match c.args.get(i) {
            Some(Arg::Node(n)) => Some(self.bytes(n)),
            _ => None,
        };
        let u64_at = |b: &[u8], at: usize| b.get(at..at + 8).map(|w| u64::from_le_bytes(w.try_into().expect("8")));
        let mut out = Vec::new();
        match self.name(c) {
            "list.compute_view" | "list.graphics_view" | "list.compute_table" | "list.graphics_table" => {
                out.extend(word(2));
            }
            "list.clear_rtv" | "list.clear_dsv" => out.extend(word(1)),
            "list.write32" | "list.write64" | "list.wait_value" | "list.wait_value64" => out.extend(word(1)),
            "list.copy_memory" => out.extend([word(1), word(2)].into_iter().flatten()),
            "list.dispatch_mesh_x" => out.extend([word(3), word(4)].into_iter().flatten().filter(|&v| v != 0)),
            "list.index_buffer" => out.extend(node(1).and_then(|b| u64_at(&b, 0))),
            "list.vertex_buffers" => {
                if let Some(b) = node(3) {
                    out.extend((0..b.len() / 16).filter_map(|k| u64_at(&b, k * 16)));
                }
            }
            "list.targets" => {
                if let Some(b) = node(2) {
                    out.extend((0..b.len() / 8).filter_map(|k| u64_at(&b, k * 8)));
                }
                if let Some(b) = node(4) {
                    out.extend(u64_at(&b, 0));
                }
            }
            _ => {}
        }
        out.retain(|&v| v != 0);
        out
    }

    fn line(&self, i: usize, c: &Call) -> String {
        let mut s = format!("@{i} {}", self.name(c));
        for (k, a) in c.args.iter().enumerate() {
            let _ = match a {
                Arg::Value(v) => write!(s, " {v:#x}"),
                Arg::Object(id) => write!(s, " [{}]", self.object(*id, i)),
                Arg::Unknown(p) => write!(s, " [UNKNOWN object {p:#x}]"),
                Arg::Null => write!(s, " null"),
                Arg::Out => write!(s, " out"),
                Arg::Node(n) => {
                    let mut ids = Vec::new();
                    self.node_objects(n, &mut ids);
                    if ids.is_empty() {
                        write!(s, " <{} bytes>", self.bytes(n).len())
                    } else {
                        let named: Vec<String> = ids.iter().map(|&id| self.object(id, i)).collect();
                        write!(s, " <arg {k}: {}>", named.join(", "))
                    }
                }
            };
        }
        for m in &c.made {
            let _ = write!(s, " -> #{}", m.id);
            for &(at, len, _) in &m.spans {
                let _ = write!(s, " [{at:#x}+{len:#x}]");
            }
        }
        let addresses = self.addresses(c);
        if !addresses.is_empty() {
            let named: Vec<String> = addresses.iter().map(|&a| self.address(a, i)).collect();
            let _ = write!(s, " addresses {}", named.join(", "));
        }
        s
    }

    /// The commands on list `list` from its last reset (or creation) up to
    /// record `at`.
    fn history(&self, list: u32, at: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for i in (0..at).rev() {
            let Rec::Call(c) = &self.capture.records[i] else { continue };
            if c.made.iter().any(|m| m.id == list) {
                break;
            }
            if !matches!(c.args.first(), Some(Arg::Object(id)) if *id == list) {
                continue;
            }
            out.push(i);
            if self.capture.method(c).is_some_and(|m| m.info.resets) {
                break;
            }
        }
        out.reverse();
        out
    }

    /// What of a submission's lists names objects freed (or not made) by
    /// the submission, or addresses no live object holds.
    fn submission(&self, at: usize, c: &Call, out: &mut String) {
        let lists = match c.args.get(2) {
            Some(Arg::Node(n)) => {
                let mut ids = Vec::new();
                self.node_objects(n, &mut ids);
                ids
            }
            _ => Vec::new(),
        };
        let _ = writeln!(out, "  submission @{at}: {} lists {lists:?}", lists.len());
        for list in lists {
            let commands = self.history(list, at);
            let first = commands.first().copied().unwrap_or(at);
            let _ = writeln!(
                out,
                "    list {}: {} commands from @{first}",
                self.object(list, at),
                commands.len()
            );
            let mut said = 0;
            for &k in &commands {
                let Rec::Call(cmd) = &self.capture.records[k] else { continue };
                let mut ids: Vec<u32> = Vec::new();
                for a in cmd.args.iter().skip(1) {
                    match a {
                        Arg::Object(id) => ids.push(*id),
                        Arg::Node(n) => self.node_objects(n, &mut ids),
                        _ => {}
                    }
                }
                let freed: Vec<String> = ids
                    .iter()
                    .filter(|&&id| !self.live(id, at))
                    .map(|&id| self.object(id, at))
                    .collect();
                let unknown = cmd.args.iter().skip(1).any(|a| matches!(a, Arg::Unknown(_)));
                let outside: Vec<String> = self
                    .addresses(cmd)
                    .into_iter()
                    .filter(|&a| self.holder(a, at).is_none())
                    .map(|a| format!("{a:#x}"))
                    .collect();
                if freed.is_empty() && !unknown && outside.is_empty() {
                    continue;
                }
                said += 1;
                if said <= 40 {
                    let _ = writeln!(out, "      {}", self.line(k, cmd));
                    if !freed.is_empty() {
                        let _ = writeln!(out, "        not live at the submission: {}", freed.join("; "));
                    }
                    if !outside.is_empty() {
                        let _ = writeln!(out, "        addresses in no live object at the submission: {}", outside.join(", "));
                    }
                }
            }
            if said > 40 {
                let _ = writeln!(out, "      ... {} such commands in all", said);
            }
        }
    }

    /// Every record that writes or waits for a value at one of `addresses`.
    fn writes(&self, addresses: &[u64], out: &mut String) {
        for &a in addresses {
            let _ = writeln!(out, "at {a:#x}:");
            let page = a / PAGE;
            let off = (a % PAGE) as usize;
            for (i, rec) in self.capture.records.iter().enumerate() {
                match rec {
                    Rec::Page(p, h) if *p == page => {
                        let v = self
                            .capture
                            .blob(h, PAGE as usize)
                            .ok()
                            .and_then(|b| b.get(off..off + 8).map(|w| u64::from_le_bytes(w.try_into().expect("8"))));
                        let _ = writeln!(out, "  @{i} page recorded, the value there {v:?}");
                    }
                    Rec::Zero(p) if *p == page => {
                        let _ = writeln!(out, "  @{i} page recorded as unreadable");
                    }
                    Rec::Frame(f) => {
                        let _ = writeln!(out, "  @{i} frame {} presented", f.frame);
                    }
                    Rec::Call(c) => {
                        let name = self.name(c);
                        let hit = match name {
                            "list.write32" | "list.write64" | "list.wait_value" | "list.wait_value64" => {
                                matches!(c.args.get(1), Some(Arg::Value(v)) if v.abs_diff(a) < 8)
                            }
                            "list.copy_memory" => matches!(
                                (c.args.get(1), c.args.get(3)),
                                (Some(Arg::Value(dst)), Some(Arg::Value(len))) if *dst <= a && a < dst + len
                            ),
                            _ => false,
                        };
                        if hit {
                            let list = match c.args.first() {
                                Some(Arg::Object(id)) => *id,
                                _ => 0,
                            };
                            let executed = self.executed_after(list, i);
                            let _ = writeln!(out, "  {}; the list is next submitted at {executed:?}", self.line(i, c));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// The next submission of `list` after record `at`.
    fn executed_after(&self, list: u32, at: usize) -> Option<usize> {
        for (i, rec) in self.capture.records.iter().enumerate().skip(at + 1) {
            let Rec::Call(c) = rec else { continue };
            if !self.name(c).starts_with("queue.execute") {
                continue;
            }
            if let Some(Arg::Node(n)) = c.args.get(2) {
                let mut ids = Vec::new();
                self.node_objects(n, &mut ids);
                if ids.contains(&list) {
                    return Some(i);
                }
            }
        }
        None
    }
}

/// The report for records `from` to `to` and the value addresses `writes`.
pub(super) fn report(capture: &Capture<'_>, from: usize, to: usize, writes: &[u64]) -> String {
    let index = Index::new(capture);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} records, {} objects; records {from} to {to}:",
        capture.records.len(),
        index.lives.len()
    );
    for (i, rec) in capture.records.iter().enumerate() {
        if matches!(rec, Rec::Window(..) | Rec::ListsDone | Rec::Frame(_) | Rec::End) {
            let _ = writeln!(out, "  @{i} {rec:?}");
        }
    }
    let to = to.min(capture.records.len().saturating_sub(1));
    // Pages are counted, not listed: they come before the call that read them.
    let mut pages = 0;
    for i in from..=to {
        match &capture.records[i] {
            Rec::Call(c) => {
                let before = if pages > 0 { format!(" (after {pages} pages)") } else { String::new() };
                pages = 0;
                let _ = writeln!(out, "{}{before}", index.line(i, c));
                if index.name(c).starts_with("queue.execute") {
                    index.submission(i, c, &mut out);
                }
            }
            Rec::Page(..) | Rec::Zero(_) => pages += 1,
            Rec::Wait(at, met) => {
                let _ = writeln!(out, "@{i} the run found the wait at {at:#x} {}", if *met { "met" } else { "not met" });
            }
            other => {
                let _ = writeln!(out, "@{i} {other:?}");
            }
        }
    }
    if !writes.is_empty() {
        index.writes(writes, &mut out);
    }
    out
}
