#!/usr/bin/env python3
"""Reads a capture's frame-<n>-after-buffers.txt files (VICTORY_DUMP_AFTER_BUFFERS
with the pool windows and VICTORY_DUMP_AFTER_BUFFERS_TITLE=1, and the order
lines of VICTORY_DUMP_AFTER_ORDER) and says, for each snapshot of a ped
program that draws pre-skinned vertices from a pool, where its vertices came
from and how big the mesh is, from the card's own bytes:

  frame op list sub run presented program | pool base word vertices format
  killed | local box | world box (the record's matrix) side | flags

Its frame's work: the snapshots and order lines of one file whose lists were
submitted at the same present count ('presented' in the head). A file can
hold two frames' work (bp1's file 652 holds the 44,848-byte mesh's G-buffer draw
twice; that mesh, long taken for the menu tray, is a pair of shoes);
flags that compare passes or the skinning are taken within one frame's work.

Flags
  HUGE      the world box's largest side is over --huge (default 3.0, world
            units; an assumption: a ped part, a tray, is far smaller)
  GREW      the world box's largest side is over 8 times the smallest side
            the same program had before (any earlier snapshot, not only the
            last)
  UNEVEN    the passes of one frame's work at the same pool base disagree on
            the world box's largest side by more than 2 times
  LOCAL     a decoded position lies outside [-3, 3] (float3 only: the packed
            formats cannot)
  KILLED    every vertex is the all-ones marker the program discards
  CUT       the positions run past the pool window (or the count word is not
            a count): the boxes cover only the vertices read
  SPLIT     two different programs of one frame's work read different
            position bytes (count word and positions, not the second stream)
            at the same pool base
  WORD      word 0x54 of the s1+0 record differs between title memory when
            the op was recorded (the window's 'from word') and the card
  STALE     a CPU-written record (an s1+ view that is not a constant buffer)
            differs between the card and title memory at submission (the
            ~submit line; without one, at recording: the ~title line)
  REWRITTEN title memory of an s1+ record changed between recording and
            submission (~title against ~submit): a record-time STALE there
            is not a stale copy
  BEFORE    the draw ran before the last skinning op of its frame's work
            named by VICTORY_DUMP_AFTER_ORDER, in the order the lists' steps
            ran ('run' in the head: across submissions, lists of one
            submission and ops of one list). Only that some named
            skinning op of the frame's work ran later: the order lines say
            nothing of which vertices each one writes
  MESHLETS  the meshlet buffer's bytes differ from the program's snapshot
            before

A table's constant buffer ('constants filled at submission' on its ~after
line) is not compared with the card: the op read bytes filled into scratch
memory at submission, which are title memory then (the ~submit line). Its
words for decoding are taken from the ~submit line when it has them.

Formats, from the programs' code (MS_VS_PedTransformPreSkinD 093c64546c55554e
0x6e0-0x968, MS_VS_LinearDepthPreSkin b471c603c04c8ed9 0x160-0x30c): word
0x54 of the s1+0 record: bits 0-23 the base (<<4, masked 0x0ffffff0), bits
24-25 the pool (0: s0+264, else s0+672; the shadow program reads s0+672 only),
bit 29 float3 (12 bytes), else bit 28 one word 10:10:10, else two words
24:24:16; quantized values map to [-3, 3]. At the base: a count (word 0;
the code uses it to find a second stream after the positions), positions from
base + 32. A vertex of all ones is discarded. The world matrix: rows 0-3 of
the matrix record, x*row0 + y*row1 + z*row2 + row3.

usage: preskin_bbox.py <run dir> [first frame] [last frame] [--huge <side>]
       preskin_bbox.py --self-test
"""
import math
import os
import re
import struct
import sys

# program -> (pool labels by bit 24-25 choice, matrix label, meshlet label)
PROGRAMS = {
    "093c64546c55554e": ("s0+264", "s0+672", "s1+40", "s1+24"),  # G-buffer
    "e63c35e6d9301ca8": ("s0+264", "s0+672", "s1+32", "s1+16"),  # position-only prepass
    "cf9ea039f3cdb04d": ("s0+264", "s0+672", "s1+32", "s1+16"),  # position-only
    "ef5409053e14aa82": ("s0+264", "s0+672", "s1+40", "s1+24"),
    "b471c603c04c8ed9": ("s0+672", "s0+672", "s1+16", "s1+8"),  # shadow depth
}

HEAD = re.compile(
    r"^#(\d+)( order)? \[(.*)\](?: op (\d+))? submission (\d+)(?: run (\d+) presented (\d+))?$"
)
LINE = re.compile(
    r"^    ~(after|title|submit) (\S+) at (0x[0-9a-f]+) bytes (\d+)"
    r"(?: window \+(0x[0-9a-f]+)(?: from word (0x[0-9a-f]+) at \S+)?)?"
    r"(?: differ (\d+) of \d+ words)?(?: \[([^\]]*)\])?(?::(.*))?$"
)


def words(text):
    return [int(w, 16) for w in text.split()] if text else []


def parse(path):
    """Snapshots of one file: dicts with head fields and 'after'/'title'/'submit' lists."""
    snaps, cur = [], None
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = HEAD.match(line)
        if m:
            why = m.group(3)
            hashes = re.findall(r"\(([0-9a-f ]+)\) in list (0x[0-9a-f]+)", why)
            cur = {
                "step": int(m.group(1)),
                "order": bool(m.group(2)),
                "why": why,
                "op": int(m.group(4)) if m.group(4) else None,
                "sub": int(m.group(5)),
                "run": int(m.group(6)) if m.group(6) else None,
                "presented": int(m.group(7)) if m.group(7) else None,
                "progs": hashes[-1][0].split() if hashes else [],
                "list": hashes[-1][1] if hashes else "?",
                "after": [],
                "title": [],
                "submit": [],
            }
            snaps.append(cur)
            continue
        m = LINE.match(line)
        if m and cur is not None:
            kind, label, addr, n, win, word, differ, host, data = m.groups()
            text = (data or "").strip()
            cur[kind].append(
                {
                    "label": label,
                    "addr": int(addr, 16),
                    "len": int(n),
                    "window": int(win, 16) if win else None,
                    "word": int(word, 16) if word else None,
                    "differ": int(differ) if differ is not None else None,
                    "host": host or "",
                    "words": words(text) if text and not text.startswith(("unreadable", "no ", "window")) else None,
                }
            )
    return snaps


def to_bytes(ws):
    return struct.pack("<%dI" % len(ws), *ws)


def decode(pool, base_in_window, flags):
    """(count, format, stride, killed, read, [(x, y, z)]) of the vertices at a base."""
    raw = to_bytes(pool)
    if base_in_window < 0 or len(raw) < base_in_window + 32:
        return None
    count = struct.unpack_from("<I", raw, base_in_window)[0]
    at = base_in_window + 32
    out, killed, read = [], 0, 0
    if flags & (1 << 29):
        fmt, stride = "float3", 12
    elif flags & (1 << 28):
        fmt, stride = "10:10:10", 4
    else:
        fmt, stride = "24:24:16", 8
    for i in range(count):
        p = at + i * stride
        if p + stride > len(raw):
            break
        read += 1
        if fmt == "float3":
            x, y, z = struct.unpack_from("<3I", raw, p)
            if x & y & z == 0xFFFFFFFF:
                killed += 1
                continue
            out.append(struct.unpack_from("<3f", raw, p))
        elif fmt == "10:10:10":
            w = struct.unpack_from("<I", raw, p)[0]
            if w == 0xFFFFFFFF:
                killed += 1
                continue
            out.append(tuple((w >> s & 0x3FF) * 6.0 / 1023.0 - 3.0 for s in (0, 10, 20)))
        else:
            lo, hi = struct.unpack_from("<2I", raw, p)
            if lo & hi == 0xFFFFFFFF:
                killed += 1
                continue
            x = (lo >> 8) * 6.0 / (1 << 24) - 3.0
            y = ((lo & 0xFF) | (hi & 0xFFFF) << 8) * 6.0 / (1 << 24) - 3.0
            z = (hi >> 16) * 6.0 / 65535.0 - 3.0
            out.append((x, y, z))
    return count, fmt, stride, killed, read, out


def box(points):
    pts = [p for p in points if all(math.isfinite(v) for v in p)] if points else []
    if not pts:
        return None
    return tuple(min(p[i] for p in pts) for i in range(3)), tuple(max(p[i] for p in pts) for i in range(3))


def side(b):
    return max(b[1][i] - b[0][i] for i in range(3)) if b else 0.0


def world(points, m):
    if not m or len(m) < 16:
        return None
    f = struct.unpack("<16f", to_bytes(m[:16]))
    return [tuple(x * f[i] + y * f[4 + i] + z * f[8 + i] + f[12 + i] for i in range(3)) for x, y, z in points]


def fmt_box(b):
    if not b:
        return "-"
    return "(%s)..(%s)" % (",".join("%.3g" % v for v in b[0]), ",".join("%.3g" % v for v in b[1]))


def is_constant(line):
    return "constants filled" in line["host"]


def read_words(snap, label):
    """The words the op read of a whole (not windowed) binding: a constant
    buffer's from its ~submit line when it printed them (it did when they
    differ from the card's copy), else the card's."""
    after = next((a for a in snap["after"] if a["label"] == label and a["window"] is None and a["words"]), None)
    if after is None:
        return None
    if is_constant(after):
        sub = next((t for t in snap["submit"] if t["label"] == label and t["window"] is None), None)
        if sub and sub["words"]:
            return sub["words"]
    return after["words"]


def same_words(a, b):
    """Whether a ~title and a ~submit line of one binding hold the same
    words: each prints its words only where they differ from the card's."""
    if a["words"] is None and b["words"] is None:
        return a["differ"] == b["differ"]
    if a["words"] is not None and b["words"] is not None:
        return a["words"] == b["words"]
    return False


def records(snap):
    """(STALE labels, REWRITTEN labels) of a snapshot's s1+ records."""
    consts = {a["label"] for a in snap["after"] if is_constant(a)}
    stale, rewritten = [], []
    subs = {t["label"]: t for t in snap["submit"] if t["window"] is None}
    for t in snap["title"]:
        if not t["label"].startswith("s1+") or t["window"] is not None:
            continue
        s = subs.get(t["label"])
        if s is not None and not same_words(t, s):
            rewritten.append(t["label"])
        if t["label"] in consts:
            continue
        if s is not None:
            if s["differ"]:
                stale.append(t["label"])
        elif t["differ"]:
            stale.append(t["label"] + "(at recording)")
    return stale, rewritten


def study(snap):
    """The decoded mesh of one ped snapshot, or None; 'flags' holds what was
    found even when the vertices could not be decoded ('why')."""
    prog = next((p for p in snap["progs"] if p in PROGRAMS), None)
    if not prog:
        return None
    lo_pool, hi_pool, mlabel, meshlabel = PROGRAMS[prog]
    res = {"prog": prog, "flags": []}
    stale, rewritten = records(snap)
    if stale:
        res["flags"].append("STALE " + ",".join(stale))
    if rewritten:
        res["flags"].append("REWRITTEN " + ",".join(rewritten))
    mesh = read_words(snap, meshlabel) or next(
        (a["words"] for a in snap["after"] if a["label"] == meshlabel and a["words"]), None)
    res["meshlets"] = hash(tuple(mesh)) if mesh else None
    rec = read_words(snap, "s1+0")
    windows = [a for a in snap["after"] if a["window"] is not None and a["words"] and a["word"] is not None]
    title_word = next((a["word"] for a in windows), None)
    if not rec or len(rec) <= 0x54 // 4:
        res["why"] = "no s1+0 record"
        return res
    w = rec[0x54 // 4]
    if title_word is not None and title_word != w:
        res["flags"].append("WORD title %#010x card %#010x" % (title_word, w))
    res["word"] = w
    pool_label = hi_pool if w & 0x03000000 else lo_pool
    base = (w << 4) & 0x0FFFFFF0
    res.update(pool=pool_label, base=base)

    def window_at(label, at):
        return next((a for a in windows if a["label"] == label and a["window"] <= at < a["window"] + 4 * len(a["words"])), None)

    win = window_at(pool_label, base)
    if not win and title_word is not None:
        # The window lies where the title's word said: decoded from there.
        t_label = hi_pool if title_word & 0x03000000 else lo_pool
        t_base = (title_word << 4) & 0x0FFFFFF0
        if window_at(t_label, t_base):
            res["flags"].append("decoded at the title's word")
            w, pool_label, base = title_word, t_label, t_base
            res.update(word=w, pool=pool_label, base=base)
            win = window_at(pool_label, base)
    if not win:
        res["why"] = "no window of %s at +%#x" % (pool_label, base)
        return res
    d = decode(win["words"], base - win["window"], w)
    if d is None:
        res["why"] = "window too short"
        return res
    count, fmt, stride, killed, read, pts = d
    m = read_words(snap, mlabel)
    first = (base - win["window"]) // 4
    span = win["words"][first: first + 8 + (read * stride) // 4]
    res.update(count=count, fmt=fmt, killed=killed, read=read, local=box(pts), world=box(world(pts, m)),
               raw=hash(tuple(span)), has_matrix=bool(m))
    if read < count:
        res["flags"].append("CUT %d of %d" % (read, count))
    if fmt == "float3" and any(abs(v) > 3.0 for p in pts for v in p if math.isfinite(v)):
        res["flags"].append("LOCAL")
    if count and killed == read == count:
        res["flags"].append("KILLED")
    return res


def frame_report(frame, snaps, state, huge, out):
    """Prints one file's lines; `state` carries per-program baselines."""
    groups = {}
    for s in snaps:
        groups.setdefault(s["presented"], []).append(s)
    for key in sorted(groups, key=lambda k: -1 if k is None else k):
        group = groups[key]
        skins = [s for s in group if s["order"]]
        runs = [s["run"] for s in skins if s["run"] is not None]
        last_skin = max(runs) if runs else None
        studied = [(s, study(s)) for s in group if not s["order"]]
        studied = [(s, r) for s, r in studied if r]
        # SPLIT and UNEVEN: different programs of this frame's work at one base.
        at_base = {}
        for s, r in studied:
            if "raw" in r:
                at_base.setdefault((r["pool"], r["base"]), []).append(r)
        for s, r in studied:
            flags = list(r["flags"])
            head = "%d op %s list %s sub %d run %s presented %s %s" % (
                frame, s["op"], s["list"][-6:], s["sub"], s["run"], key, r["prog"][:8])
            if r["meshlets"] is not None:
                prev = state["meshlets"].get(r["prog"])
                if prev is not None and prev != r["meshlets"]:
                    flags.append("MESHLETS changed")
                state["meshlets"][r["prog"]] = r["meshlets"]
            if last_skin is not None and s["run"] is not None and s["run"] < last_skin:
                later = sum(1 for x in runs if x > s["run"])
                flags.append("BEFORE %d skinning ops (last run %d)" % (later, last_skin))
            elif skins and s["run"] is None:
                flags.append("no run order")
            if "why" in r:
                print(head, "|", r["why"], "|", " ".join(flags) or "-", file=out)
                continue
            grown = side(r["world"])
            if grown > huge:
                flags.append("HUGE %.3g" % grown)
            low = state["smallest"].get(r["prog"])
            if low and grown > 8 * low:
                flags.append("GREW x%.1f" % (grown / low))
            if grown > 0 and (low is None or grown < low):
                state["smallest"][r["prog"]] = grown
            others = [o for o in at_base.get((r["pool"], r["base"]), []) if o["prog"] != r["prog"]]
            if any(o["raw"] != r["raw"] for o in others):
                flags.append("SPLIT vs " + ",".join(sorted({o["prog"][:8] for o in others if o["raw"] != r["raw"]})))
            sides = [side(o["world"]) for o in others if o["world"]]
            if grown > 0 and sides and any(max(grown, x) > 2 * min(grown, x) for x in sides):
                flags.append("UNEVEN vs %s" % ",".join("%.3g" % x for x in sides))
            if not r["has_matrix"]:
                flags.append("no matrix")
            print(
                head,
                "| %s +%#x word %#010x n %d %s killed %d | local %s | world %s side %.3g | %s"
                % (r["pool"], r["base"], r["word"], r["count"], r["fmt"], r["killed"], fmt_box(r["local"]),
                   fmt_box(r["world"]), grown, " ".join(flags) or "ok"),
                file=out,
            )
        if skins:
            subs = [s["sub"] for s in skins]
            print(frame, "presented %s order: %d named ops in submissions %d..%d, runs %s..%s" % (
                key, len(skins), min(subs), max(subs), min(runs) if runs else "?", last_skin if runs else "?"),
                file=out)


def run(path, first, last, huge, out=sys.stdout):
    frames = sorted(
        int(m.group(1))
        for f in os.listdir(path)
        for m in [re.match(r"frame-(\d+)-after-buffers\.txt$", f)]
        if m and first <= int(m.group(1)) <= last
    )
    state = {"smallest": {}, "meshlets": {}}
    for frame in frames:
        frame_report(frame, parse(os.path.join(path, "frame-%d-after-buffers.txt" % frame)), state, huge, out)


def self_test():
    """Synthetic dumps: a sane tray, then a stretched one, with order lines."""
    import io
    import tempfile

    def f32(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]

    def matrix(scale, tx=0.0):
        rows = [scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, tx, 0, 0, 1]
        return " ".join("%08x" % f32(v) for v in rows)

    word = (1 << 29) | (1 << 24) | 0x100  # float3, pool s0+672, base 0x1000
    rec = ["00000000"] * 0x15 + ["%08x" % word] + ["00000000"] * 10

    def pool(points, count=None):
        ws = [count if count is not None else len(points)] + [0] * 7
        for p in points:
            ws += [f32(v) for v in p]
        return " ".join("%08x" % x for x in ws)

    tray = [(-0.2, -0.2, 0.0), (0.2, 0.2, 0.01), (0.0, 0.1, 0.0)]

    def snap(step, prog, op, run, presented, mat, pts, sub_differ=0, count=None, const=False):
        head = "#%d [draw mesh (%s) in list 0x7f0000000001] op %d submission 5 run %d presented %d" % (
            step, prog, op, run, presented)
        cb = " constants filled at submission" if const else ""
        mlabel = PROGRAMS[prog][2]
        lines = [
            head,
            "    ~after s1+0 at 0x100 bytes %d [copy 1 gpu 0x1]: %s" % (4 * len(rec), " ".join(rec)),
            "    ~after s0+672 at 0x2000 bytes 256 window +0x1000 from word %#010x at s1+0+0x54 [copy 2 gpu 0x2]: %s"
            % (word, pool(pts, count)),
            "    ~after %s at 0x300 bytes 64 [copy 3 gpu 0x3%s]: %s" % (mlabel, cb, mat),
            "    ~title %s at 0x300 bytes 64 differ %d of 16 words [1 pages taken at askings 3..3, 0 in part, 0 never]%s"
            % (mlabel, sub_differ, (": " + matrix(9.0)) if sub_differ else ""),
            "    ~submit %s at 0x300 bytes 64 differ %d of 16 words%s" % (mlabel, sub_differ, (": " + matrix(9.0)) if sub_differ else ""),
        ]
        return "\n".join(lines)

    def order(step, run, presented):
        return "#%d order [dispatch skin (512416d975ace48b) in list 0x7f0000000002] op 1 submission 5 run %d presented %d" % (
            step, run, presented)

    g, sh = "093c64546c55554e", "b471c603c04c8ed9"
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "frame-10-after-buffers.txt"), "w") as f:
            f.write("\n".join([order(0, 1, 9), snap(1, g, 20, 2, 9, matrix(1.0), tray),
                               snap(2, sh, 21, 3, 9, matrix(1.0, 5.0), tray)]) + "\n")
        big = [(x * 40, y * 40, z) for x, y, z in tray]
        with open(os.path.join(d, "frame-11-after-buffers.txt"), "w") as f:
            f.write("\n".join([snap(1, g, 30, 5, 10, matrix(1.0), big, sub_differ=1),
                               order(0, 6, 10),
                               snap(2, sh, 31, 7, 10, matrix(1.0), tray, sub_differ=1, count=5000, const=True)]) + "\n")
        out = io.StringIO()
        run(d, 0, 99, 3.0, out)
    text = out.getvalue()
    lines = text.splitlines()
    print(text, end="")
    first = [l for l in lines if l.startswith("10 op 20")][0]
    assert first.endswith("| ok"), first
    shadow = [l for l in lines if l.startswith("10 op 21")][0]
    assert "BEFORE" not in shadow and "SPLIT" not in shadow and "UNEVEN" not in shadow, shadow
    gb = [l for l in lines if l.startswith("11 op 30")][0]
    for want in ("BEFORE 1 skinning ops", "GREW", "HUGE", "STALE s1+40", "SPLIT vs b471", "UNEVEN"):
        assert want in gb, (want, gb)
    sh11 = [l for l in lines if l.startswith("11 op 31")][0]
    # A constant buffer: the ~submit words (scale 9) are what the draw read; no STALE.
    assert "STALE" not in sh11 and "CUT 3 of 5000" in sh11 and "HUGE" in sh11, sh11
    print("self-test passed")


def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        self_test()
        return
    huge = 3.0
    if "--huge" in args:
        i = args.index("--huge")
        huge = float(args[i + 1])
        del args[i: i + 2]
    path = args[0]
    first = int(args[1]) if len(args) > 1 else 0
    last = int(args[2]) if len(args) > 2 else 1 << 30
    run(path, first, last, huge)


if __name__ == "__main__":
    main()
