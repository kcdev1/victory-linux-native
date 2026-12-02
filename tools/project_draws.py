#!/usr/bin/env python3
"""Projects on the CPU every snapshotted draw of the ped mesh programs, from a
capture's own dumps, and says per draw where it lands and where it was lost.

Reads, per frame of the range, from the capture folder:
  frame-<n>-after-buffers.txt  VICTORY_DUMP_AFTER_BUFFERS snapshots (with the
                               pool windows of VICTORY_DUMP_AFTER_BUFFERS_RANGE
                               and, for ~submit lines, ..._TITLE=1)
  frame-<n>-probe.txt          VICTORY_PROBE_SAMPLES / VICTORY_PROBE_STATS lines

Run it inside the build sandbox, the capture read-only:
  EXTRA_RO=<run> build-sandboxed.sh <worktree> python3 -I tools/project_draws.py <run> <first> <last> [--hands x0,y0,x1,y1]
  python3 -I tools/project_draws.py --self-test

Decode (from the programs' code; bp3 rounds, disassembly of 093c 0x6e0-0x1230
and 0x1eec, e63c 0x168-0x468):
  093c64546c55554e: record s1+0, meshlets s1+24, matrix s1+40, b0 s1+48
  e63c35e6d9301ca8: record s1+0, meshlets s1+16, matrix s1+32, b0 s1+40
  5bd95fdec765c0d6: record s1+0, meshlets s1+32, matrix s1+56, b0 s1+80
  4332a100adad3d40 (rigid prop, project_rigid): positions in the root SRV
  (rootsrv3, 24:24:16 with the box at bytes 0x60-0x78), matrix s1+32, b0
  s1+40; verdict IN? when the window's vertices are out but the box is not
  word 0x54 of the record: base (w << 4) & 0x0ffffff0 in pool s0+672 if bits
  24-25 are not 0, else s0+264; bit 29 float3 (12 bytes), else bit 28 one word
  10:10:10, else two words 24:24:16, quantized values map to [-3, 3]; the
  vertices start 32 bytes after the base (word 0 is the count); all-ones is a
  killed vertex. world = x*r0 + y*r1 + z*r2 + r3 with the first 64 bytes of the
  matrix view; clip = [world, 1] times the 4x4 at byte 0x160 of b0 (row
  vector); D3D clip volume |x| <= w, |y| <= w, 0 <= z <= w. b0 is a table's
  constant buffer filled at submission: its ~submit words are used when the
  line has them (title memory at submission is what the op read).

One line per draw:
  frame op program kind view=<meshlet bytes> mat=<matrix view address>
  ext=<local extents, largest first> | ndc x a..b y c..d w e..f |
  px x a..b y c..d | in <vertices in the view>/<vertices> [tris <drawn>/<all>]
  | verdict | args x / clamped x | samples s [stats ...]

Verdicts (the CPU's, from the dumped bytes alone):
  IN        some vertex lies inside the view: the draw should put pixels on
            screen unless depth hides it
  OFF-<dir> every vertex outside, on that side (below, above, left, right,
            behind, far, mixed)
  FLAT      (beside the verdict) a mesh whose smallest extent is under 0.12 of
            its largest, largest 0.15-1.2 m: the shape of a board or tray
  HANDS     (with --hands) the drawn box overlaps that pixel box

Then, per frame, the dispatches that feed named draws' argument records
(snapshots whose head says '(feeds <program>)') and every binding of any
snapshot whose ~submit line differs from what the card held at the op (a host
copy not current: STALE), with the rc<slot>.<word> bindings (views picked from
the heap by a root constant: the cull passes' instance records) named first.

Controls, per frame, before any decision (CONTROL lines): every projected draw
that passed samples must project IN (else the projection is wrong: no OFF
verdict of that run counts), and, with statistics, must have clip-in above 0
(else the driver does not count the clipper for these pipelines: no no-prims
or clipped verdict of that run counts). CANDIDATE lines are the projected
draws that are IN and passed 0 samples.

Cull coverage (COVER lines), for the feeders whose code is decoded
(9f017d90: work item = t77 word 2 + 4 * group, instance = item & 0xffff;
3b471c12: instance = group; both: record = word 0 + 24 * instance, matrix =
word 1 + 48 * (record word 1 & 0xffffff), the words of t77 = s0+8, read in
heap 17 = rc1.1): how many of the instances and matrices the dispatch reads
lie in the rc windows of the run. SHORT means the windows miss some, so a
missing STALE line says nothing about those; the line says the window sizes
that would hold them. RECORD lines: for each named indirect draw whose
argument record lies in a 9f017d90 feeder's u8 (s0+32; the record is
slot * stride bytes in, stride = root constant u5 & 0x3ffffff from the ops
listing, 0x20 in bp3), the covered instances whose record word 4 bits 20-29
name that slot: the draw's own instance records.

STALE lines: a ~submit that differs from the card. 'STALE' when the ~title
state says no shader writes are pending over those bytes; 'STALE?' when some
are (a card pass may have written them: title memory is then the older one)
or the state is not known. 'lags frame M op K' when the card's bytes equal
what title memory held at an earlier captured submission of the same range:
the copy is a generation behind.

Decision for a draw that is missing on screen (see the report of the run):
  verdict OFF                -> the title's own data place it off screen (or
                                the positions or matrix it was given are wrong)
  verdict IN, args x 0       -> the title's cull dropped an on-screen object:
                                read its feeders' STALE lines (our stale copy
                                of what the cull reads) before suspecting the
                                cull's own inputs (depth pyramid, camera)
  verdict IN, args x > 0, clamped 0 -> our clamp emptied it
  verdict IN, stats no-prims -> groups ran, no primitive reached the clipper
  verdict IN, stats clipped  -> the card clipped what the CPU keeps: the
                                transform on the card differs from the bytes
  verdict IN, no-pixels / late-fail -> depth, stencil, discard or face cull
"""
import math
import os
import re
import struct
import sys

HEAD = re.compile(r'^#(\d+) (order )?\[(.*)\] op (\d+) submission (\d+)(?: run (\d+) presented (\d+))?')
AFTER = re.compile(r'^\s+~after (\S+) at (0x[0-9a-f]+) bytes (\d+)(.*?)(?: \[(.*)\])?: (.*)$')
SUBMIT = re.compile(r'^\s+~submit (\S+) at (0x[0-9a-f]+) bytes (\d+)(?: differ (\d+) of (\d+) words)?(?:: (.*))?$')
PROBE = re.compile(r'^op (\d+) list (0x[0-9a-f]+) samples (\S+) .*?(?: stats (?:clip (\d+) (\d+) ps (\d+) (\S+)|-|unresolved))? \[')
TITLE = re.compile(r'^\s+~title (\S+) at (0x[0-9a-f]+) bytes (\d+)')
PENDING = re.compile(r'shader writes not copied back over (\d+) bytes')
VIA = re.compile(r'from word (0x[0-9a-f]+) at s0\+8\+0x([0-9a-f]+)')
DISPATCH = re.compile(r'^dispatch (\d+)x(\d+)x(\d+)')
U5 = re.compile(r'^(\d+) list \S+ .*?\bu5=(0x[0-9a-f]+)')
LAYOUT = {
    '093c6454': dict(rec='s1+0', mesh='s1+24', mat='s1+40', cb='s1+48'),
    'e63c35e6': dict(rec='s1+0', mesh='s1+16', mat='s1+32', cb='s1+40'),
    '5bd95fde': dict(rec='s1+0', mesh='s1+32', mat='s1+56', cb='s1+80'),
}
W, H = 960, 540
WORDS = re.compile(r'^[0-9a-f]{8}$')


def f32(w):
    return struct.unpack('<f', struct.pack('<I', w))[0]


def as_words(text):
    out = []
    for t in text.split():
        if not WORDS.match(t):
            return None
        out.append(int(t, 16))
    return out


def read_snaps(path):
    """The snapshots of one after-buffers file: head fields; ~after words and
    sizes by label (the first line of a label) and every ~after line
    ('wins'); every ~submit line ('subs', with differ count and words, by
    label the first); the ~title state's pending shader-write bytes by
    (label, address, bytes)."""
    snaps = []
    cur = None
    for line in open(path, errors='replace'):
        m = HEAD.match(line)
        if m:
            if m.group(2):
                cur = None
                continue
            why = m.group(3)
            feeds = re.search(r'\(feeds ([0-9a-f ]+)\) in list (0x[0-9a-f]+)', why)
            named = re.search(r'\(([0-9a-f]{16})[^)]*\) in list (0x[0-9a-f]+)', why)
            prog = (feeds or named).group(1).split()[0] if (feeds or named) else '?'
            lst = (feeds or named).group(2) if (feeds or named) else '?'
            cur = dict(prog=prog, feeder=bool(feeds), list=lst, why=why, op=int(m.group(4)),
                       run=m.group(6), after={}, submit={}, info={}, wins=[], subs=[], pending={})
            snaps.append(cur)
            continue
        if cur is None:
            continue
        a = AFTER.match(line)
        if a:
            label = a.group(1)
            words = as_words(a.group(6))
            addr, size = int(a.group(2), 16), int(a.group(3))
            note, bracket = (a.group(4) or '').strip(), a.group(5) or ''
            cur['wins'].append(dict(label=label, addr=addr, len=size, note=note, bracket=bracket, words=words))
            if label not in cur['after']:
                cur['after'][label] = words
                cur['info'][label] = (addr, size, note, bracket)
            continue
        s = SUBMIT.match(line)
        if s:
            label = s.group(1)
            differ = int(s.group(4)) if s.group(4) is not None else None
            words = as_words(s.group(6)) if s.group(6) else None
            cur['subs'].append(dict(label=label, addr=int(s.group(2), 16), len=int(s.group(3)), differ=differ, words=words))
            if label not in cur['submit']:
                cur['submit'][label] = (differ, words)
            continue
        t = TITLE.match(line)
        if t:
            p = PENDING.search(line)
            cur['pending'][(t.group(1), int(t.group(2), 16), int(t.group(3)))] = int(p.group(1)) if p else None
    return snaps


def read_probe(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, errors='replace'):
        m = PROBE.match(line)
        if not m:
            continue
        stats = None
        if m.group(4) is not None:
            stats = (int(m.group(4)), int(m.group(5)), int(m.group(6)), m.group(7))
        out[int(m.group(1))] = (m.group(3), stats)
    return out


def positions(win, w54):
    """The decoded positions of a pool window (None: killed) and the count."""
    if not win:
        return 0, []
    count = win[0]
    raw = b''.join(struct.pack('<I', x) for x in win)
    stride = 12 if w54 & 0x20000000 else 4 if w54 & 0x10000000 else 8
    n = min(count, max(0, (len(raw) - 32) // stride))
    out = []
    q24, q16 = f32(0x34c00001), f32(0x38c000c0)
    for i in range(n):
        o = 32 + stride * i
        if stride == 12:
            a, b, c = struct.unpack_from('<III', raw, o)
            out.append(None if a & b & c == 0xffffffff else (f32(a), f32(b), f32(c)))
        elif stride == 4:
            (a,) = struct.unpack_from('<I', raw, o)
            if a == 0xffffffff:
                out.append(None)
                continue
            out.append(tuple(-3.0 + 6.0 * ((a >> s) & 0x3ff) / 1023.0 for s in (0, 10, 20)))
        else:
            a, b = struct.unpack_from('<II', raw, o)
            if a & b == 0xffffffff:
                out.append(None)
                continue
            x = a >> 8
            y = (a & 0xff) | ((b & 0xff) << 8) | (((b >> 8) & 0xff) << 16)
            out.append((-3.0 + x * q24, -3.0 + y * q24, -3.0 + (b >> 16) * q16))
    return count, out


def row_times(p, m):
    return tuple(p[0] * m[c] + p[1] * m[4 + c] + p[2] * m[8 + c] + m[12 + c] for c in range(4))


def triangles(mw):
    """(vertex index list, local triangles) per meshlet of a meshlet view."""
    if not mw or len(mw) < 3:
        return None
    raw = b''.join(struct.pack('<I', x) for x in mw)
    w0, w1 = mw[0], mw[1]
    base = ((w0 << 4) & 0x1ffff0) | 12
    out = []
    try:
        for m in range(w0 & 0x1ffff):
            a, b = mw[3 + 4 * m], mw[4 + 4 * m]
            nv, npr = (a & 0x7f) + 1, ((a >> 7) & 0x7f) + 1
            poff = ((a << 1) & 0x10000) | (b >> 16)
            voff = ((a << 2) & 0x10000) | (b & 0xffff)
            vidx = [struct.unpack_from('<H', raw, base + 4 * w1 + 2 * (voff + j))[0] for j in range(nv)]
            tris = []
            for i in range(npr):
                (pw,) = struct.unpack_from('<I', raw, base + 4 * (poff + i))
                t = (pw & 0x7f, (pw >> 7) & 0x7f, (pw >> 14) & 0x7f)
                if max(t) < nv:
                    tris.append(tuple(vidx[k] for k in t))
            out.append(tris)
    except (IndexError, struct.error):
        return None
    return out


def outside_side(clips):
    sides = set()
    for x, y, z, w in clips:
        if w <= 0:
            sides.add('behind')
        elif y < -w:
            sides.add('below')
        elif y > w:
            sides.add('above')
        elif x < -w:
            sides.add('left')
        elif x > w:
            sides.add('right')
        elif z < 0 or z > w:
            sides.add('far')
    return sides.pop() if len(sides) == 1 else 'mixed'


def tri_drawn(c):
    # A triangle is kept if it is not wholly outside one clip plane.
    planes = (lambda v: v[3] + v[0], lambda v: v[3] - v[0], lambda v: v[3] + v[1],
              lambda v: v[3] - v[1], lambda v: v[2], lambda v: v[3] - v[2])
    return all(any(p(v) >= 0 for v in c) for p in planes)


def rigid_local(hdr, d0, d1):
    """One 24:24:16 vertex of a rigid mesh (4332a100adad3d40, 0x248-0x2ec):
    A = d0 >> 8, B = d0 & 0xff | (d1 & 0xffff) << 8, C = d1 >> 16, scaled by
    the floats at bytes 0x70/0x74/0x78 plus 0x60/0x64/0x68 of the root SRV;
    byte 0x6c swaps the axes; local (x, y, z) = (v8, v6, v5)."""
    s = [f32(x) for x in hdr[24:31]]
    a = (d0 >> 8) * s[4] + s[0]
    b = ((d0 & 0xff) | ((d1 & 0xffff) << 8)) * s[5] + s[1]
    c = (d1 >> 16) * s[6] + s[2]
    v5, v6, v8 = (a, b, c) if hdr[27] == 0 else (a, c, b) if hdr[27] == 1 else (c, b, a)
    return (v8, v6, v5)


def rigid_box(hdr):
    """The 8 corners of the quantization box: every vertex lies inside."""
    lo = rigid_local(hdr, 0, 0)
    hi = rigid_local(hdr, 0xffffffff, 0xffffffff)
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def project_rigid(s, hands):
    """4332a100adad3d40 (plane/dis/4332.txt): positions in the root SRV
    (rootsrv3), stream word 0: stride (w >> 3) & 60, offset (w >> 7) &
    0x1fffffc (0x248-0x280); world = [p, 1] times the 4x4 at s1+32 bytes
    0-63 (0x7b4-0x870); clip = world times b0 = s1+40 bytes 0x160-0x19f
    (0x850-0x8c0); pos0 = v17..v20 (0xc0c). Only the window's vertices are
    projected; the quantization box bounds the rest (box ... in the line)."""
    a = s['after']
    sub = s['submit'].get('s1+40')
    cb = sub[1] if sub and sub[1] else a.get('s1+40')
    hdr, mat = a.get('rootsrv3'), a.get('s1+32')
    head = '%s %s' % (s['prog'][:8], s['why'].split(' [')[0])
    view = s['info'].get('s1+16', (0, 0))[1]
    mat_at = s['info'].get('s1+32', (0,))[0]
    if not hdr or len(hdr) < 32 or not mat or len(mat) < 16 or not cb or len(cb) < 0x1a0 // 4:
        return head, 'view=%s missing root SRV, matrix or b0 bytes' % view, None
    M = [f32(x) for x in mat[:16]]
    V = [f32(x) for x in cb[0x160 // 4:0x1a0 // 4]]
    stride, off = (hdr[0] >> 3) & 60, (hdr[0] >> 7) & 0x1fffffc
    raw = b''.join(struct.pack('<I', x) for x in hdr)
    n = (len(raw) - off) // stride if stride and len(raw) > off else 0
    pos = [rigid_local(hdr, *struct.unpack_from('<II', raw, off + stride * i)) for i in range(n)]
    if not pos:
        return head, 'view=%s no vertex of the stream in the rootsrv3 window' % view, None

    def clip(p):
        w = row_times(p, M)
        return tuple(w[0] * V[c] + w[1] * V[4 + c] + w[2] * V[8 + c] + w[3] * V[12 + c] for c in range(4))
    clips = [clip(p) for p in pos]
    boxc = [clip(p) for p in rigid_box(hdr)]
    lo = [min(p[k] for p in pos) for k in range(3)]
    hi = [max(p[k] for p in pos) for k in range(3)]
    ext = sorted((hi[k] - lo[k] for k in range(3)), reverse=True)
    inside = sum(1 for x, y, z, w in clips if w > 0 and -w <= x <= w and -w <= y <= w and 0 <= z <= w)
    box_in = sum(1 for x, y, z, w in boxc if w > 0 and -w <= x <= w and -w <= y <= w and 0 <= z <= w)
    text = 'view=%s mat=%#x ext=%.2f/%.2f/%.2f (%d of the stream in the window)' % (view, mat_at, *ext, n)
    flags = []
    if ext[0] and ext[2] / ext[0] < 0.12 and 0.15 <= ext[0] <= 1.2:
        flags.append('FLAT')
    front = [c for c in clips if c[3] > 0]
    if front:
        nx = [c[0] / c[3] for c in front]
        ny = [c[1] / c[3] for c in front]
        px = ((min(nx) * 0.5 + 0.5) * W, (max(nx) * 0.5 + 0.5) * W)
        py = ((0.5 - max(ny) * 0.5) * H, (0.5 - min(ny) * 0.5) * H)
        text += ' | ndc x %.2f..%.2f y %.2f..%.2f w %.2f..%.2f | px x %.0f..%.0f y %.0f..%.0f' % (
            min(nx), max(nx), min(ny), max(ny), min(c[3] for c in front), max(c[3] for c in front), *px, *py)
        if hands and px[0] <= hands[2] and px[1] >= hands[0] and py[0] <= hands[3] and py[1] >= hands[1]:
            flags.append('HANDS')
    text += ' | in %d/%d box %d/8' % (inside, len(clips), box_in)
    if inside:
        verdict = 'IN'
    elif not box_in and outside_side(boxc) != 'mixed':
        verdict = 'OFF-' + outside_side(boxc)
    else:
        # The window's vertices are out but the box straddles: the rest of
        # the mesh may reach the view.
        verdict = 'IN?'
    return head, text, ' '.join([verdict] + flags)


def project(s, hands):
    """The line for one snapshot of a known program, or None."""
    if s['prog'][:8] == '4332a100':
        return project_rigid(s, hands)
    lay = LAYOUT.get(s['prog'][:8])
    if not lay:
        return None
    a = s['after']

    def words(label):
        sub = s['submit'].get(label)
        if sub and sub[1]:
            return sub[1]
        return a.get(label)
    rec, mat, cb = a.get(lay['rec']), a.get(lay['mat']), words(lay['cb'])
    head = '%s %s' % (s['prog'][:8], s['why'].split(' [')[0])
    view = s['info'].get(lay['mesh'], (0, 0))[1]
    mat_at = s['info'].get(lay['mat'], (0,))[0]
    if not rec or len(rec) <= 0x54 // 4 or not mat or len(mat) < 16 or not cb or len(cb) < 0x1a0 // 4:
        return head, 'view=%s missing record, matrix or b0 bytes' % view, None
    w54 = rec[0x54 // 4]
    pool = 's0+672' if (w54 >> 24) & 3 else 's0+264'
    count, pos = positions(a.get(pool), w54)
    if not pos:
        return head, 'view=%s no %s window (word 0x54 %08x)' % (view, pool, w54), None
    M = [f32(x) for x in mat[:16]]
    V = [f32(x) for x in cb[0x160 // 4:0x1a0 // 4]]
    good = [p for p in pos if p is not None]
    lo = [min(p[k] for p in good) for k in range(3)]
    hi = [max(p[k] for p in good) for k in range(3)]
    ext = sorted((hi[k] - lo[k] for k in range(3)), reverse=True)
    clips = [None if p is None else row_times(row_times(p, M)[:3], V) for p in pos]
    live = [c for c in clips if c is not None]
    inside = sum(1 for x, y, z, w in live if w > 0 and -w <= x <= w and -w <= y <= w and 0 <= z <= w)
    front = [c for c in live if c[3] > 0]
    tris = triangles(a.get(lay['mesh']))
    drawn = total = None
    if tris is not None:
        drawn = total = 0
        for t in (t for m in tris for t in m):
            if max(t) >= len(clips) or any(clips[i] is None for i in t):
                continue
            total += 1
            drawn += tri_drawn([clips[i] for i in t])
    text = 'view=%s mat=%#x ext=%.2f/%.2f/%.2f' % (view, mat_at, *ext)
    flags = []
    if ext[0] and ext[2] / ext[0] < 0.12 and 0.15 <= ext[0] <= 1.2:
        flags.append('FLAT')
    if front:
        nx = [c[0] / c[3] for c in front]
        ny = [c[1] / c[3] for c in front]
        ws = [c[3] for c in front]
        px = ((min(nx) * 0.5 + 0.5) * W, (max(nx) * 0.5 + 0.5) * W)
        py = ((0.5 - max(ny) * 0.5) * H, (0.5 - min(ny) * 0.5) * H)
        text += ' | ndc x %.2f..%.2f y %.2f..%.2f w %.2f..%.2f | px x %.0f..%.0f y %.0f..%.0f' % (
            min(nx), max(nx), min(ny), max(ny), min(ws), max(ws), *px, *py)
        if hands and px[0] <= hands[2] and px[1] >= hands[0] and py[0] <= hands[3] and py[1] >= hands[1]:
            flags.append('HANDS')
    text += ' | in %d/%d' % (inside, len(live))
    if total is not None:
        text += ' tris %d/%d' % (drawn, total)
    visible = inside > 0 or bool(drawn)
    verdict = 'IN' if visible else 'OFF-' + outside_side(live)
    return head, text, ' '.join([verdict] + flags)


def args_text(s):
    out = []
    for label in ('args', 'clamped'):
        w = s['after'].get(label)
        if w:
            out.append('%s %d' % (label, w[0]))
    return ' / '.join(out)


def groups_of(s):
    """Groups a dispatch ran in x: its clamped (else title) argument record,
    or its head's 'dispatch XxYxZ'; None if not known."""
    for label in ('clamped', 'args'):
        w = s['after'].get(label)
        if w:
            return w[0]
    m = DISPATCH.match(s['why'])
    return int(m.group(1)) if m else None


def rc_windows(s):
    """The rc windows of a snapshot found through t77 (s0+8) words 0, 1, 2:
    {offset of the word: window}."""
    out = {}
    for w in s['wins']:
        if not w['label'].startswith('rc'):
            continue
        m = VIA.search(w['note'])
        if m and w['words'] is not None:
            out.setdefault(int(m.group(2), 16), w)
    return out


def cover(s):
    """For a feeder whose code is decoded, what it reads against what the rc
    windows hold; None for other programs."""
    prog = s['prog'][:8]
    if prog not in ('9f017d90', '3b471c12'):
        return None
    groups = groups_of(s)
    win = rc_windows(s)
    out = dict(prog=prog, groups=groups, slots={}, short=[], need={})
    recs, mats, work = win.get(0), win.get(4), win.get(8)
    if groups is None or recs is None or mats is None or (prog == '9f017d90' and work is None):
        out['missing'] = [n for n, w in (('records', recs), ('matrices', mats), ('work list', work)) if w is None]
        if groups is None:
            out['missing'].append('groups')
        return out
    if prog == '9f017d90':
        items = work['words'][:groups]
        out['items'] = (len(items), groups)
        if len(items) < groups:
            out['short'].append('work list')
            out['need']['work'] = 4 * groups
        insts = [w & 0xffff for w in items]
    else:
        insts = list(range(groups))
    rw, mw = recs['words'], mats['words']
    nrec, nmat = len(rw) // 6, len(mw) // 12
    out['insts'] = (len(insts), max(insts) if insts else -1, nrec)
    covered = [i for i in insts if i < nrec]
    if len(covered) < len(insts):
        out['short'].append('records')
        out['need']['records'] = 24 * (max(insts) + 1)
    mat_ix = [rw[6 * i + 1] & 0xffffff for i in covered]
    out['mats'] = (len(mat_ix), max(mat_ix) if mat_ix else -1, nmat)
    if any(m >= nmat for m in mat_ix):
        out['short'].append('matrices')
        out['need']['matrices'] = 48 * (max(mat_ix) + 1)
    if prog == '9f017d90':
        for i in covered:
            out['slots'].setdefault((rw[6 * i + 4] >> 20) & 0x3ff, []).append(i)
    return out


def cover_text(c):
    if c.get('missing'):
        return 'no %s in the dump: coverage not known' % ', '.join(c['missing'])
    parts = ['groups %d' % c['groups']]
    if 'items' in c:
        parts.append('work items in window %d/%d' % c['items'])
    parts.append('instances %d max %d (records window holds %d)' % c['insts'])
    parts.append('matrices %d max %d (window holds %d)' % c['mats'])
    if c['short']:
        need = ', '.join('%s %#x bytes' % kv for kv in sorted(c['need'].items()))
        parts.append('SHORT (%s): need %s' % (', '.join(c['short']), need))
    else:
        parts.append('FULL')
    return ', '.join(parts)


def read_u5(path, ops):
    """Root constant u5 of the listed ops, from frame-<n>-ops.txt."""
    out = {}
    if not ops or not os.path.exists(path):
        return out
    for line in open(path, errors='replace'):
        m = U5.match(line)
        if m and int(m.group(1)) in ops:
            out[int(m.group(1))] = int(m.group(2), 16)
    return out


def records_of(s, feeders, u5):
    """For a named indirect draw: (feeder op, slot, its instances or None
    when no covered record names the slot, covered count) for each 9f017d90
    feeder whose u8 (s0+32) holds the draw's argument record."""
    at = s['info'].get('args')
    if not at:
        return []
    out = []
    for f, c in feeders:
        if c is None or c['prog'] != '9f017d90' or 's0+32' not in f['info'] or 'insts' not in c:
            continue
        base, size = f['info']['s0+32'][0], f['info']['s0+32'][1]
        lens = [w['len'] for w in f['wins'] if w['label'] == 's0+32']
        size = max([size] + lens)
        if not base <= at[0] < base + size:
            continue
        stride = (u5.get(f['op'], 0x20) & 0x3ffffff) or 0x20
        slot = (at[0] - base) // stride
        out.append((f['op'], slot, c['slots'].get(slot), sum(len(v) for v in c['slots'].values()), stride))
    return out


def stale_lines(f, snaps, history):
    """STALE lines of one frame (rc bindings first); adds the frame's lines
    to `history` ((address, bytes) -> [(frame, op, submit words hash)])."""
    out = []
    for s in snaps:
        rows = []
        for sub in s['subs']:
            if not sub['differ']:
                continue
            card = next((w for w in s['wins'] if (w['label'], w['addr'], w['len']) == (sub['label'], sub['addr'], sub['len'])), None)
            pending = s['pending'].get((sub['label'], sub['addr'], sub['len']), 'unknown')
            kind = 'STALE' if pending == 0 else 'STALE?'
            why = '' if pending == 0 else ' (shader writes pending over %s bytes)' % pending if pending not in (None, 'unknown') else ' (state not known)'
            lag = ''
            if card and card['words'] is not None:
                h = hash(tuple(card['words']))
                for (pf, pop, ph) in history.get((sub['addr'], sub['len']), []):
                    if ph == h:
                        lag = ' lags frame %d op %d' % (pf, pop)
                        break
            note = (' ' + card['note']) if card and card['note'] else ''
            rows.append((not sub['label'].startswith('rc'), '%s %s at %#x+%#x%s differ %d%s%s' % (
                kind, sub['label'], sub['addr'], sub['len'], note, sub['differ'], why, lag)))
        rows.sort(key=lambda r: r[0])
        for _, text in rows:
            out.append('%d op %d %s%s: %s' % (f, s['op'], s['prog'][:8], ' (feeder)' if s['feeder'] else '', text))
    for s in snaps:
        for sub in s['subs']:
            if sub['differ'] is None:
                continue
            words = sub['words']
            if words is None and sub['differ'] == 0:
                card = next((w for w in s['wins'] if (w['label'], w['addr'], w['len']) == (sub['label'], sub['addr'], sub['len'])), None)
                words = card['words'] if card else None
            if words is not None:
                history.setdefault((sub['addr'], sub['len']), []).append((f, s['op'], hash(tuple(words))))
    return out


def control(f, rows):
    """CONTROL and CANDIDATE lines of one frame from its projected rows
    (op, verdict, samples, stats); and (projection fails, statistics fails,
    drawn draws, drawn with statistics)."""
    out = []
    drawn = [r for r in rows if r[2].isdigit() and int(r[2]) > 0]
    off = [r for r in drawn if not r[1].startswith('IN')]
    with_stats = [r for r in drawn if r[3]]
    uncounted = [r for r in with_stats if r[3][0] == 0]
    for r in off:
        out.append('%d op %d CONTROL-FAIL projection: %s samples but %s' % (f, r[0], r[2], r[1]))
    for r in uncounted:
        out.append('%d op %d CONTROL-FAIL statistics: %s samples, clip-in 0 (%s)' % (f, r[0], r[2], r[3][3]))
    for r in rows:
        if r[1].startswith('IN') and r[2] == '0':
            out.append('%d op %d CANDIDATE: %s, 0 samples%s' % (f, r[0], r[1], (' stats clip %d %d ps %d %s' % r[3]) if r[3] else ''))
    proj = 'VOID' if off else ('OK' if drawn else 'NO DRAWN DRAW')
    stat = 'none' if not with_stats else ('VOID' if uncounted else 'OK')
    out.insert(0, '%d CONTROL: %d drawn draws projected, %d IN, %d OFF; statistics on %d, clip-in above 0 on %d -> projection %s, statistics %s' % (
        f, len(drawn), len(drawn) - len(off), len(off), len(with_stats), len(with_stats) - len(uncounted), proj, stat))
    return out, (len(off), len(uncounted), len(drawn), len(with_stats))


def self_test():
    """Synthetic dumps: a flat board in front of an identity-like camera is
    IN and FLAT; the same board 3 units lower is OFF-below; a probe line
    with statistics is read; a 9f017d90 feeder's rc windows give its
    coverage and the named draw's own record; the controls and the STALE
    kinds (and a lag across frames) come out as described."""
    import tempfile

    def hexw(ws):
        return ' '.join('%08x' % (w & 0xffffffff) for w in ws)

    def fw(v):
        return struct.unpack('<I', struct.pack('<f', v))[0]
    # A 0.5 x 0.3 x 0.01 board: float3 positions (word 0x54 bit 29, pool s0+672).
    pts = [(x, y, z) for x in (-0.25, 0.25) for y in (-0.15, 0.15) for z in (0.0, 0.01)]
    pool = [len(pts), 0xdeadbeef] + [0] * 6 + [fw(c) for p in pts for c in p]
    rec = [0] * 32
    rec[0x54 // 4] = 0x21000000
    # Camera: clip x = X, y = Y, z = 0.15, w = Z + 2 (row vectors).
    vp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0.15, 2]

    def snap(n, op, dy, args, at):
        mat = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, dy, 0, 1] + [0] * 16
        cb = [0] * (0x160 // 4) + vp + [0] * 32
        return '\n'.join([
            '#%d [indirect kind 10 max 1 at %#x [mesh 093c64546c55554e, pixel 818a] (093c64546c55554e) in list 0x7f00] op %d submission 9 run 1 presented 1' % (n, at, op),
            '    ~after args at %#x bytes 12 [copy 1]: %s' % (at, hexw([args, 1, 1])),
            '    ~after clamped at %#x bytes 12 [clamp scratch +0x0]: %s' % (at, hexw([args, 1, 1])),
            '    ~after s0+672 at 0x5020 bytes %d window +0x20 from word 0x21000002 at s1+0+0x54 [copy 2]: %s' % (4 * len(pool), hexw(pool)),
            '    ~after s1+0 at 0x2000 bytes 128 [copy 1]: %s' % hexw(rec),
            '    ~after s1+40 at 0x3000 bytes 128 [copy 1]: %s' % hexw([fw(v) for v in mat]),
            '    ~after s1+48 at 0x4000 bytes %d [copy 1 constants filled at submission]: %s' % (4 * len(cb), hexw([fw(v) for v in cb])),
            '    ~submit s1+48 at 0x4000 bytes %d differ 0 of %d words' % (4 * len(cb), len(cb)),
        ])
    # A 9f017d90 feeder: t77 words (records 0x0, matrices 0x1000, work
    # 0x2000), 3 groups, the work list naming instances 0, 1 and 5 (5 lies
    # past the 4-record window); instance 1's record names slot 2 (word 4
    # bit 20) and matrix 3; u8 at 0x9000, so the draw at 0x9040 is slot 2.
    recs = [0] * 24
    recs[6 * 1 + 1] = 3
    recs[6 * 1 + 4] = 2 << 20
    mats = [0] * 48
    work = [0, 1, 5, 0]

    def feeder(frame_words):
        return '\n'.join([
            '#0 [indirect kind 2 max 1 at 0x8000 [compute 9f017d9011377efa] (feeds 9f017d9011377efa) in list 0x7f00] op 5 submission 9 run 0 presented 1',
            '    ~after args at 0x8000 bytes 12 [copy 1]: 00000003 00000001 00000001',
            '    ~after s0+8 at 0x7000 bytes 16 [copy 4]: 00000000 00001000 00002000 00000000',
            '    ~after s0+32 at 0x9000 bytes 4096 [copy 5]: 00000000',
            '    ~after rc1.1 at 0xb10000 bytes 4096 [copy 3 gpu 0x10 card heap 17]: 00000001',
            '    ~after rc1.1 at 0xb10000 bytes 96 from word 0x00000000 at s0+8+0x0 [copy 3 gpu 0x10 card heap 17]: %s' % hexw(recs),
            '    ~title rc1.1 at 0xb10000 bytes 96 differ 1 of 24 words [1 pages; shader writes not copied back over 0 bytes]',
            '    ~submit rc1.1 at 0xb10000 bytes 96 differ 1 of 24 words: %s' % hexw(frame_words),
            '    ~after rc1.1 at 0xb11000 bytes 192 from word 0x00001000 at s0+8+0x4 [copy 3 gpu 0x10 card heap 17]: %s' % hexw(mats),
            '    ~title rc1.1 at 0xb11000 bytes 192 differ 0 of 48 words [1 pages; shader writes not copied back over 64 bytes]',
            '    ~submit rc1.1 at 0xb11000 bytes 192 differ 2 of 48 words: %s' % hexw([7, 7] + mats[2:]),
            '    ~after rc1.1 at 0xb12000 bytes 16 from word 0x00002000 at s0+8+0x8 [copy 3 gpu 0x10 card heap 17]: %s' % hexw(work),
        ])
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'frame-1-after-buffers.txt'), 'w') as f:
            f.write('\n'.join([feeder(recs[:5] + [9] + recs[6:]), snap(1, 10, 0.0, 7, 0x9040), snap(2, 11, -3.0, 0, 0x9060)]) + '\n')
        with open(os.path.join(d, 'frame-1-probe.txt'), 'w') as f:
            f.write('probe of frame 1: ...\nop 10 list 0x7f00 samples 0 box off stats clip 12 12 ps 0 no-pixels [x]\n'
                    'op 11 list 0x7f00 samples 40 box off stats clip 0 0 ps 40 drawn-uncounted [x]\n')
        with open(os.path.join(d, 'frame-1-ops.txt'), 'w') as f:
            f.write('5 list 0x7f00 indirect kind 2 max 1 at 0x8000 [compute 9f017d9011377efa] | 9f017d9011377efa: u4=0x1 u5=0x20 [heap 32]\n')
        # Frame 3: the card holds what title memory held at frame 1's
        # submission (records with word 5 = 9): a generation behind.
        with open(os.path.join(d, 'frame-3-after-buffers.txt'), 'w') as f:
            f.write(feeder(recs).replace(hexw(recs), hexw(recs[:5] + [9] + recs[6:]), 1) + '\n')
        snaps = read_snaps(os.path.join(d, 'frame-1-after-buffers.txt'))
        probe = read_probe(os.path.join(d, 'frame-1-probe.txt'))
        history, totals = {}, [0, 0, 0, 0]
        lines = report_frame(d, 1, snaps, None, history, totals)
        later = report_frame(d, 3, read_snaps(os.path.join(d, 'frame-3-after-buffers.txt')), None, history, totals)
    assert [s['feeder'] for s in snaps] == [True, False, False], snaps
    assert snaps[0]['submit']['rc1.1'][0] == 1 and 'heap 17' in snaps[0]['info']['rc1.1'][3]
    assert len([w for w in snaps[0]['wins'] if w['label'] == 'rc1.1']) == 4
    _, text, verdict = project(snaps[1], (400, 200, 560, 340))
    assert verdict == 'IN FLAT HANDS', (text, verdict)
    assert 'in 8/8' in text, text
    _, text, verdict = project(snaps[2], None)
    assert verdict == 'OFF-below FLAT', (text, verdict)
    assert args_text(snaps[1]) == 'args 7 / clamped 7'
    assert probe[10] == ('0', (12, 12, 0, 'no-pixels')), probe
    c = cover(snaps[0])
    assert c['items'] == (3, 3) and c['insts'] == (3, 5, 4) and c['short'] == ['records'], c
    assert c['need'] == {'records': 24 * 6} and c['slots'] == {0: [0], 2: [1]}, c
    text = '\n'.join(lines)
    assert '1 op 10 RECORD slot 2 (stride 0x20) in feeder op 5: instances 1' in text, text
    assert '1 op 11 RECORD slot 3 (stride 0x20) in feeder op 5: no record among the 2 covered instances names it' in text, text
    assert 'COVER 9f017d90: groups 3, work items in window 3/3, instances 3 max 5 (records window holds 4), matrices 2 max 3 (window holds 4), SHORT (records): need records 0x90 bytes' in text, text
    assert '1 op 10 CANDIDATE: IN FLAT, 0 samples stats clip 12 12 ps 0 no-pixels' in text, text
    assert '1 op 11 CONTROL-FAIL projection: 40 samples but OFF-below FLAT' in text, text
    assert '1 op 11 CONTROL-FAIL statistics: 40 samples, clip-in 0 (drawn-uncounted)' in text, text
    assert '1 CONTROL: 1 drawn draws projected, 0 IN, 1 OFF; statistics on 1, clip-in above 0 on 0 -> projection VOID, statistics VOID' in text, text
    assert '1 op 5 9f017d90 (feeder): STALE rc1.1 at 0xb10000+0x60 from word 0x00000000 at s0+8+0x0 differ 1' in text, text
    assert 'STALE? rc1.1 at 0xb11000+0xc0 from word 0x00001000 at s0+8+0x4 differ 2 (shader writes pending over 64 bytes)' in text, text
    assert ' lags ' not in text, text
    assert any('STALE rc1.1 at 0xb10000+0x60' in l and l.endswith('lags frame 1 op 5') for l in later), later
    assert totals == [1, 1, 1, 1], totals
    print('self-test passed')
    return 0


def main(argv):
    if argv[1:] == ['--self-test']:
        return self_test()
    if len(argv) < 4:
        print(__doc__)
        return 2
    run, first, last = argv[1], int(argv[2]), int(argv[3])
    hands = None
    if '--hands' in argv:
        hands = tuple(float(v) for v in argv[argv.index('--hands') + 1].split(','))
    history = {}
    totals = [0, 0, 0, 0]
    for f in range(first, last + 1):
        path = os.path.join(run, 'frame-%d-after-buffers.txt' % f)
        if not os.path.exists(path):
            continue
        for line in report_frame(run, f, read_snaps(path), hands, history, totals):
            print(line)
    print('== CONTROL over the frames: %d drawn draws projected, %d of them OFF; %d with statistics, %d of them clip-in 0 -> projection %s, statistics %s' % (
        totals[2], totals[0], totals[3], totals[1],
        'VOID' if totals[0] else ('OK' if totals[2] else 'NOT CHECKED'),
        'VOID' if totals[1] else ('OK' if totals[3] else 'NOT CHECKED')))
    return 0


def report_frame(run, f, snaps, hands, history, totals):
    """The lines of one frame."""
    out = []
    probe = read_probe(os.path.join(run, 'frame-%d-probe.txt' % f))
    feeders = [(s, cover(s)) for s in snaps if s['feeder']]
    u5 = read_u5(os.path.join(run, 'frame-%d-ops.txt' % f), {s['op'] for s, c in feeders if c and c['prog'] == '9f017d90'})
    out.append('== frame %d: %d snapshots, %d of dispatches feeding named draws' % (f, len(snaps), len(feeders)))
    rows = []
    for s in snaps:
        if s['feeder']:
            continue
        got = project(s, hands)
        if got is None:
            continue
        head, text, verdict = got
        samples, stats = probe.get(s['op'], ('-', None))
        tail = 'samples %s' % samples
        if stats:
            tail += ' stats clip %d %d ps %d %s' % stats
        out.append('%d op %d %s | %s | %s | %s | %s' % (f, s['op'], head, text, verdict or '-', args_text(s) or 'direct', tail))
        if verdict:
            rows.append((s['op'], verdict, samples, stats))
        for fop, slot, insts, ncov, stride in records_of(s, feeders, u5):
            got_text = 'instances %s' % ' '.join(map(str, insts)) if insts else 'no record among the %d covered instances names it' % ncov
            out.append('%d op %d RECORD slot %d (stride %#x) in feeder op %d: %s' % (f, s['op'], slot, stride, fop, got_text))
    lines, counts = control(f, rows)
    out.extend(lines)
    for k in range(4):
        totals[k] += counts[k]
    for s, c in feeders:
        picked = sorted({w['label'] for w in s['wins'] if w['label'].startswith('rc')})
        heaps = ', '.join('%s %s' % (k, s['info'][k][3].split(' heap ')[-1] if ' heap ' in s['info'][k][3] else '?') for k in picked) or 'none'
        out.append('%d op %d FEEDS %s %s list %s | %s | picked %s' % (
            f, s['op'], ' '.join(s['why'].split('(feeds ')[1].split(')')[0].split()), s['prog'][:8], s['list'],
            args_text(s) or 'direct', heaps))
        if c is not None:
            out.append('%d op %d COVER %s: %s' % (f, s['op'], c['prog'], cover_text(c)))
    out.extend(stale_lines(f, snaps, history))
    return out


if __name__ == '__main__':
    sys.exit(main(sys.argv))
