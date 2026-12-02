#!/usr/bin/env -S python3 -I
"""tools/listing.py: queries over a frame's operation listing
(`frame-<n>-ops.txt`, written for VICTORY_CAPTURE_FRAMES / VICTORY_LIST_FRAMES
frames by crate::capture::op).

A LISTING is a path to a frame-<n>-ops.txt, or RUN:FRAME (`bl105:1200`: the
newest run folder named bl105-* under ~/sandbox/untrusted/home/repro).
A PROGRAM is a 16-digit shader hash, a unique prefix, or a name pattern
(tools/shader-names). An OBJECT is a title object (`0x7ff106cab200`, as the
listing names textures and buffers) or a title memory address (`0xcdf170000`):
an address matches every view whose range holds it.

  listing.py programs LISTING            programs of the frame: ops, kinds, names
  listing.py ops LISTING PROGRAM         the ops that run PROGRAM
  listing.py op LISTING N                op N in full (programs named, bindings one a line)
  listing.py bindings LISTING PROGRAM [--op N]
                                         what PROGRAM binds at op N (default: its first op)
  listing.py who LISTING OBJECT          every op that reads or writes OBJECT, in order
  listing.py order LISTING               submission order of the lists, their ops and
                                         programs; lists recorded but not submitted
  listing.py chain LISTING FROM TO       the passes between two programs: from TO's
                                         first op back through the last writer of each
                                         object it reads, to an op of FROM
  listing.py back LISTING PROGRAM [--depth N] [--op N]
                                         the producers of what PROGRAM reads, as a tree
  listing.py frames RUN [PATTERN]        per listed frame: ops, those submitted after the
                                         file's end, and the ops of programs matching PATTERN

Order: the title reuses its command list objects every frame, so a list's
ops are split into recordings by the SUBMIT lines that name it; recordings
run in the order of their SUBMIT lines (one FIFO graphics queue, handoff2
2026-12-02), within one in recording order. Recordings not submitted within
the file come last, by the order they ended. Held submissions really run at
their `RUN held` line; that is not modelled.

What a listing holds: every op recorded, and every submission made, while
the frame was being built (from the present before it to its own present,
crate::capture::op_at: frame = presented + 1). The title records the
frame's late passes (the tiled lighting among them) on threads that may
still be recording when the present of the frame is made: those ops go to
the next frame's file, which is not written unless that frame is listed
too. List frame N and N+1 (or a range) to see a whole frame.

Writers are matched to readers by title object (`of 0x7f..`) or by an
overlap of title memory (`at 0x...`, `buffer Some((address, bytes))`,
`mem=`); a texture written through a placed view (an address) and read
through its object (a handle) is not joined.
"""

import argparse
import os
import re
import sys
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rflib  # noqa: E402

HEAD = re.compile(r'^(\d+) list (0x[0-9a-f]+) (.*)$')
STAGES = re.compile(r'\b(compute|vertex|pixel|mesh|amplification|task|hull|domain|geometry) ([0-9a-f]{16})\b')
TARGET = re.compile(r'"(0x[0-9a-f]+) (\d+)x(\d+) f(\d+)(?: mem=(0x[0-9a-f]+)\+(0x[0-9a-f]+))?"')
DEPTH = re.compile(r'depth Some\("(0x[0-9a-f]+) (\d+)x(\d+) f(\d+)(?: mem=(0x[0-9a-f]+)\+(0x[0-9a-f]+))?"\)')
BINDING = re.compile(r'"([0-9a-f]{16}) (Srv|Uav|Cbv|Sampler) ([^:"]+): ([^"]*)"')
SUBMIT = re.compile(r'SUBMIT queue kind (\S+) held (\w+) lists \[([^\]]*)\]')


class Op:
    __slots__ = ('n', 'list', 'text', 'kind', 'programs', 'targets', 'depth', 'bindings', 'reads', 'writes', 'line')

    def __init__(self, n, lst, text, line):
        self.n, self.list, self.text, self.line = n, lst, text, line
        self.programs, self.targets, self.depth, self.bindings = [], [], None, []
        self.reads, self.writes = [], []   # (object or None, address range or None, label)

    def finish(self):
        t = self.text
        head = t.split(' | ', 1)[0]
        words = head.split()
        k = ' '.join(words[:2]) if words else ''
        for kind in ('indirect kind', 'dispatch', 'draw', 'indexed', 'mesh', 'copy to', 'copy resource', 'alias copy',
                     'SUBMIT queue', 'RUN held', 'HOST SUBMIT', 'DROPPED', 'WRITE VALUE', 'WAIT VALUE', 'texture upload',
                     'read back', 'host rt'):
            if head.startswith(kind):
                k = kind
                break
        self.kind = k
        bracket = re.search(r'\[((?:compute|vertex|pixel|mesh|amplification|task)[^\]]*)\]', head)
        if bracket:
            self.programs = STAGES.findall(bracket.group(1))
        m = re.search(r'targets \[([^\]]*)\]', head)
        if m:
            for h, w, hh, f, mem, ln in TARGET.findall(m.group(1)):
                self.targets.append((h, f'{w}x{hh} f{f}'))
                self.writes.append((h, rng(mem, ln), 'target'))
        m = DEPTH.search(head)
        if m:
            h, w, hh, f, mem, ln = m.groups()
            self.depth = (h, f'{w}x{hh} f{f}')
            self.writes.append((h, rng(mem, ln), 'depth'))
            self.reads.append((h, rng(mem, ln), 'depth'))
        for prog, cls, label, what in BINDING.findall(t):
            self.bindings.append((prog, cls, label, what))
            obj, r = view_object(what)
            if obj is None and r is None:
                continue
            tag = f'{cls} {label}'
            if cls == 'Uav':
                self.writes.append((obj, r, tag))
                self.reads.append((obj, r, tag))
            else:
                self.reads.append((obj, r, tag))
        if self.kind == 'copy to':
            m = re.match(r'copy to (0x[0-9a-f]+).*? from (0x[0-9a-f]+)', head)
            if m:
                self.writes.append((m.group(1), None, 'copy dst'))
                self.reads.append((m.group(2), None, 'copy src'))
        elif self.kind == 'copy resource':
            m = re.match(r'copy resource (0x[0-9a-f]+) to (0x[0-9a-f]+)', head)
            if m:
                self.reads.append((m.group(1), None, 'copy src'))
                self.writes.append((m.group(2), None, 'copy dst'))
        elif self.kind == 'alias copy':
            m = re.match(r'alias copy of (0x[0-9a-f]+) into (0x[0-9a-f]+)', head)
            if m:
                self.reads.append((m.group(1), None, 'alias src'))
                self.writes.append((m.group(2), None, 'alias dst'))


def rng(addr, length):
    if not addr:
        return None
    a = int(addr, 16)
    return (a, a + int(length, 16))


def view_object(what):
    """The title object and/or title address range a binding's text names."""
    obj = None
    m = re.search(r'\bof (0x[0-9a-f]+)', what) or re.search(r'uav resource (0x[0-9a-f]+)', what)
    if m:
        obj = m.group(1)
    r = None
    m = re.search(r'buffer Some\(\((\d+), (\d+)\)\)', what)
    if m:
        a = int(m.group(1))
        r = (a, a + max(1, int(m.group(2))))
    else:
        m = re.search(r'\bat (0x[0-9a-f]+)', what) or re.search(r'Constant\((0x[0-9a-f]+), (\d+)\)', what)
        if m:
            a = int(m.group(1), 16)
            n = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else 1
            r = (a, a + max(1, n))
    return obj, r


def open_listing(spec):
    if os.path.isfile(spec):
        return spec
    if ':' in spec:
        run, frame = spec.rsplit(':', 1)
        path = os.path.join(rflib.run_folder(run), f'frame-{frame}-ops.txt')
        if os.path.isfile(path):
            return path
        rflib.die(f'no listing {path}')
    rflib.die(f'not a listing: {spec} (a frame-<n>-ops.txt or RUN:FRAME)')


def parse(path):
    ops, cur = [], None
    with open(path, 'rb') as f:
        for i, raw in enumerate(f, 1):
            line = raw.decode('utf-8', 'replace').rstrip('\n')
            m = HEAD.match(line)
            if m:
                if cur:
                    cur.finish()
                cur = Op(int(m.group(1)), m.group(2), m.group(3), i)
                ops.append(cur)
            elif cur is not None:
                cur.text += ' ' + line.strip()
    if cur:
        cur.finish()
    return ops


class Frame:
    def __init__(self, path):
        self.path = path
        self.ops = parse(path)
        self.names = rflib.load_names()
        # Card order. The title reuses its command list objects frame after
        # frame, so a list's ops are split into recordings by the SUBMIT lines
        # that name it: the ops of a list recorded before a SUBMIT that names
        # it (and after the one before) are that submission's; ops after the
        # list's last SUBMIT in the file are submitted after the file ends
        # (ordered by when their recording ended). Held submissions run later
        # (`RUN held`); the order here is the SUBMIT lines' (one queue).
        self.submits = []
        for op in self.ops:
            if op.kind == 'SUBMIT queue':
                m = SUBMIT.search(op.text)
                if m:
                    lists = re.findall(r'0x[0-9a-f]+', m.group(3))
                    self.submits.append((op, m.group(1), m.group(2) == 'true', lists))
        work = [o for o in self.ops if o.list != '0x0' and o.kind not in ('SUBMIT queue', 'RUN held', 'HOST SUBMIT')]
        by_list = defaultdict(list)
        for o in work:
            by_list[o.list].append(o)
        subs_of = defaultdict(list)          # list -> [(submit op number, place in it)]
        for op, _, _, lists in self.submits:
            for i, lst in enumerate(lists):
                subs_of[lst].append((op.n, i))
        self.key, self.recording, self.after_end = {}, {}, []
        inf = float('inf')
        for lst, ops in by_list.items():
            subs = sorted(subs_of.get(lst, []))
            k = 0
            tail = []
            for o in sorted(ops, key=lambda o: o.n):
                while k < len(subs) and subs[k][0] < o.n:
                    k += 1
                if k < len(subs):
                    self.key[id(o)] = (subs[k][0], subs[k][1], o.n)
                    self.recording[id(o)] = f'submitted at #{subs[k][0]}'
                else:
                    tail.append(o)
            if tail:
                end = tail[-1].n
                for o in tail:
                    self.key[id(o)] = (inf, end, o.n)
                    self.recording[id(o)] = 'submitted after the file ends'
                self.after_end.append((lst, tail))
        self.order = sorted(work, key=lambda o: self.key[id(o)])
        self.pos = {id(o): i for i, o in enumerate(self.order)}
        self.rank = {lst for _, _, _, lists in self.submits for lst in lists}

    def name(self, h):
        v = self.names.get(h)
        return rflib.short_name(v[0]) if v else '?'

    def label(self, op):
        progs = ', '.join(f'{s} {h} {self.name(h)}' for s, h in op.programs)
        return f'#{op.n} {op.kind} [{progs}]' if progs else f'#{op.n} {op.kind}'

    def resolve(self, q):
        """Hashes a PROGRAM query names among this frame's programs."""
        ql = q.lower()
        hashes = {h for o in self.ops for _, h in o.programs}
        if re.fullmatch(r'[0-9a-f]{4,16}', ql):
            hits = sorted(h for h in hashes if h.startswith(ql))
        else:
            rx = re.compile(q, re.I)
            hits = sorted(h for h in hashes if rx.search(self.names.get(h, ('',))[0]))
        if not hits:
            rflib.die(f'{q}: no program of this frame matches')
        return hits

    def runs(self, hashes):
        hs = set(hashes)
        return [o for o in self.order if any(h in hs for _, h in o.programs)]


def touches(entry, obj, addr):
    o, r, _ = entry
    if obj is not None and o == obj:
        return True
    if addr is not None and r is not None and r[0] <= addr < r[1]:
        return True
    return False


def ranges_of(frame, obj):
    """Address ranges the listing gives a title object (its targets' mem=)."""
    out = set()
    for o in frame.ops:
        for e in o.writes + o.reads:
            if e[0] == obj and e[1]:
                out.add(e[1])
    return out


def same_object(a, b):
    """Two (object, range) entries name the same thing: the same object, or
    overlapping title memory."""
    if a[0] is not None and a[0] == b[0]:
        return True
    ra, rb = a[1], b[1]
    return ra is not None and rb is not None and ra[0] < rb[1] and rb[0] < ra[1]


def cmd_programs(fr):
    c, kinds, first = Counter(), defaultdict(Counter), {}
    for o in fr.order:
        for s, h in o.programs:
            c[(s, h)] += 1
            kinds[(s, h)][o.kind] += 1
            first.setdefault((s, h), o.n)
    for (s, h), n in sorted(c.items(), key=lambda kv: first[kv[0]]):
        k = ', '.join(f'{v} {kk}' for kk, v in kinds[(s, h)].items())
        print(f'{h} {s:8s} {n:5d} ops (first #{first[(s, h)]}; {k})  {fr.name(h)}')
    print(f'{len(c)} programs, {sum(1 for o in fr.ops if o.programs)} ops with programs, {len(fr.ops)} lines')


def cmd_ops(fr, q):
    for o in fr.runs(fr.resolve(q)):
        tg = ' '.join(f'{h}({d})' for h, d in o.targets)
        print(f'{fr.label(o)} list {o.list}' + (f' targets {tg}' if tg else ''))


def cmd_op(fr, n):
    ops = [o for o in fr.ops if o.n == n]
    if not ops:
        rflib.die(f'no op #{n}')
    o = ops[0]
    print(f'{fr.label(o)} list {o.list} (line {o.line})')
    for h, d in o.targets:
        print(f'  target {h} {d}')
    if o.depth:
        print(f'  depth  {o.depth[0]} {o.depth[1]}')
    for prog, cls, label, what in o.bindings:
        print(f'  {prog[:8]} {cls:4s} {label:8s} {what}')
    state = re.search(r'state \[(.*?)\] (?:dsv-flags|scissor)', o.text)
    if state:
        print('  state', state.group(1)[:400])
    vp = re.search(r'(scissor \[[^\]]*\] viewport \[[^\]]*\])', o.text)
    if vp:
        print(' ', vp.group(1))


def cmd_bindings(fr, q, n=None):
    hs = fr.resolve(q)
    runs = fr.runs(hs)
    if n is not None:
        runs = [o for o in runs if o.n == n]
    if not runs:
        rflib.die('no such op of that program')
    o = runs[0]
    print(f'{fr.label(o)} list {o.list}')
    for h, d in o.targets:
        print(f'  target {h} {d}')
    for prog, cls, label, what in o.bindings:
        if prog in hs:
            print(f'  {cls:4s} {label:8s} {what}')


def cmd_who(fr, q):
    obj = q if re.fullmatch(r'0x7[0-9a-f]{10,}', q) else None
    addr = None if obj else int(q, 16)
    rs = ranges_of(fr, obj) if obj else set()
    for o in fr.order:
        hits = []
        for e, role in [(e, 'W') for e in o.writes] + [(e, 'R') for e in o.reads]:
            ok = touches(e, obj, addr) or any(e[1] and r[0] < e[1][1] and e[1][0] < r[1] for r in rs)
            if ok:
                hits.append(f'{role}:{e[2]}')
        if hits:
            # A UAV reads and writes: say it once.
            seen = []
            for h in hits:
                if h not in seen and not (h.startswith('R:') and 'W:' + h[2:] in seen):
                    seen.append(h)
            print(f'{fr.label(o)} list {o.list}: {" ".join(seen)}')


def cmd_order(fr):
    per = defaultdict(list)
    for o in fr.order:
        per[(fr.key[id(o)][0], o.list)].append(o)
    print(f'{len(fr.submits)} submissions in the file; ops in card order (see the module text)')
    for op, kind, held, lists in fr.submits:
        print(f'#{op.n} SUBMIT queue kind {kind} held {held}: {len(lists)} lists')
        for lst in lists:
            ops = per.get((op.n, lst), [])
            progs = Counter(fr.name(h) for o in ops for _, h in o.programs)
            top = ', '.join(f'{k} x{v}' for k, v in progs.most_common(4))
            rng_ = f'#{ops[0].n}-#{ops[-1].n}' if ops else 'recorded before the file began'
            print(f'    {lst} {len(ops):5d} ops {rng_}  {top}')
    if fr.after_end:
        print(f'{len(fr.after_end)} recordings not submitted within the file (they run after its last line; '
              'the next frame\'s listing has their SUBMIT):')
        for lst, ops in sorted(fr.after_end, key=lambda t: t[1][-1].n):
            progs = Counter(fr.name(h) for o in ops for _, h in o.programs)
            print(f'    {lst} {len(ops):5d} ops #{ops[0].n}-#{ops[-1].n}  ' +
                  ', '.join(f'{k} x{v}' for k, v in progs.most_common(4)))


def last_writers(fr, op):
    """For each thing `op` reads: the last op before it (card order) that
    writes it, with the reading label."""
    i = fr.pos[id(op)]
    out = []
    for e in op.reads:
        for j in range(i - 1, -1, -1):
            w = fr.order[j]
            if any(same_object(e, x) for x in w.writes):
                out.append((e, w))
                break
    return out


def cmd_back(fr, q, depth, n=None):
    runs = fr.runs(fr.resolve(q))
    if n is not None:
        runs = [o for o in runs if o.n == n]
    if not runs:
        rflib.die('no such op')
    seen = set()

    def walk(op, d, indent):
        print('  ' * indent + fr.label(op))
        if d == 0 or id(op) in seen:
            return
        seen.add(id(op))
        found = last_writers(fr, op)
        for e, w in found:
            print('  ' * (indent + 1) + f'<- {e[2]} {e[0] or hex(e[1][0])} written by')
            walk(w, d - 1, indent + 2)
        # Textures read with no writer before: drawn in an earlier frame
        # (a table drawn once), or uploaded.
        written = {id(e) for e, _ in found}
        for e in op.reads:
            if id(e) not in written and e[0] is not None and e[2].startswith('Srv'):
                print('  ' * (indent + 1) + f'<- {e[2]} {e[0]}: no writer before it in this listing')
    walk(runs[0], depth, 0)


def cmd_chain(fr, a, b):
    src = set(fr.resolve(a))
    dst = fr.runs(fr.resolve(b))
    if not dst:
        rflib.die('TO does not run in this frame')
    # Breadth-first from TO's first op back along last writers.
    start = dst[0]
    prev = {id(start): None}
    queue, found = [start], None
    by_id = {id(start): start}
    while queue and not found:
        nxt = []
        for op in queue:
            for e, w in last_writers(fr, op):
                if id(w) in prev:
                    continue
                prev[id(w)] = (op, e)
                by_id[id(w)] = w
                if any(h in src for _, h in w.programs):
                    found = w
                    break
                nxt.append(w)
            if found:
                break
        queue = nxt
    if not found:
        print(f'no chain: nothing {b} reads leads back to {a} within this listing '
              f'({len(prev)} ops reached)')
        return
    op = found
    print(fr.label(op))
    while prev[id(op)] is not None:
        reader, e = prev[id(op)]
        print(f'  -> {e[0] or hex(e[1][0])} (read as {e[2]}) ->')
        print(fr.label(reader))
        op = reader


def cmd_frames(run, pattern=None):
    """Per listed frame: ops recorded, those submitted within the file and
    after it, and (with a pattern) the ops of programs whose name matches,
    to see in which frame's file a pass's ops land."""
    folder = rflib.run_folder(run)
    files = sorted((int(m.group(1)), f) for f in os.listdir(folder) if (m := re.match(r'frame-(\d+)-ops\.txt$', f)))
    rx = re.compile(pattern, re.I) if pattern else None
    for n, f in files:
        fr = Frame(os.path.join(folder, f))
        ops = [o for o in fr.order if o.programs]
        late = sum(1 for o in ops if fr.key[id(o)][0] == float('inf'))
        s = (f'frame {n}: {len(fr.ops)} lines, {len(ops)} draws/dispatches ({late} submitted after the file), '
             f'{len({h for o in ops for _, h in o.programs})} programs, {len(fr.submits)} submissions')
        if rx:
            hit = [o for o in ops if any(rx.search(fr.names.get(h, ('',))[0]) for _, h in o.programs)]
            s += f'; {len(hit)} ops match {pattern!r}'
            if hit:
                s += f' (#{hit[0].n}-#{hit[-1].n})'
        print(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('programs').add_argument('listing')
    s = sub.add_parser('ops'); s.add_argument('listing'); s.add_argument('program')
    s = sub.add_parser('op'); s.add_argument('listing'); s.add_argument('n', type=int)
    s = sub.add_parser('bindings'); s.add_argument('listing'); s.add_argument('program'); s.add_argument('--op', type=int)
    s = sub.add_parser('who'); s.add_argument('listing'); s.add_argument('object')
    sub.add_parser('order').add_argument('listing')
    s = sub.add_parser('chain'); s.add_argument('listing'); s.add_argument('a'); s.add_argument('b')
    s = sub.add_parser('back'); s.add_argument('listing'); s.add_argument('program'); s.add_argument('--depth', type=int, default=3); s.add_argument('--op', type=int)
    s = sub.add_parser('frames'); s.add_argument('run'); s.add_argument('pattern', nargs='?')
    a = ap.parse_args()
    if a.cmd == 'frames':
        return cmd_frames(a.run, a.pattern)
    fr = Frame(open_listing(a.listing))
    if not fr.names:
        print('(no shader-names index: names show as ?; run tools/shader-names build)', file=sys.stderr)
    {'programs': lambda: cmd_programs(fr),
     'ops': lambda: cmd_ops(fr, a.program),
     'op': lambda: cmd_op(fr, a.n),
     'bindings': lambda: cmd_bindings(fr, a.program, a.op),
     'who': lambda: cmd_who(fr, a.object),
     'order': lambda: cmd_order(fr),
     'chain': lambda: cmd_chain(fr, a.a, a.b),
     'back': lambda: cmd_back(fr, a.program, a.depth, a.op)}[a.cmd]()


if __name__ == '__main__':
    main()
