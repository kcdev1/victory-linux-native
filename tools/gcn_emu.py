#!/usr/bin/env -S python3 -I
"""tools/gcn_emu.py: a single-lane RDNA2 (gfx10) interpreter over the SP3
listing `victory shader-info --disasm` prints (tools/disasm.sh), to compute
what a console shader gives for one pixel or thread, independently of our
translator, and to compare that with what the translated shader drew.

It runs one lane: exec, vcc and lane masks are that lane's bit; whole-wave
operations (lane counts, permutes, LDS between lanes) are not modelled.
Mnemonics and operands come from the text; VOP3 modifiers (neg, abs, clamp,
output modifier) and branch targets are checked against the raw words.

  gcn_emu.py run LISTING [--pixel X,Y] [--size WxH] [--attr N=e,e,e,e]...
                 [--sgpr sN=VALUE]... [--memory FILE.json] [--image sN=FILE]...
                 [--omod apply|ignore] [--loop-cap none|stage|N] [--trace]
      Runs the program; prints the exports (mrt, pos, param), the
      instructions run, and each loop's trips per entry against the
      translator's cap for the stage.
  gcn_emu.py loops LISTING [same inputs]
      Only the loop report: the loops a run takes more trips in than our
      translator's cap for the stage (lower.rs count_iteration: pixel 128,
      vertex/mesh 256, compute 4,096 per entry). Since 1ead60ad a loop
      whose count the code fixes runs it whole (emit/trips.rs: not nested,
      under 65,536 trips); any other such loop is cut short (a conditional
      back edge falls through: the bounce-light table of 2026-12-02 came
      out half; an unconditional one discards).
  gcn_emu.py diff LISTING DUMP --pixels X,Y [X,Y ...] [--size WxH] [--mrt N]
                 [same inputs] [--variants]
      The differential mode: DUMP is what the translated shader's draw left in
      its target (VICTORY_DUMP_AFTER; a .png with its run.log scale or a raw
      .npy, read by tools/dumpval.py); each chosen pixel is run here and the
      channels compared. --variants also runs omod ignored and the
      translator's loop cap, and says which matches the dump.

Inputs. Attributes: --attr 0=u,v,0,1 gives attribute 0's four channels at the
pixel, as Python expressions of x, y (pixel), W, H (size), u=(x+0.5)/W,
v=(y+0.5)/H (default for attribute 0: u,v,0,1 as a full-screen pass's
texture coordinate). --sgpr s4=0x1234 and --vgpr v0=5 set registers at the start (a compute
thread's ids are v0-v2, its group's in the SGPRs the program's header names).
--memory FILE.json: {"0xADDRESS": [dword, ...], ...} for s_load,
s_buffer_load and buffer loads (descriptor base + offset); unknown
addresses stop the run unless --zero-missing. --image s16=FILE: an image
descriptor whose first register is s16 reads FILE (.npy, or a dump through
tools/dumpval.py) for image_load (integer texel) and image_sample* (mip 0,
bilinear, clamped).
"""

import argparse
import json
import math
import os
import re
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

INST = re.compile(r'^\s+([0-9a-f]{6}): ((?:[0-9A-F]{8} )+)\s*(\S+)\s*(.*)$')
STAGE_CAP = {'Ps': 1 << 7, 'Vs': 1 << 8, 'Ms': 1 << 8, 'Gs': 1 << 8, 'Hs': 1 << 8, 'Cs': 1 << 12}


class Unsupported(Exception):
    pass


class Killed(Exception):
    pass


# ---- numbers ---------------------------------------------------------------

def b2f(b):
    return struct.unpack('<f', struct.pack('<I', b & 0xffffffff))[0]


def r32(x):
    """x rounded to a 32-bit float."""
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f2b(x):
    return struct.unpack('<I', struct.pack('<f', r32(x)))[0]


def h2f(h):
    return struct.unpack('<e', struct.pack('<H', h & 0xffff))[0]


def f2h(x, rtz=False):
    """A float to 16-bit float bits (round to nearest even, or toward zero)."""
    try:
        h = struct.unpack('<H', struct.pack('<e', x))[0]
    except OverflowError:
        h = 0x7c00 | (0x8000 if x < 0 else 0)
        if rtz:
            return 0x7bff | (0x8000 if x < 0 else 0)
        return h
    if rtz and not math.isnan(x):
        back = h2f(h)
        if abs(back) > abs(x):
            h -= 1   # one step toward zero (same sign, magnitude down)
    return h


def s32(b):
    b &= 0xffffffff
    return b - (1 << 32) if b & 0x80000000 else b


INLINE_F = {'0.5': 0x3f000000, '-0.5': 0xbf000000, '1.0': 0x3f800000, '-1.0': 0xbf800000, '2.0': 0x40000000,
            '-2.0': 0xc0000000, '4.0': 0x40800000, '-4.0': 0xc0800000, '0.15915494': 0x3e22f983}


# ---- the listing -----------------------------------------------------------

class Inst:
    __slots__ = ('off', 'words', 'mn', 'ops', 'mods', 'text')

    def __init__(self, off, words, mn, opstr, text):
        self.off, self.words, self.mn, self.text = off, words, mn, text
        self.ops, self.mods = split_operands(opstr)


def split_operands(s):
    """Operands (top-level commas) and the trailing modifiers (`clamp`,
    `mul:2`, `offset:4`, `done compr vm`, ...)."""
    ops, depth, cur = [], 0, ''
    for ch in s:
        if ch in '[(':
            depth += 1
        elif ch in '])':
            depth -= 1
        if ch == ',' and depth == 0:
            ops.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        ops.append(cur.strip())
    mods = []
    if ops:
        # The last operand's words after the first are modifiers, unless
        # the operand is a bracket list or a call (`hwreg(...)`).
        last = ops[-1]
        parts = re.split(r'\s+(?![^\[(]*[\])])', last)
        ops[-1] = parts[0]
        mods = parts[1:]
    return ops, mods


class Listing:
    def __init__(self, path=None, text=None):
        if text is None:
            with open(path, errors='replace') as f:
                text = f.read()
        self.insts, self.stage, self.name = [], None, ''
        for line in text.splitlines():
            m = INST.match(line)
            if m:
                words = [int(w, 16) for w in m.group(2).split()]
                self.insts.append(Inst(int(m.group(1), 16), words, m.group(3), m.group(4).strip(), line.strip()))
                continue
            h = re.search(r'@0x[0-9a-f]+ (\S+):.*native (Ps|Vs|Ms|Cs|Gs|Hs|Es|Ls)\b', line)
            if h and self.stage is None:
                self.name, self.stage = h.group(1), h.group(2)
        if not self.insts:
            raise ValueError('no instructions in the listing')
        self.at = {i.off: n for n, i in enumerate(self.insts)}


def decode_vop3(words):
    """neg/abs/clamp/omod of a VOP3 (gfx10 encoding 110101), else None."""
    if len(words) < 2 or (words[0] >> 26) != 0b110101:
        return None
    d0, d1 = words[0], words[1]
    return dict(clamp=(d0 >> 15) & 1, abs=(d0 >> 8) & 7, omod=(d1 >> 27) & 3, neg=(d1 >> 29) & 7)


# ---- the machine -----------------------------------------------------------

REG = re.compile(r'^(-)?(abs\()?([sv])(?:(\d+)|\[(\d+):(\d+)\])(\))?$')
SPECIAL = {'vcc_lo': 'vcc', 'vcc': 'vcc', 'exec_lo': 'exec', 'exec': 'exec', 'm0': 'm0', 'vcc_hi': 'vcc_hi',
           'exec_hi': 'exec_hi', 'scc': 'scc', 'null': 'null'}


class Machine:
    def __init__(self, listing, pixel=(0, 0), size=(1, 1), attrs=None, sgprs=None, memory=None, images=None,
                 omod='apply', loop_cap=None, zero_missing=False, trace=False, check_encoding=True,
                 max_steps=50_000_000):
        self.L = listing
        self.v, self.s = {}, {}
        self.spec = {'vcc': 0, 'exec': 1, 'm0': 0, 'vcc_hi': 0, 'exec_hi': 0, 'null': 0}
        self.scc = 0
        self.pixel, self.size = pixel, size
        self.attrs = attrs or {}
        self.memory = memory or {}
        self.images = images or {}
        self.lds = {}
        self.omod = omod
        self.loop_cap = loop_cap
        self.zero_missing = zero_missing
        self.trace = trace
        self.check = check_encoding
        self.max_steps = max_steps
        self.exports = {}
        self.steps = 0
        self.omod_sites = {}
        self.loops = {}          # header offset -> [entries, max trips per entry, total trips, capped entries]
        self._trips = {}
        for k, val in (sgprs or {}).items():
            self.s[int(k.lstrip('s'))] = val & 0xffffffff
        # Back-edge targets: loop headers.
        self.headers = set()
        for i in listing.insts:
            t = self.branch_target(i)
            if t is not None and t <= i.off:
                self.headers.add(t)

    # registers
    def rd(self, kind, n):
        return (self.v if kind == 'v' else self.s).get(n, 0)

    def wr(self, kind, n, val):
        (self.v if kind == 'v' else self.s)[n] = val & 0xffffffff

    def bits(self, tok, width=1):
        """Raw bits of an operand (`width` dwords, little end first as an int)."""
        tok = tok.strip()
        if tok in SPECIAL:
            name = SPECIAL[tok]
            if name == 'scc':
                return self.scc
            lo = self.spec[name]
            if width == 2 and name in ('vcc', 'exec'):
                return lo | (self.spec[name + '_hi'] << 32)
            return lo
        if tok.startswith('lit('):
            return int(tok[4:-1], 16)
        if tok in INLINE_F:
            return INLINE_F[tok]
        if re.fullmatch(r'-?\d+', tok):
            return int(tok) & ((1 << (32 * width)) - 1)
        if re.fullmatch(r'0x[0-9a-fA-F]+', tok):
            return int(tok, 16)
        m = REG.match(tok)
        if m and not m.group(1) and not m.group(2):
            kind = m.group(3)
            first = int(m.group(4) if m.group(4) is not None else m.group(5))
            n = width if m.group(4) is not None else int(m.group(6)) - first + 1
            val = 0
            for k in range(n):
                val |= self.rd(kind, first + k) << (32 * k)
            return val
        raise Unsupported(f'operand {tok!r}')

    def fval(self, tok, i=0, vop3=None):
        """A float operand with its neg/abs modifiers."""
        tok = tok.strip()
        neg = False
        if tok.startswith('-') and not re.fullmatch(r'-\d+(\.\d+)?', tok):
            neg, tok = True, tok[1:]
        ab = False
        if tok.startswith('abs(') and tok.endswith(')'):
            ab, tok = True, tok[4:-1]
        elif tok.startswith('|') and tok.endswith('|'):
            ab, tok = True, tok[1:-1]
        if vop3 is not None and self.check:
            if ((vop3['neg'] >> i) & 1) != int(neg) or ((vop3['abs'] >> i) & 1) != int(ab):
                raise Unsupported(f'modifier of operand {i} does not match its encoding')
        if re.fullmatch(r'-?\d+', tok):
            x = b2f(int(tok) & 0xffffffff) if int(tok) else 0.0
            # Integer inline constants in float ops are their bits (denormals),
            # except 0.
        elif re.fullmatch(r'-?\d+\.\d+', tok) and tok not in INLINE_F:
            x = float(tok)
        else:
            x = b2f(self.bits(tok))
        if ab:
            x = abs(x)
        return -x if neg else x

    def ival(self, tok):
        return self.bits(tok) & 0xffffffff

    def dest(self, tok):
        tok = tok.strip()
        if tok in SPECIAL:
            return ('x', SPECIAL[tok], 1)
        m = REG.match(tok)
        if not m:
            raise Unsupported(f'destination {tok!r}')
        first = int(m.group(4) if m.group(4) is not None else m.group(5))
        n = 1 if m.group(4) is not None else int(m.group(6)) - first + 1
        return (m.group(3), first, n)

    def put(self, tok, val, width=1):
        kind, first, n = self.dest(tok)
        if kind == 'x':
            if first in ('vcc', 'exec'):
                # One lane: its bit alone.
                self.spec[first] = val & 1
                self.spec[first + '_hi'] = 0
            elif first == 'scc':
                self.scc = val & 1
            elif first != 'null':
                self.spec[first] = val & 0xffffffff
            return
        for k in range(max(n, width)):
            self.wr(kind, first + k, (val >> (32 * k)) & 0xffffffff)

    def vput(self, tok, x, vop3=None, mods=(), off=0, is_float=True):
        """A VALU result: output modifier and clamp (floats), lane exec."""
        if not (self.spec['exec'] & 1):
            return
        if is_float:
            om = {'mul:2': 2.0, 'mul:4': 4.0, 'div:2': 0.5}
            o = [om[m] for m in mods if m in om]
            if vop3 is not None and self.check:
                enc = [1.0, 2.0, 4.0, 0.5][vop3['omod']]
                if (o[0] if o else 1.0) != enc:
                    raise Unsupported('output modifier text and encoding differ')
            if o:
                self.omod_sites[off] = self.omod_sites.get(off, 0) + 1
                if self.omod == 'apply':
                    x = r32(x * o[0])
            if 'clamp' in mods:
                x = 0.0 if math.isnan(x) else min(max(x, 0.0), 1.0)
            self.put(tok, f2b(x))
        else:
            self.put(tok, x & 0xffffffff)

    # control flow
    def branch_target(self, inst):
        if not inst.mn.startswith(('s_branch', 's_cbranch')):
            return None
        simm = inst.words[0] & 0xffff
        if simm & 0x8000:
            simm -= 0x10000
        t = inst.off + 4 + simm * 4
        if self.check and inst.ops and inst.ops[0].startswith('label_') and int(inst.ops[0][6:], 16) != t:
            raise Unsupported(f'branch target text and encoding differ at {inst.off:#x}')
        if inst.ops and inst.ops[0].startswith('label_') and not self.check:
            t = int(inst.ops[0][6:], 16)
        return t

    def run(self):
        L = self.L
        pc = 0
        came_from = None
        while True:
            if pc >= len(L.insts):
                raise Unsupported('ran past the end of the program')
            inst = L.insts[pc]
            off = inst.off
            if off in self.headers and (came_from is None or came_from < off):
                # Entered the loop from before it: a new entry.
                if off in self._trips:
                    self._close_loop(off)
                self._trips[off] = 0
            if off in self._trips:
                self._trips[off] += 1 if came_from is not None and came_from >= off else 0
            self.steps += 1
            if self.steps > self.max_steps:
                raise Unsupported(f'more than {self.max_steps} instructions')
            if self.trace:
                print(f'{off:06x} {inst.mn} {", ".join(inst.ops)} {" ".join(inst.mods)}', file=sys.stderr)
            nxt = pc + 1
            t = self.branch_target(inst)
            if t is not None:
                take = self.cond(inst)
                if take and t <= off:
                    # A back edge: the translator's cap (per entry).
                    trips = self._trips.get(t, 0) + 1
                    if self.loop_cap is not None and trips >= self.loop_cap:
                        self.loops.setdefault(t, [0, 0, 0, 0])[3] += 1
                        if inst.mn == 's_branch':
                            raise Killed(f'loop at {t:#x} reached the cap ({self.loop_cap}): the lane is discarded')
                        take = False
                if take:
                    came_from, pc = off, L.at[t]
                    continue
                came_from, pc = off, nxt
                continue
            if inst.mn == 's_endpgm':
                for h in list(self._trips):
                    self._close_loop(h)
                return self
            self.execute(inst)
            came_from, pc = off, nxt

    def _close_loop(self, h):
        trips = self._trips.pop(h, 0) + 1   # header runs: back edges + 1
        e = self.loops.setdefault(h, [0, 0, 0, 0])
        e[0] += 1
        e[1] = max(e[1], trips)
        e[2] += trips

    def cond(self, inst):
        mn = inst.mn
        if mn == 's_branch':
            return True
        c = {'s_cbranch_scc0': lambda: self.scc == 0, 's_cbranch_scc1': lambda: self.scc == 1,
             's_cbranch_vccz': lambda: (self.spec['vcc'] & 1) == 0, 's_cbranch_vccnz': lambda: (self.spec['vcc'] & 1) != 0,
             's_cbranch_execz': lambda: (self.spec['exec'] & 1) == 0, 's_cbranch_execnz': lambda: (self.spec['exec'] & 1) != 0}
        if mn not in c:
            raise Unsupported(mn)
        return c[mn]()

    # memory
    def load(self, addr, n):
        out = []
        for k in range(n):
            a = addr + 4 * k
            if a in self.memory:
                out.append(self.memory[a] & 0xffffffff)
            elif self.zero_missing:
                out.append(0)
            else:
                raise Unsupported(f'memory at {a:#x} not given (--memory, or --zero-missing)')
        return out

    def execute(self, inst):
        mn, ops, mods = inst.mn, inst.ops, inst.mods
        if mn in ('s_nop', 's_inst_prefetch', 's_waitcnt', 's_waitcnt_vscnt', 's_waitcnt_vmcnt', 's_waitcnt_lgkmcnt',
                  's_barrier', 'v_nop', 's_setreg_imm32_b32', 's_setprio', 's_dcache_inv', 's_icache_inv', 's_sendmsg',
                  's_waitcnt_expcnt', 's_denorm_mode', 's_round_mode', 's_clause', 's_code_end', 's_ttracedata'):
            return
        vop3 = decode_vop3(inst.words)
        if vop3 is not None and self.check:
            if ('clamp' in mods) != bool(vop3['clamp']):
                raise Unsupported(f'clamp text and encoding differ at {inst.off:#x}')
        if mn.startswith('s_'):
            return self.salu(inst)
        if mn == 'exp':
            return self.export(inst)
        if mn.startswith('v_interp'):
            return self.interp(inst)
        if mn.startswith(('image_', 'buffer_', 'ds_', 'global_', 'flat_', 'scratch_')):
            return self.vmem(inst)
        if mn.startswith('v_cmp'):
            return self.vcmp(inst, vop3)
        return self.valu(inst, vop3)

    # ---- scalar ALU
    def salu(self, inst):
        mn, o = inst.mn, inst.ops
        w64 = mn.endswith('64') and not mn.startswith(('s_cmp',))
        width = 2 if w64 else 1
        mask = (1 << (32 * width)) - 1
        B = lambda k: self.bits(o[k], width) & mask  # noqa: E731
        I = lambda k: s32(self.bits(o[k]))  # noqa: E731
        base = re.sub(r'_[biu](32|64)$', '', mn)
        if mn.startswith(('s_load_dword', 's_buffer_load_dword')):
            n = {'': 1, 'x2': 2, 'x4': 4, 'x8': 8, 'x16': 16}[mn.split('dword', 1)[1]]
            off = self.bits(o[2]) if not o[2].startswith('0x') else int(o[2], 16)
            if mn.startswith('s_load'):
                addr = self.bits(o[1], 2) & ((1 << 48) - 1)
            else:
                d = self.bits(o[1], 4)
                addr = (d & 0xffffffff) | (((d >> 32) & 0xffff) << 32)
            vals = self.load(addr + off, n)
            kind, first, _ = self.dest(o[0])
            for k, x in enumerate(vals):
                self.wr(kind, first + k, x)
            return
        if base in ('s_mov', 's_movk'):
            val = B(1) if base == 's_mov' else int(o[1], 16) if o[1].startswith('0x') else int(o[1])
            if base == 's_movk' and val & 0x8000:
                val |= 0xffff0000
            return self.put(o[0], val, width)
        if mn == 's_getpc_b64':
            raise Unsupported('s_getpc_b64 (a code-relative table): not modelled')
        if base in ('s_and', 's_or', 's_xor', 's_andn2', 's_orn2', 's_nand', 's_nor', 's_xnor'):
            a, b = B(1), B(2)
            r = {'s_and': a & b, 's_or': a | b, 's_xor': a ^ b, 's_andn2': a & ~b & mask, 's_orn2': (a | ~b) & mask,
                 's_nand': ~(a & b) & mask, 's_nor': ~(a | b) & mask, 's_xnor': ~(a ^ b) & mask}[base]
            self.scc = int(r != 0)
            return self.put(o[0], r, width)
        if base in ('s_and_saveexec', 's_or_saveexec', 's_andn2_saveexec', 's_xor_saveexec'):
            old = self.spec['exec']
            src = B(1) & 1
            new = {'s_and_saveexec': src & old, 's_or_saveexec': src | old,
                   's_andn2_saveexec': src & ~old & 1, 's_xor_saveexec': src ^ old}[base]
            self.put(o[0], old, width)
            self.spec['exec'] = new & 1
            self.scc = int(new != 0)
            return
        if base == 's_not':
            r = ~B(1) & mask
            self.scc = int(r != 0)
            return self.put(o[0], r, width)
        if base == 's_brev':
            return self.put(o[0], int(f'{B(1):0{32 * width}b}'[::-1], 2), width)
        if mn in ('s_add_u32', 's_add_i32', 's_sub_u32', 's_sub_i32', 's_addc_u32', 's_subb_u32'):
            a, b = self.ival(o[1]), self.ival(o[2])
            if mn == 's_add_u32':
                r = a + b; self.scc = int(r >> 32)
            elif mn == 's_addc_u32':
                r = a + b + self.scc; self.scc = int(r >> 32)
            elif mn == 's_sub_u32':
                r = a - b; self.scc = int(b > a)
            elif mn == 's_subb_u32':
                r = a - b - self.scc; self.scc = int(b + self.scc > a)
            else:
                sa, sb = s32(a), s32(b)
                r = sa + sb if mn == 's_add_i32' else sa - sb
                self.scc = int(r != s32(r & 0xffffffff))
            return self.put(o[0], r & 0xffffffff)
        if mn == 's_addk_i32':
            k = int(o[1], 16) if o[1].startswith('0x') else int(o[1])
            k = k - 0x10000 if k & 0x8000 else k
            r = s32(self.ival(o[0])) + k
            self.scc = int(r != s32(r & 0xffffffff))
            return self.put(o[0], r & 0xffffffff)
        if mn == 's_mulk_i32':
            k = int(o[1], 16) if o[1].startswith('0x') else int(o[1])
            k = k - 0x10000 if k & 0x8000 else k
            return self.put(o[0], (s32(self.ival(o[0])) * k) & 0xffffffff)
        if mn == 's_mul_i32':
            return self.put(o[0], (I(1) * I(2)) & 0xffffffff)
        if mn == 's_mul_hi_u32':
            return self.put(o[0], (self.ival(o[1]) * self.ival(o[2])) >> 32)
        if mn == 's_mul_hi_i32':
            return self.put(o[0], ((I(1) * I(2)) >> 32) & 0xffffffff)
        if base in ('s_lshl', 's_lshr', 's_ashr'):
            a, sh = B(1), self.ival(o[2]) & (32 * width - 1)
            if base == 's_lshl':
                r = (a << sh) & mask
            elif base == 's_lshr':
                r = a >> sh
            else:
                sa = a - (1 << (32 * width)) if a >> (32 * width - 1) else a
                r = (sa >> sh) & mask
            self.scc = int(r != 0)
            return self.put(o[0], r, width)
        if mn in ('s_lshl1_add_u32', 's_lshl2_add_u32', 's_lshl3_add_u32', 's_lshl4_add_u32'):
            sh = int(mn[6])
            r = (self.ival(o[1]) << sh) + self.ival(o[2])
            self.scc = int(r >> 32 != 0)
            return self.put(o[0], r & 0xffffffff)
        if base in ('s_bfe',):
            a, c = B(1), self.ival(o[2])
            offs, wid = c & 0x3f, (c >> 16) & 0x7f
            r = (a >> offs) & ((1 << wid) - 1) if wid else 0
            if mn.endswith(('i32', 'i64')) and wid and r >> (wid - 1):
                r -= 1 << wid
            r &= mask
            self.scc = int(r != 0)
            return self.put(o[0], r, width)
        if base == 's_bfm':
            wid, offs = self.ival(o[1]) & 0x1f, self.ival(o[2]) & 0x1f
            return self.put(o[0], (((1 << wid) - 1) << offs) & 0xffffffff)
        if base == 's_cselect':
            return self.put(o[0], B(1) if self.scc else B(2), width)
        if base in ('s_min', 's_max'):
            if mn.endswith('i32'):
                a, b = I(1), I(2)
            else:
                a, b = self.ival(o[1]), self.ival(o[2])
            r = min(a, b) if base == 's_min' else max(a, b)
            self.scc = int(r == a)
            return self.put(o[0], r & 0xffffffff)
        if mn.startswith(('s_cmp_', 's_cmpk_')):
            kind = mn.split('_')[2]
            if mn.startswith('s_cmpk_'):
                a = self.ival(o[0])
                b = int(o[1], 16) if o[1].startswith('0x') else int(o[1])
                if mn.endswith('i32'):
                    b = b - 0x10000 if b & 0x8000 else b
            else:
                a, b = self.ival(o[0]), self.ival(o[1])
            if mn.endswith('i32'):
                a = s32(a)
                b = s32(b) if not mn.startswith('s_cmpk_') else b
            self.scc = int({'eq': a == b, 'lg': a != b, 'gt': a > b, 'ge': a >= b, 'lt': a < b, 'le': a <= b}[kind])
            return
        if mn in ('s_bitcmp0_b32', 's_bitcmp1_b32'):
            bit = (self.ival(o[0]) >> (self.ival(o[1]) & 31)) & 1
            self.scc = int(bit == (mn == 's_bitcmp1_b32'))
            return
        if base == 's_bcnt1_i32':
            r = bin(B(1)).count('1')
            self.scc = int(r != 0)
            return self.put(o[0], r)
        if mn in ('s_ff1_i32_b32', 's_ff1_i32_b64'):
            a = B(1)
            return self.put(o[0], (a & -a).bit_length() - 1 if a else 0xffffffff)
        if mn in ('s_sext_i32_i16', 's_sext_i32_i8'):
            n = 16 if mn.endswith('16') else 8
            a = self.ival(o[1]) & ((1 << n) - 1)
            return self.put(o[0], (a - (1 << n) if a >> (n - 1) else a) & 0xffffffff)
        if mn in ('s_pack_ll_b32_b16', 's_pack_lh_b32_b16', 's_pack_hh_b32_b16'):
            a, b = self.ival(o[1]), self.ival(o[2])
            lo = a & 0xffff if mn[7] == 'l' else a >> 16
            hi = b & 0xffff if mn[8] == 'l' else b >> 16
            return self.put(o[0], lo | (hi << 16))
        raise Unsupported(mn)

    # ---- vector ALU
    def vcmp(self, inst, vop3):
        mn, o = inst.mn, inst.ops
        m = re.match(r'v_cmpx?_(\w+?)_([fiu])(16|32|64)$', mn)
        if not m:
            raise Unsupported(mn)
        op, kind = m.group(1), m.group(2)
        if m.group(3) != '32':
            raise Unsupported(mn)
        x = mn.startswith('v_cmpx')
        # VOPC: `v_cmp vcc, a, b` (or an SGPR pair for VOP3); `v_cmpx exec, a, b` or `v_cmpx a, b`.
        if len(o) == 3:
            dst, a_tok, b_tok = o
        else:
            dst, a_tok, b_tok = ('exec' if x else 'vcc'), o[0], o[1]
        if op == 'class':
            a = self.fval(a_tok, 0, vop3)
            klass = self.ival(b_tok)
            r = cmp_class(a, klass)
        elif kind == 'f':
            a, b = self.fval(a_tok, 0, vop3), self.fval(b_tok, 1, vop3)
            un = math.isnan(a) or math.isnan(b)
            r = {'f': False, 'lt': a < b, 'eq': a == b, 'le': a <= b, 'gt': a > b, 'lg': (a < b) or (a > b),
                 'ge': a >= b, 'o': not un, 'u': un, 'nge': not (a >= b), 'nlg': not ((a < b) or (a > b)),
                 'ngt': not (a > b), 'nle': not (a <= b), 'neq': not (a == b), 'nlt': not (a < b), 'tru': True}.get(op)
            if r is None:
                raise Unsupported(mn)
        else:
            a, b = self.ival(a_tok), self.ival(b_tok)
            if kind == 'i':
                a, b = s32(a), s32(b)
            r = {'f': False, 'lt': a < b, 'eq': a == b, 'le': a <= b, 'gt': a > b, 'ne': a != b, 'lg': a != b,
                 'ge': a >= b, 't': True}.get(op)
            if r is None:
                raise Unsupported(mn)
        bit = int(bool(r)) & (self.spec['exec'] & 1)
        if x:
            self.spec['exec'] = bit
            if len(o) == 3 and o[0] not in ('exec', 'exec_lo'):
                self.put(o[0], bit)
        else:
            self.put(dst, bit)

    def valu(self, inst, vop3):
        mn, o, mods = inst.mn, inst.ops, inst.mods
        F = lambda k: self.fval(o[k], k - 1, vop3)  # noqa: E731
        U = lambda k: self.ival(o[k])  # noqa: E731
        Iv = lambda k: s32(self.ival(o[k]))  # noqa: E731
        put_f = lambda x: self.vput(o[0], x, vop3, mods, inst.off)  # noqa: E731
        put_i = lambda x: self.vput(o[0], x, vop3, mods, inst.off, is_float=False)  # noqa: E731

        def lmul(a, b):
            return 0.0 if a == 0.0 or b == 0.0 else r32(a * b)

        def fma(a, b, c):
            try:
                return r32(math.fma(a, b, c))
            except (ValueError, OverflowError):
                return r32(a * b + c)

        def fmin(a, b):
            if math.isnan(a):
                return b
            if math.isnan(b):
                return a
            return min(a, b)

        def fmax(a, b):
            if math.isnan(a):
                return b
            if math.isnan(b):
                return a
            return max(a, b)

        sdwa = [m for m in mods if m.startswith('src0_sel:')]
        if mn in ('v_mov_b32', 'v_readfirstlane_b32', 'v_readlane_b32', 'v_mov_b32_e64'):
            if mn == 'v_mov_b32' and re.match(r'-(abs\()?[sv]|abs\(', o[1]):
                return put_f(F(1))
            if mn.startswith('v_read'):
                return self.put(o[0], self.ival(o[1]))
            return put_i(U(1))
        if mn == 'v_writelane_b32':
            return self.put(o[0], self.ival(o[1]))
        if mn == 'v_cndmask_b32':
            c = self.bits(o[3]) & 1 if len(o) > 3 else self.spec['vcc'] & 1
            # Modifiers on the sources make them floats.
            src = o[2] if c else o[1]
            if src.startswith(('-', 'abs(', '|')):
                return put_f(self.fval(src))
            return put_i(self.ival(src))
        f2 = {'v_add_f32': lambda a, b: r32(a + b), 'v_sub_f32': lambda a, b: r32(a - b),
              'v_subrev_f32': lambda a, b: r32(b - a), 'v_mul_f32': lambda a, b: r32(a * b),
              'v_mul_legacy_f32': lmul, 'v_min_f32': fmin, 'v_max_f32': fmax,
              'v_ldexp_f32': None}
        if mn in f2 and f2[mn] is not None:
            return put_f(f2[mn](F(1), F(2)))
        if mn == 'v_ldexp_f32':
            return put_f(r32(math.ldexp(F(1), max(-300, min(300, Iv(2))))))
        if mn in ('v_fma_f32', 'v_mad_f32'):
            return put_f(fma(F(1), F(2), F(3)) if mn == 'v_fma_f32' else r32(r32(F(1) * F(2)) + F(3)))
        if mn in ('v_fma_legacy_f32', 'v_mad_legacy_f32'):
            a, b = F(1), F(2)
            return put_f(r32(0.0 + F(3)) if a == 0.0 or b == 0.0 else fma(a, b, F(3)))
        if mn in ('v_fmac_f32', 'v_mac_f32'):
            acc = b2f(self.bits(o[0]))
            return put_f(fma(F(1), F(2), acc) if mn == 'v_fmac_f32' else r32(r32(F(1) * F(2)) + acc))
        if mn in ('v_fmac_legacy_f32', 'v_mac_legacy_f32'):
            acc = b2f(self.bits(o[0]))
            a, b = F(1), F(2)
            return put_f(acc if a == 0.0 or b == 0.0 else fma(a, b, acc))
        if mn in ('v_fmaak_f32', 'v_madak_f32'):
            return put_f(fma(F(1), F(2), b2f(self.bits(o[3]))))
        if mn in ('v_fmamk_f32', 'v_madmk_f32'):
            return put_f(fma(F(1), b2f(self.bits(o[3])), F(2)))
        if mn in ('v_min3_f32', 'v_max3_f32', 'v_med3_f32'):
            a, b, c = F(1), F(2), F(3)
            if mn == 'v_min3_f32':
                return put_f(fmin(fmin(a, b), c))
            if mn == 'v_max3_f32':
                return put_f(fmax(fmax(a, b), c))
            return put_f(sorted([a, b, c])[1] if not any(map(math.isnan, (a, b, c))) else fmin(fmax(a, b), fmax(fmin(a, b), c)))
        unary = {'v_rcp_f32': lambda x: r32(1.0 / x) if x != 0 else math.copysign(math.inf, x),
                 'v_rcp_iflag_f32': lambda x: r32(1.0 / x) if x != 0 else math.copysign(math.inf, x),
                 'v_rsq_f32': lambda x: r32(1 / math.sqrt(x)) if x > 0 else (math.copysign(math.inf, x) if x == 0 else math.nan),
                 'v_sqrt_f32': lambda x: r32(math.sqrt(x)) if x >= 0 else math.nan,
                 'v_exp_f32': lambda x: r32(2.0 ** x) if x < 129 else math.inf,
                 'v_log_f32': lambda x: r32(math.log2(x)) if x > 0 else (-math.inf if x == 0 else math.nan),
                 'v_sin_f32': lambda x: r32(math.sin(2 * math.pi * x)) if math.isfinite(x) else math.nan,
                 'v_cos_f32': lambda x: r32(math.cos(2 * math.pi * x)) if math.isfinite(x) else math.nan,
                 'v_floor_f32': lambda x: float(math.floor(x)) if math.isfinite(x) else x,
                 'v_ceil_f32': lambda x: float(math.ceil(x)) if math.isfinite(x) else x,
                 'v_trunc_f32': lambda x: float(math.trunc(x)) if math.isfinite(x) else x,
                 'v_rndne_f32': lambda x: float(round(x)) if math.isfinite(x) else x,
                 'v_fract_f32': lambda x: r32(x - math.floor(x)) if math.isfinite(x) else math.nan}
        if mn in unary:
            return put_f(unary[mn](F(1)))
        if mn in ('v_cvt_f32_u32', 'v_cvt_f32_i32'):
            return put_f(r32(float(U(1) if mn.endswith('u32') else Iv(1))))
        if mn in ('v_cvt_u32_f32', 'v_cvt_i32_f32', 'v_cvt_flr_i32_f32', 'v_cvt_rpi_i32_f32'):
            x = F(1)
            if math.isnan(x):
                return put_i(0)
            if mn == 'v_cvt_flr_i32_f32':
                x = math.floor(x)
            elif mn == 'v_cvt_rpi_i32_f32':
                x = math.floor(x + 0.5)
            lo, hi = (0, 0xffffffff) if mn == 'v_cvt_u32_f32' else (-(1 << 31), (1 << 31) - 1)
            return put_i(int(max(lo, min(hi, math.trunc(x) if math.isfinite(x) else (hi if x > 0 else lo)))))
        if mn.startswith('v_cvt_f32_ubyte'):
            return put_f(float((U(1) >> (8 * int(mn[-1]))) & 0xff))
        if mn == 'v_cvt_f32_f16':
            b = U(1)
            if sdwa and sdwa[0].endswith('WORD_1'):
                b >>= 16
            return put_f(h2f(b))
        if mn == 'v_cvt_f16_f32':
            return put_i(f2h(F(1)))
        if mn == 'v_cvt_pkrtz_f16_f32':
            return put_i(f2h(F(1), rtz=True) | (f2h(F(2), rtz=True) << 16))
        if mn == 'v_cvt_pknorm_u16_f32':
            q = lambda x: int(round(min(max(x, 0.0), 1.0) * 65535))  # noqa: E731
            return put_i(q(F(1)) | (q(F(2)) << 16))
        # integer
        two = {'v_add_nc_u32': lambda a, b: a + b, 'v_add_u32': lambda a, b: a + b, 'v_sub_nc_u32': lambda a, b: a - b,
               'v_subrev_nc_u32': lambda a, b: b - a, 'v_and_b32': lambda a, b: a & b, 'v_or_b32': lambda a, b: a | b,
               'v_xor_b32': lambda a, b: a ^ b, 'v_lshlrev_b32': lambda a, b: b << (a & 31),
               'v_lshrrev_b32': lambda a, b: b >> (a & 31), 'v_mul_lo_u32': lambda a, b: a * b,
               'v_mul_hi_u32': lambda a, b: (a * b) >> 32, 'v_min_u32': min, 'v_max_u32': max,
               'v_mul_u32_u24': lambda a, b: (a & 0xffffff) * (b & 0xffffff),
               'v_mul_hi_u32_u24': lambda a, b: ((a & 0xffffff) * (b & 0xffffff)) >> 32,
               'v_bfm_b32': lambda a, b: ((1 << (a & 31)) - 1) << (b & 31),
               'v_lshrrev_b16': lambda a, b: (b & 0xffff) >> (a & 15), 'v_xnor_b32': lambda a, b: ~(a ^ b)}
        if mn in two:
            return put_i(two[mn](U(1), U(2)) & 0xffffffff)
        if mn == 'v_ashrrev_i32':
            return put_i((s32(U(2)) >> (U(1) & 31)) & 0xffffffff)
        if mn in ('v_min_i32', 'v_max_i32'):
            return put_i((min if mn == 'v_min_i32' else max)(Iv(1), Iv(2)) & 0xffffffff)
        if mn == 'v_mul_i32_i24':
            a, b = Iv(1) & 0xffffff, Iv(2) & 0xffffff
            a = a - (1 << 24) if a >> 23 else a
            b = b - (1 << 24) if b >> 23 else b
            return put_i((a * b) & 0xffffffff)
        if mn == 'v_not_b32':
            return put_i(~U(1) & 0xffffffff)
        if mn == 'v_bfrev_b32':
            return put_i(int(f'{U(1):032b}'[::-1], 2))
        if mn == 'v_bcnt_u32_b32':
            return put_i(bin(U(1)).count('1') + U(2))
        if mn == 'v_mbcnt_lo_u32_b32' or mn == 'v_mbcnt_hi_u32_b32':
            return put_i(U(2))   # lane 0: no lanes below it
        three = {'v_bfe_u32': None, 'v_bfe_i32': None,
                 'v_bfi_b32': lambda a, b, c: (a & b) | (~a & c),
                 'v_lshl_or_b32': lambda a, b, c: (a << (b & 31)) | c,
                 'v_lshl_add_u32': lambda a, b, c: (a << (b & 31)) + c,
                 'v_add_lshl_u32': lambda a, b, c: (a + b) << (c & 31),
                 'v_add3_u32': lambda a, b, c: a + b + c, 'v_or3_b32': lambda a, b, c: a | b | c,
                 'v_and_or_b32': lambda a, b, c: (a & b) | c, 'v_xor3_b32': lambda a, b, c: a ^ b ^ c,
                 'v_xad_u32': lambda a, b, c: (a ^ b) + c,
                 'v_mad_u32_u24': lambda a, b, c: (a & 0xffffff) * (b & 0xffffff) + c,
                 'v_alignbit_b32': lambda a, b, c: (((a << 32) | b) >> (c & 31)),
                 'v_perm_b32': None, 'v_max3_u32': lambda a, b, c: max(a, b, c), 'v_min3_u32': lambda a, b, c: min(a, b, c),
                 'v_med3_u32': lambda a, b, c: sorted([a, b, c])[1]}
        if mn in three and three[mn] is not None:
            return put_i(three[mn](U(1), U(2), U(3)) & 0xffffffff)
        if mn in ('v_bfe_u32', 'v_bfe_i32'):
            a, offs, wid = U(1), U(2) & 31, U(3) & 31
            r = (a >> offs) & ((1 << wid) - 1) if wid else 0
            if mn == 'v_bfe_i32' and wid and r >> (wid - 1):
                r -= 1 << wid
            return put_i(r & 0xffffffff)
        if mn in ('v_med3_i32', 'v_max3_i32', 'v_min3_i32'):
            a, b, c = Iv(1), Iv(2), Iv(3)
            r = sorted([a, b, c])[1] if mn == 'v_med3_i32' else (max if 'max' in mn else min)(a, b, c)
            return put_i(r & 0xffffffff)
        if mn in ('v_cubeid_f32', 'v_cubesc_f32', 'v_cubetc_f32', 'v_cubema_f32'):
            return put_f(cube(mn, F(1), F(2), F(3)))
        raise Unsupported(mn)

    # ---- interpolation and export
    def interp(self, inst):
        mn, o = inst.mn, inst.ops
        m = re.search(r'attr(\d+)\.([xyzw])', ' '.join(o))
        if not m:
            raise Unsupported(inst.text)
        if mn == 'v_interp_p1_f32':
            return   # the second half writes the value
        vals = self.attrs.get(int(m.group(1)))
        if vals is None:
            raise Unsupported(f'attribute {m.group(1)} not given (--attr {m.group(1)}=...)')
        x = vals['xyzw'.index(m.group(2))]
        if self.spec['exec'] & 1:
            self.put(o[0], f2b(x))

    def export(self, inst):
        o = inst.ops
        target = o[0]
        compr = 'compr' in inst.mods
        regs = o[1:5]
        if compr:
            out = []
            for r in regs[::2]:
                if r == 'off':
                    out += [None, None]
                else:
                    b = self.ival(r)
                    out += [h2f(b & 0xffff), h2f(b >> 16)]
        else:
            out = [None if r == 'off' else b2f(self.ival(r)) for r in regs]
        if self.spec['exec'] & 1:
            self.exports[target] = out

    # ---- memory reads
    def vmem(self, inst):
        mn, o, mods = inst.mn, inst.ops, inst.mods
        if not (self.spec['exec'] & 1):
            return
        if mn.startswith('image_'):
            return self.image(inst)
        if mn.startswith('buffer_load_dword'):
            n = {'': 1, 'x2': 2, 'x3': 3, 'x4': 4}[mn.split('dword', 1)[1]]
            d = self.bits(o[2], 4)
            base = (d & 0xffffffff) | (((d >> 32) & 0xffff) << 32)
            stride = (d >> 48) & 0x3fff
            off = sum(int(m.split(':')[1], 0) for m in mods if m.startswith('offset:'))
            idx = self.ival(o[1]) if 'idxen' in mods else 0
            voff = self.ival(o[1]) if 'offen' in mods else 0
            soff = self.ival(o[3]) if len(o) > 3 else 0
            vals = self.load(base + idx * stride + voff + soff + off, n)
            kind, first, _ = self.dest(o[0])
            for k, x in enumerate(vals):
                self.wr(kind, first + k, x)
            return
        if mn in ('ds_read_b32', 'ds_read2_b32', 'ds_write_b32', 'ds_write2_b32', 'ds_add_u32'):
            off = {k: int(v, 0) for k, v in (m.split(':') for m in mods if ':' in m)}
            if mn == 'ds_read_b32':
                a = self.ival(o[1]) + off.get('offset', 0)
                return self.put(o[0], self.lds.get(a, 0))
            if mn == 'ds_read2_b32':
                a = self.ival(o[1])
                kind, first, _ = self.dest(o[0])
                self.wr(kind, first, self.lds.get(a + 4 * off.get('offset0', 0), 0))
                self.wr(kind, first + 1, self.lds.get(a + 4 * off.get('offset1', 0), 0))
                return
            if mn == 'ds_write_b32':
                self.lds[self.ival(o[0]) + off.get('offset', 0)] = self.ival(o[1])
                return
            if mn == 'ds_write2_b32':
                a = self.ival(o[0])
                self.lds[a + 4 * off.get('offset0', 0)] = self.ival(o[1])
                self.lds[a + 4 * off.get('offset1', 0)] = self.ival(o[2])
                return
            a = self.ival(o[0]) + off.get('offset', 0)
            self.lds[a] = (self.lds.get(a, 0) + self.ival(o[1])) & 0xffffffff
            return
        raise Unsupported(mn)

    def image(self, inst):
        mn, o, mods = inst.mn, inst.ops, inst.mods
        res = re.match(r's\[(\d+):', o[2])
        if not res or int(res.group(1)) not in self.images:
            raise Unsupported(f'{mn}: image {o[2]} not given (--image s{res.group(1) if res else "?"}=FILE)')
        img = self.images[int(res.group(1))]
        h, w = img.shape[:2]
        t = o[1].strip()
        rng = re.fullmatch(r'v\[(\d+):(\d+)\]', t)
        if rng:
            coords = [f'v{k}' for k in range(int(rng.group(1)), int(rng.group(2)) + 1)]
        elif t.startswith('['):
            coords = [c.strip() for c in t[1:-1].split(',')]
        else:
            coords = [t]
        dmask = next((int(m.split(':')[1], 16) for m in mods if m.startswith('dmask:')), 0x1)
        if mn == 'image_load':
            x, y = self.ival(coords[0]), self.ival(coords[1]) if len(coords) > 1 else 0
            texel = img[min(max(s32(y), 0), h - 1), min(max(s32(x), 0), w - 1)]
        elif mn.startswith('image_sample') or mn.startswith('image_gather'):
            u, v = b2f(self.ival(coords[0])), b2f(self.ival(coords[1]))
            fx, fy = u * w - 0.5, v * h - 0.5
            x0, y0 = math.floor(fx), math.floor(fy)
            ax, ay = fx - x0, fy - y0
            cl = lambda a, n: min(max(a, 0), n - 1)  # noqa: E731
            t = lambda xx, yy: img[cl(yy, h), cl(xx, w)]  # noqa: E731
            texel = ((t(x0, y0) * (1 - ax) + t(x0 + 1, y0) * ax) * (1 - ay)
                     + (t(x0, y0 + 1) * (1 - ax) + t(x0 + 1, y0 + 1) * ax) * ay)
        else:
            raise Unsupported(mn)
        chans = [float(texel[c]) if c < len(texel) else (1.0 if c == 3 else 0.0) for c in range(4)]
        kind, first, _ = self.dest(o[0])
        k = 0
        for c in range(4):
            if dmask >> c & 1:
                self.wr(kind, first + k, f2b(chans[c]))
                k += 1


def cmp_class(x, klass):
    """v_cmp_class_f32: bit 0 signalling NaN, 1 quiet NaN, 2 -inf, 3 -normal,
    4 -denormal, 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf."""
    if math.isnan(x):
        return bool(klass & 3)
    neg = math.copysign(1.0, x) < 0
    if math.isinf(x):
        return bool(klass >> (2 if neg else 9) & 1)
    if x == 0:
        return bool(klass >> (5 if neg else 6) & 1)
    den = abs(x) < 2 ** -126
    bit = (4 if den else 3) if neg else (7 if den else 8)
    return bool(klass >> bit & 1)


def cube(mn, x, y, z):
    ax, ay, az = abs(x), abs(y), abs(z)
    if az >= ax and az >= ay:
        face, sc, tc, ma = (5 if z < 0 else 4), (-x if z < 0 else x), -y, 2 * z
    elif ay >= ax:
        face, sc, tc, ma = (3 if y < 0 else 2), x, (-z if y < 0 else z), 2 * y
    else:
        face, sc, tc, ma = (1 if x < 0 else 0), (z if x < 0 else -z), -y, 2 * x
    return {'v_cubeid_f32': float(face), 'v_cubesc_f32': sc, 'v_cubetc_f32': tc, 'v_cubema_f32': ma}[mn]


# ---- inputs ----------------------------------------------------------------

def parse_attrs(specs, pixel, size):
    x, y = pixel
    W, H = size
    env = dict(x=x, y=y, W=W, H=H, u=r32((x + 0.5) / W), v=r32((y + 0.5) / H), math=math)
    out = {0: [env['u'], env['v'], 0.0, 1.0]}
    for s in specs or []:
        n, _, exprs = s.partition('=')
        vals = [float(eval(e, {'__builtins__': {}}, env)) for e in exprs.split(',')]  # noqa: S307 (the user's own expressions)
        out[int(n)] = (vals + [0.0, 0.0, 0.0, 1.0])[:4]
    return out


def load_memory(path):
    if not path:
        return {}
    with open(path) as f:
        raw = json.load(f)
    mem = {}
    for k, words in raw.items():
        a = int(k, 0)
        for i, wv in enumerate(words):
            mem[a + 4 * i] = int(wv, 0) if isinstance(wv, str) else (f2b(wv) if isinstance(wv, float) else int(wv))
    return mem


def load_image(spec):
    import numpy as np
    k, _, path = spec.partition('=')
    if path.endswith('.npy'):
        arr = np.load(path, allow_pickle=False).astype(np.float64)
    else:
        import dumpval
        arr = dumpval.Dump(path).values
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return int(k.lstrip('s')), arr


def make(listing, a, pixel, omod=None, cap=None):
    stage_cap = STAGE_CAP.get(listing.stage or 'Ps', 128)
    cap_v = a.loop_cap if cap is None else cap
    loop_cap = None if cap_v in (None, 'none') else (stage_cap if cap_v == 'stage' else int(cap_v))
    sg = {}
    for s in a.sgpr or []:
        k, _, v = s.partition('=')
        sg[k] = int(v, 0)
    images = dict(load_image(s) for s in a.image or [])
    m = Machine(listing, pixel=pixel, size=a.size, attrs=parse_attrs(a.attr, pixel, a.size), sgprs=sg,
                   memory=load_memory(a.memory), images=images, omod=omod or a.omod, loop_cap=loop_cap,
                   zero_missing=a.zero_missing, trace=getattr(a, 'trace', False))
    for v in a.vgpr or []:
        k, _, val = v.partition('=')
        m.v[int(k.lstrip('v'))] = int(val, 0) & 0xffffffff
    return m


def loop_report(m, stage):
    cap = STAGE_CAP.get(stage or 'Ps', 128)
    lines = []
    for h, (entries, most, total, capped) in sorted(m.loops.items()):
        flag = (' PAST THE STAGE CAP (cut unless its count is fixed by the code: emit/trips.rs)'
                if most > cap else '')
        cut = f', cut {capped}x by the emulated cap' if capped else ''
        lines.append(f'  loop at {h:#06x}: {entries} entries, most trips per entry {most}, all {total}{cut}'
                     f' (cap for {stage or "?"}: {cap}){flag}')
    return lines


def fmt(vals):
    return '[' + ', '.join('-' if v is None else f'{v:.5g}' for v in vals) + ']'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(s):
        s.add_argument('listing')
        s.add_argument('--size', type=lambda t: tuple(map(int, t.lower().split('x'))), default=(1, 1))
        s.add_argument('--attr', action='append')
        s.add_argument('--sgpr', action='append')
        s.add_argument('--vgpr', action='append', help='vN=VALUE at the start (a compute thread id: v0-v2)')
        s.add_argument('--memory')
        s.add_argument('--image', action='append')
        s.add_argument('--zero-missing', action='store_true')
        s.add_argument('--omod', choices=('apply', 'ignore'), default='apply')
        s.add_argument('--loop-cap', default='none', help='none, stage, or a number')
        s.add_argument('--no-check', action='store_true', help='do not check modifiers against the encoding')
    s = sub.add_parser('run'); common(s); s.add_argument('--pixel', default='0,0'); s.add_argument('--trace', action='store_true')
    s = sub.add_parser('loops'); common(s); s.add_argument('--pixel', default='0,0')
    s = sub.add_parser('diff'); common(s); s.add_argument('dump'); s.add_argument('--pixels', nargs='+', required=True)
    s.add_argument('--mrt', default='mrt0'); s.add_argument('--variants', action='store_true')
    a = ap.parse_args()
    L = Listing(a.listing)
    if a.cmd in ('run', 'loops'):
        px = tuple(map(int, a.pixel.split(',')))
        m = make(L, a, px)
        m.check = not a.no_check
        try:
            m.run()
            status = 'ended'
        except Killed as e:
            status = f'killed: {e}'
        if a.cmd == 'run':
            print(f'{L.name or a.listing} ({L.stage}) pixel {px}: {status} after {m.steps} instructions')
            for t, vals in sorted(m.exports.items()):
                print(f'  {t}: {fmt(vals)}')
            if m.omod_sites:
                print('  output modifiers run (offset: times):', {hex(k): n for k, n in m.omod_sites.items()},
                      f'({a.omod})')
        print('\n'.join(loop_report(m, L.stage)) or '  no loops')
        return
    # diff
    import dumpval
    d = dumpval.Dump(a.dump)
    variants = [('as given', a.omod, a.loop_cap)]
    if a.variants:
        variants = [('omod applied, no cap', 'apply', 'none'), ('omod ignored, no cap', 'ignore', 'none'),
                    ('omod applied, translator cap', 'apply', 'stage'), ('omod ignored, translator cap', 'ignore', 'stage')]
    err = {v[0]: [] for v in variants}
    print(f'{L.name} ({L.stage}) against {d.name} ({"raw" if d.exact else "png"}; {a.mrt})')
    for p in a.pixels:
        px = tuple(map(int, p.split(',')))
        got = [float(c) for c in d.at(*px)]
        line = f'({px[0]},{px[1]}) dump {fmt(got)}'
        for name, om, cap in variants:
            m = make(L, a, px, om, cap)
            m.check = not a.no_check
            try:
                m.run()
                out = m.exports.get(a.mrt, [None] * 4)
            except Killed:
                out = [None] * 4
            line += f' | {name}: {fmt(out)}'
            for c in range(min(len(got), 4)):
                if out[c] is not None:
                    tol = max(d.quantum(got[c]), 1e-6)
                    err[name].append(abs(out[c] - got[c]) / max(abs(got[c]), tol))
        print(line)
    print('mean relative difference to the dump (channels the dump holds):')
    best = None
    for name, e in err.items():
        if e:
            mean = sum(e) / len(e)
            print(f'  {name}: {mean:.4f}')
            if best is None or mean < best[1]:
                best = (name, mean)
    if best and len(variants) > 1:
        print(f'closest to what our translation drew: {best[0]}')


if __name__ == '__main__':
    main()
