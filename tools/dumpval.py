#!/usr/bin/env -S python3 -I
"""tools/dumpval.py: the values a texture dump holds.

VIctory's texture dumps (VICTORY_DUMP_TARGETS, _SOURCES, _AFTER, _COPIES:
crate::capture::dump_one) are 8-bit PNGs; float and wide formats are scaled
for display, and run.log says how, per file:

  texture dump: frame 1100 step 14 src 0x... mip 0 ... 256x256 f10 (256x256 f10)
  scaled for display (value = 0 + cube of (byte/255) * 0.5): ... file NAME.png

so value = low + (byte/255)^3 * range for float colour (formats 1-2, 9-10,
26) and low + byte/255 * range otherwise; 8-bit colour is byte/255 as is.
This tool reads that line and turns the PNG back into values. Where a raw
dump of the same name exists (NAME.npy, VICTORY_DUMP_RAW=1), it is read
instead: exact values, alpha included. Mip 0 of a target, and anything
above 512 texels a side, is saved at half size (every second texel): texel
coordinates are given in the texture's own size and mapped.

  dumpval.py info FILE...                  scale, size and per-channel min/mean/max
  dumpval.py at FILE X Y [X Y ...]         values at texels (the texture's coordinates)
  dumpval.py box FILE X0 Y0 X1 Y1          mean, min, max over a box
  dumpval.py line FILE (--row Y | --col X) [--step N]
                                           values along a row or column
  dumpval.py npy FILE OUT.npy              all values as a (h, w, channels) float32 array
  dumpval.py find RUN PATTERN              the dump files of a run whose log line matches

FILE is a path to a dump PNG (its run.log is found beside it) or RUN:NAME.
The 8-bit steps limit precision: with the cube curve a byte step at value v
is about 3 * v^(2/3) * range^(1/3) / 255; `info` prints it at the maximum.
"""

import argparse
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rflib  # noqa: E402

import numpy as np  # noqa: E402

LINE = re.compile(r'texture dump: frame (\d+) step (\d+) (\S+) (\S+) mip (\d+) \(title mip \d+\) of \d+ (\d+)x(\d+) f(\d+) '
                  r'\((\d+)x(\d+) f(\d+)\) (.*?)(?:: mean rgba .*?)? file (\S+)\.png')
SCALE = re.compile(r'scaled for display \(value = (\S+) \+ (cube of )?\(byte/255\) \* (\S+)\)')
GREY = set(range(19, 23)) | set(range(39, 48)) | set(range(53, 66))

_LOGS = {}


def log_index(folder):
    """NAME -> dict(frame, step, role, resource, mip, w, h, format, how, low, range, cube) from a run's log."""
    if folder in _LOGS:
        return _LOGS[folder]
    idx = {}
    for name in ('run.clean.log', 'run.log'):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        for line in rflib.log_lines(path):
            if 'texture dump:' not in line:
                continue
            m = LINE.search(line)
            if not m:
                continue
            f, step, role, res, mip, w, h, fmt, _, _, _, how, name_ = m.groups()
            e = dict(frame=int(f), step=int(step), role=role, resource=res, mip=int(mip), w=int(w), h=int(h),
                     format=int(fmt), how=how, low=0.0, range=1.0, cube=False, line=line)
            s = SCALE.search(how)
            if s:
                e['low'], e['cube'], e['range'] = float(s.group(1)), bool(s.group(2)), float(s.group(3))
            elif 'decoded' in how or how in ('8-bit', 'as is'):
                pass
            else:
                e['how'] = how
            idx[name_] = e
        break
    _LOGS[folder] = idx
    return idx


def resolve(spec):
    if ':' in spec and not os.path.exists(spec):
        run, name = spec.split(':', 1)
        spec = os.path.join(rflib.run_folder(run), name if name.endswith(('.png', '.npy')) else name + '.png')
    if not os.path.exists(spec):
        rflib.die(f'no file {spec}')
    folder, base = os.path.split(os.path.abspath(spec))
    name = re.sub(r'\.(png|npy)$', '', base)
    e = log_index(folder).get(name)
    if e is None:
        rflib.die(f'{base}: no texture dump line for it in {folder}/run.log')
    return folder, name, e


class Dump:
    def __init__(self, spec):
        self.folder, self.name, self.e = resolve(spec)
        e = self.e
        raw = os.path.join(self.folder, self.name + '.npy')
        if os.path.exists(raw):
            # Raw values (VICTORY_DUMP_RAW): exact, full size.
            self.values = np.load(raw, allow_pickle=False).astype(np.float64)
            if self.values.ndim == 2:
                self.values = self.values[:, :, None]
            self.exact, self.step = True, 1
            return
        png = rflib.read_png(os.path.join(self.folder, self.name + '.png')).astype(np.float64)
        ph, pw = png.shape[:2]
        self.step = max(1, round(e['w'] / pw))
        t = png[:, :, :3] / 255.0
        if e['format'] in GREY:
            t = t[:, :, :1]
        if 'scaled for display' in e['how']:
            v = e['low'] + (t ** 3 if e['cube'] else t) * e['range']
        else:
            v = t
        self.values, self.exact = v, False

    def at(self, x, y):
        return self.values[min(y // self.step, self.values.shape[0] - 1), min(x // self.step, self.values.shape[1] - 1)]

    def quantum(self, v):
        """One byte step of the PNG at value v (0 for raw dumps)."""
        if self.exact:
            return 0.0
        e = self.e
        if 'scaled for display' not in e['how']:
            return 1 / 255
        if not e['cube']:
            return e['range'] / 255
        t = max((v - e['low']) / e['range'], 0.0) ** (1 / 3)
        return 3 * t * t * e['range'] / 255


def fmt(v):
    return '[' + ', '.join(f'{x:.5g}' for x in np.atleast_1d(v)) + ']'


def cmd_info(paths):
    for p in paths:
        d = Dump(p)
        e = d.e
        v = d.values.reshape(-1, d.values.shape[2])
        src = 'raw .npy (exact)' if d.exact else (f"png at 1/{d.step} size, {e['how']}" if d.step > 1 else f"png, {e['how']}")
        print(f"{d.name}: frame {e['frame']} step {e['step']} {e['role']} {e['resource']} mip {e['mip']} "
              f"{e['w']}x{e['h']} f{e['format']}; {src}")
        mx = v.max(0)
        print(f"  min {fmt(v.min(0))} mean {fmt(v.mean(0))} max {fmt(mx)}"
              + ('' if d.exact else f"  (one byte at the max: {fmt([d.quantum(m) for m in mx])})"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('info'); s.add_argument('files', nargs='+')
    s = sub.add_parser('at'); s.add_argument('file'); s.add_argument('xy', nargs='+', type=int)
    s = sub.add_parser('box'); s.add_argument('file'); s.add_argument('box', nargs=4, type=int)
    s = sub.add_parser('line'); s.add_argument('file'); s.add_argument('--row', type=int); s.add_argument('--col', type=int); s.add_argument('--step', type=int, default=16)
    s = sub.add_parser('npy'); s.add_argument('file'); s.add_argument('out')
    s = sub.add_parser('find'); s.add_argument('run'); s.add_argument('pattern')
    a = ap.parse_args()
    if a.cmd == 'info':
        cmd_info(a.files)
    elif a.cmd == 'at':
        d = Dump(a.file)
        if len(a.xy) % 2:
            rflib.die('give X Y pairs')
        for x, y in zip(a.xy[::2], a.xy[1::2]):
            v = d.at(x, y)
            print(f'({x},{y}): {fmt(v)}' + ('' if d.exact else f'  +- {fmt([d.quantum(c) / 2 for c in v])}'))
    elif a.cmd == 'box':
        d = Dump(a.file)
        x0, y0, x1, y1 = a.box
        v = d.values[y0 // d.step:max(y0 // d.step + 1, y1 // d.step), x0 // d.step:max(x0 // d.step + 1, x1 // d.step)]
        v = v.reshape(-1, v.shape[2])
        print(f'box {a.box} ({len(v)} samples): mean {fmt(v.mean(0))} min {fmt(v.min(0))} max {fmt(v.max(0))}')
    elif a.cmd == 'line':
        d = Dump(a.file)
        if (a.row is None) == (a.col is None):
            rflib.die('give --row or --col')
        n = d.e['w'] if a.row is not None else d.e['h']
        for i in list(range(0, n, a.step)) + ([n - 1] if (n - 1) % a.step else []):
            x, y = (i, a.row) if a.row is not None else (a.col, i)
            print(f'({x},{y}): {fmt(d.at(x, y))}')
    elif a.cmd == 'npy':
        d = Dump(a.file)
        np.save(a.out, d.values.astype(np.float32))
        print(f'{a.out}: {d.values.shape} float32' + ('' if d.exact else f' (from the 8-bit PNG at 1/{d.step} size)'))
    elif a.cmd == 'find':
        folder = rflib.run_folder(a.run)
        rx = re.compile(a.pattern, re.I)
        for name, e in sorted(log_index(folder).items(), key=lambda kv: (kv[1]['frame'], kv[1]['step'], kv[1]['mip'])):
            if rx.search(e['line']):
                ok = os.path.exists(os.path.join(folder, name + '.png'))
                print(f"{name}.png{'' if ok else ' (no file)'}  {e['how']}")


if __name__ == '__main__':
    main()
