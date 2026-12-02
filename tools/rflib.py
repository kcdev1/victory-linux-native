"""Shared helpers of the render-fault tools (tools/refcompare.py,
tools/listing.py, tools/dumpval.py, tools/shader-names, tools/gcn_emu.py).

Run the tools with `python3 -I` (they add their own folder to the path, and
nothing else): what they read comes from ~/sandbox/untrusted and is data.

Nothing here runs or opens anything but plain files.
"""

import os
import re
import struct
import sys
import zlib

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.expanduser('~/sandbox/untrusted/home/repro')
CACHE = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'victory-rf')
# The work folder: the one that holds the worktrees, build-sandboxed.sh and
# the run scripts (tools/rr.sh, tools/prewarm.sh, tools/census/). By
# default the folder above this worktree; VICTORY_WORK says otherwise.
WORK = os.environ.get('VICTORY_WORK') or os.path.dirname(os.path.dirname(TOOLS))

ANSI = re.compile(r'\x1b\[[0-9;]*m')


def die(msg, code=2):
    print(msg, file=sys.stderr)
    sys.exit(code)


def run_folder(name):
    """A run folder by path, or by run name under ~/sandbox/untrusted/home/repro
    (`bl105` is the newest `bl105-*`)."""
    if os.path.isdir(name):
        return name
    if os.path.isdir(REPRO):
        hits = sorted(d for d in os.listdir(REPRO) if d == name or d.startswith(name + '-2'))
        if hits:
            return os.path.join(REPRO, hits[-1])
    die(f'no run folder {name!r} (neither a folder nor a run under {REPRO})')


def log_lines(path):
    """A VIctory log's lines without the colour codes."""
    with open(path, 'rb') as f:
        for raw in f:
            yield ANSI.sub('', raw.decode('utf-8', 'replace')).rstrip('\n')


# ---- PNG (the files VIctory writes: crate::shot::png, 8-bit RGB) ----------

def read_png(path):
    """(height, width, channels) uint8 array of an 8-bit, non-interlaced PNG
    (grey, grey+alpha, RGB or RGBA), decoded here with zlib alone, so an
    untrusted dump never reaches an image library. Other PNGs are refused."""
    import numpy as np
    with open(path, 'rb') as f:
        data = f.read()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'{path}: not a PNG')
    pos, idat, head = 8, [], None
    while pos + 8 <= len(data):
        n, kind = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if kind == b'IHDR':
            head = struct.unpack('>IIBBBBB', body)
        elif kind == b'IDAT':
            idat.append(body)
        elif kind == b'IEND':
            break
    if head is None:
        raise ValueError(f'{path}: no header')
    w, h, depth, ctype, _, _, interlace = head
    chans = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if depth != 8 or chans is None or interlace or w * h > 1 << 26:
        raise ValueError(f'{path}: only 8-bit non-interlaced grey/RGB(A) PNGs up to 64 Mpx are read')
    raw = zlib.decompressobj().decompress(b''.join(idat), (w * chans + 1) * h + 1)
    stride = w * chans
    if len(raw) < (stride + 1) * h:
        raise ValueError(f'{path}: short image data')
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (stride + 1) + 1).astype(np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 0xff
        elif ft in (1, 3, 4):
            cur = np.zeros(stride, dtype=np.int32)
            for x in range(stride):
                a = cur[x - chans] if x >= chans else 0
                b = prev[x]
                c = prev[x - chans] if x >= chans else 0
                if ft == 1:
                    p = a
                elif ft == 3:
                    p = (a + b) >> 1
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                cur[x] = (line[x] + p) & 0xff
        else:
            raise ValueError(f'{path}: bad filter {ft}')
        out[y] = cur
        prev = cur
    return out.reshape(h, w, chans)


def write_png(path, rgb):
    """Writes an (h, w, 3) or (h, w) uint8 array as an 8-bit PNG."""
    import numpy as np
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    ctype = {1: 0, 3: 2, 4: 6}[c]
    raw = b''.join(b'\x00' + a[y].tobytes() for y in range(h))

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ctype, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


# ---- colour ---------------------------------------------------------------

def srgb_to_linear(c):
    """sRGB-encoded values in 0..1 to linear light."""
    import numpy as np
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


LUMA = (0.2126, 0.7152, 0.0722)


def luminance(lin_rgb):
    import numpy as np
    return np.asarray(lin_rgb) @ np.array(LUMA)


def lightness(y):
    """CIE L* of relative luminance y (0..1)."""
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


# ---- shader names ---------------------------------------------------------

NAMES_INDEX = os.path.join(CACHE, 'shader-names.tsv')


def load_names(path=NAMES_INDEX):
    """hash -> (name, stage, archive, offset) from the index tools/shader-names
    builds; empty if it was not built."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) >= 5 and not line.startswith('#'):
                out[p[0]] = (p[1], p[2], p[3], p[4])
    return out


def short_name(name):
    """PS_IntegrateEnvBRDF_e4d137db_Wrapped -> PS_IntegrateEnvBRDF (the
    library prefix `tiled_lighting:` kept)."""
    return re.sub(r'(_[0-9a-f]{8})?_Wrapped$', '', name)
