#!/usr/bin/env -S python3 -I
"""tools/refcompare.py: our frame against a reference picture (a capture of
the real game), in linear light.

  refcompare.py align REF OURS [-o DIR]
      SIFT features, ratio test, a partial affine (rotation, uniform scale,
      shift) by RANSAC; REF warped onto OURS' pixels as DIR/ref-aligned.png,
      both side by side as DIR/pair.png, the matrix in DIR/align.json.
  refcompare.py patches REF_ALIGNED OURS PATCHES.json [--boxes OUT.png]
      Per patch: linear luminance Y of ours and of the reference, the ratio
      real/ours, L* of both, mean linear RGB. OUT.png: the boxes drawn.
  refcompare.py tone REF_ALIGNED OURS PATCHES.json
      The tone-curve test: a capture's brightness or gamma (or our tone map)
      changes the ratio as a function of lightness alone, so dark directly
      lit pixels and bounce-lit pixels of the same lightness must show the
      same ratio. If dark direct pixels match (ratio near 1) while bounce
      pixels at the same L* are short, the gap is in the light, not the curve.
  refcompare.py ab A B PATCHES.json [--ref REF_ALIGNED]
      Two of our runs (B against A), and the reference if given.
  refcompare.py all REF OURS PATCHES.json [-o DIR]
      align, then patches and tone on the aligned pair.

PATCHES.json: a list of entries, either [name, kind, [x0,y0,x1,y1]] with an
optional 4th [dx, dy] (the reference's box moved by it) or
{"name", "kind", "box", "ref_box"?, "pct"?: [lo, hi]} (only the pixels of
ours whose luminance lies in that percentile band of the box, and the
reference's in the same band of its box). kind: "direct" (lit by a lamp or
the sun) or "bounce" (lit only indirectly); anything else is reported only.
Boxes are in OURS' pixels.

Untrusted inputs (anything not already re-encoded) go through
tools/safe-image.sh first; --trusted skips that for files it wrote.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rflib  # noqa: E402

import numpy as np  # noqa: E402


def safe_copy(path, trusted, tmp):
    """A re-encoded copy of `path` (tools/safe-image.sh) unless trusted."""
    if trusted:
        return path
    out = os.path.join(tmp, f'{len(os.listdir(tmp)):02d}-' + os.path.basename(path).rsplit('.', 1)[0] + '.png')
    subprocess.run([os.path.join(rflib.TOOLS, 'safe-image.sh'), path, out], check=True)
    return out


def load_rgb(path):
    """(h, w, 3) uint8 RGB of a PNG written by safe-image.sh or by us."""
    a = rflib.read_png(path)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return a[:, :, :3]


def lin(img):
    return rflib.srgb_to_linear(img.astype(np.float64) / 255.0)


def parse_patches(path):
    with open(path) as f:
        raw = json.load(f)
    out = []
    for e in raw:
        if isinstance(e, dict):
            box = list(e['box'])
            ref = list(e.get('ref_box', box))
            out.append(dict(name=e['name'], kind=e.get('kind', ''), box=box, ref=ref, pct=e.get('pct')))
        else:
            name, kind, box = e[0], e[1], list(e[2])
            ref = box
            if len(e) > 3 and e[3]:
                dx, dy = e[3]
                ref = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
            out.append(dict(name=name, kind=kind, box=box, ref=ref, pct=None))
    return out


def patch_values(img_lin, box, pct=None):
    """(mean Y, mean linear RGB, pixel count) of a box, optionally only the
    pixels in a luminance percentile band of it."""
    x0, y0, x1, y1 = box
    px = img_lin[y0:y1, x0:x1].reshape(-1, 3)
    if px.size == 0:
        return float('nan'), np.full(3, np.nan), 0
    y = rflib.luminance(px)
    if pct:
        lo, hi = np.percentile(y, pct)
        m = (y >= lo) & (y <= hi)
        px, y = px[m], y[m]
    return float(y.mean()), px.mean(0), int(len(y))


def cmd_align(ref_path, ours_path, outdir):
    import cv2
    ref = load_rgb(ref_path)
    ours = load_rgb(ours_path)
    g1 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(ours, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        rflib.die('no features found in one of the pictures')
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 6:
        rflib.die(f'only {len(good)} matches: not the same view?')
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    H, mask = cv2.estimateAffinePartial2D(p1, p2, ransacReprojThreshold=3)
    if H is None:
        rflib.die('no affine fits the matches')
    inliers = int(mask.sum())
    scale = float(np.hypot(H[0, 0], H[1, 0]))
    angle = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
    print(f'matches {len(good)} inliers {inliers} scale {scale:.4f} rotation {angle:.2f} deg '
          f'shift {H[0, 2]:.1f},{H[1, 2]:.1f}')
    if inliers < 20:
        print(f'WARNING: {inliers} inliers is few; check {outdir}/pair.png by eye', file=sys.stderr)
    warped = cv2.warpAffine(ref, H, (ours.shape[1], ours.shape[0]), flags=cv2.INTER_AREA)
    os.makedirs(outdir, exist_ok=True)
    rflib.write_png(os.path.join(outdir, 'ref-aligned.png'), warped)
    rflib.write_png(os.path.join(outdir, 'pair.png'), np.hstack([warped, ours]))
    with open(os.path.join(outdir, 'align.json'), 'w') as f:
        json.dump(dict(matches=len(good), inliers=inliers, matrix=H.tolist(), scale=scale, rotation=angle), f)
    return os.path.join(outdir, 'ref-aligned.png')


def cmd_patches(ref_path, ours_path, patches, boxes_out=None):
    ref, ours = load_rgb(ref_path), load_rgb(ours_path)
    if ref.shape != ours.shape:
        rflib.die(f'sizes differ: {ref.shape} vs {ours.shape} (align first)')
    rl, ol = lin(ref), lin(ours)
    print(f"{'patch':26s} {'kind':7s} {'Y ours':>8s} {'Y real':>8s} {'real/ours':>9s} {'L ours':>6s} {'L real':>6s}"
          f"  linear rgb ours / real")
    rows = []
    for p in patches:
        yo, co, n = patch_values(ol, p['box'], p['pct'])
        yr, cr, _ = patch_values(rl, p['ref'], p['pct'])
        ratio = yr / yo if yo > 0 else float('inf')
        rows.append(dict(p, yo=yo, yr=yr, ratio=ratio, lo=rflib.lightness(yo), lr=rflib.lightness(yr), n=n))
        print(f"{p['name'][:26]:26s} {p['kind'][:7]:7s} {yo:8.4f} {yr:8.4f} {ratio:9.2f} {rflib.lightness(yo):6.1f} "
              f"{rflib.lightness(yr):6.1f}  {np.round(co, 3)} / {np.round(cr, 3)}")
    if boxes_out:
        draw_boxes(ref, ours, patches, boxes_out)
    return rows


def draw_boxes(ref, ours, patches, path):
    import cv2
    a, b = ref.copy(), ours.copy()
    for p in patches:
        col = (0, 255, 0) if p['kind'] == 'direct' else (255, 0, 255)
        cv2.rectangle(b, tuple(p['box'][:2]), tuple(p['box'][2:]), col, 1)
        cv2.putText(b, p['name'][:12], (p['box'][0], max(8, p['box'][1] - 2)), 0, 0.3, col, 1)
        cv2.rectangle(a, tuple(p['ref'][:2]), tuple(p['ref'][2:]), col, 1)
    rflib.write_png(path, np.hstack([a, b]))


def tone_verdict(rows, near=6.0):
    """The tone-curve test on patch rows (see the module text): the direct
    patches darker than the median direct one against the bounce patches,
    each bounce patch paired with the direct patches within `near` L* of it.
    Returns (text lines, verdict)."""
    direct = sorted((r for r in rows if r['kind'] == 'direct' and r['yo'] > 0), key=lambda r: r['lo'])
    bounce = [r for r in rows if r['kind'] == 'bounce' and r['yo'] > 0]
    lines = []
    if not direct or not bounce:
        return ['tone test needs both "direct" and "bounce" patches'], 'undecided'
    med = np.median([r['lo'] for r in direct])
    dark = [r for r in direct if r['lo'] <= med]
    dr = float(np.exp(np.mean([np.log(r['ratio']) for r in dark])))
    br = float(np.exp(np.mean([np.log(r['ratio']) for r in bounce])))
    lines.append(f'dark direct patches (L* <= {med:.0f}): geometric mean real/ours {dr:.2f} over {len(dark)}')
    lines.append(f'bounce patches: geometric mean real/ours {br:.2f} over {len(bounce)}')
    split = 0
    for b in sorted(bounce, key=lambda r: r['lo']):
        same = [d for d in direct if abs(d['lo'] - b['lo']) <= near]
        if same:
            d = float(np.exp(np.mean([np.log(x['ratio']) for x in same])))
            gap = b['ratio'] / d
            split += gap >= 1.3 or gap <= 1 / 1.3
            lines.append(f"  {b['name'][:24]:24s} L* {b['lo']:5.1f}: bounce {b['ratio']:.2f} vs direct {d:.2f} "
                         f"at the same lightness ({len(same)} patches): {gap:.2f}x")
        else:
            lines.append(f"  {b['name'][:24]:24s} L* {b['lo']:5.1f}: bounce {b['ratio']:.2f}, no direct patch within {near} L*")
    if 0.85 <= dr <= 1.18 and br >= 1.3:
        verdict = 'NOT A TONE CURVE: dark direct pixels match while bounce-lit ones are short (the light is missing)'
    elif split == 0 and abs(np.log(br / dr)) < np.log(1.15):
        verdict = 'consistent with a tone curve or capture brightness: both classes move together'
    else:
        verdict = 'undecided: add direct patches at the bounce patches\' lightness (use "pct" bands)'
    return lines, verdict


def cmd_ab(a_path, b_path, patches, ref_path=None):
    a, b = lin(load_rgb(a_path)), lin(load_rgb(b_path))
    r = lin(load_rgb(ref_path)) if ref_path else None
    print(f"{'patch':26s} {'Y A':>8s} {'Y B':>8s} {'B/A':>6s}" + (f" {'Y real':>8s} {'real/A':>6s} {'real/B':>6s}" if r is not None else ''))
    for p in patches:
        ya, ca, _ = patch_values(a, p['box'], p['pct'])
        yb, cb, _ = patch_values(b, p['box'], p['pct'])
        s = f"{p['name'][:26]:26s} {ya:8.4f} {yb:8.4f} {yb / ya:6.2f}"
        if r is not None:
            yr, _, _ = patch_values(r, p['ref'], p['pct'])
            s += f" {yr:8.4f} {yr / ya:6.2f} {yr / yb:6.2f}"
        print(s, np.round(ca, 3), np.round(cb, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trusted', action='store_true', help='inputs were already re-encoded (tools/safe-image.sh)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('align'); s.add_argument('ref'); s.add_argument('ours'); s.add_argument('-o', '--out', default='.')
    s = sub.add_parser('patches'); s.add_argument('ref'); s.add_argument('ours'); s.add_argument('patches'); s.add_argument('--boxes')
    s = sub.add_parser('tone'); s.add_argument('ref'); s.add_argument('ours'); s.add_argument('patches'); s.add_argument('--near', type=float, default=6.0)
    s = sub.add_parser('ab'); s.add_argument('a'); s.add_argument('b'); s.add_argument('patches'); s.add_argument('--ref')
    s = sub.add_parser('all'); s.add_argument('ref'); s.add_argument('ours'); s.add_argument('patches'); s.add_argument('-o', '--out', default='.')
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='refcompare-') as tmp:
        safe = lambda p: safe_copy(p, a.trusted, tmp)  # noqa: E731
        if a.cmd == 'align':
            cmd_align(safe(a.ref), safe(a.ours), a.out)
        elif a.cmd == 'patches':
            cmd_patches(safe(a.ref), safe(a.ours), parse_patches(a.patches), a.boxes)
        elif a.cmd == 'tone':
            rows = cmd_patches(safe(a.ref), safe(a.ours), parse_patches(a.patches))
            lines, verdict = tone_verdict(rows, a.near)
            print('\n'.join(lines)); print('VERDICT:', verdict)
        elif a.cmd == 'ab':
            cmd_ab(safe(a.a), safe(a.b), parse_patches(a.patches), safe(a.ref) if a.ref else None)
        elif a.cmd == 'all':
            ours = safe(a.ours)
            aligned = cmd_align(safe(a.ref), ours, a.out)
            print()
            rows = cmd_patches(aligned, ours, parse_patches(a.patches), os.path.join(a.out, 'boxes.png'))
            lines, verdict = tone_verdict(rows)
            print('\n'.join(lines)); print('VERDICT:', verdict)


if __name__ == '__main__':
    main()
