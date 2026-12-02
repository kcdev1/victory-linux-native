#!/usr/bin/env -S python3 -I
"""Tests of the render-fault tools: python3 -I tools/test_rftools.py [-v]

Synthetic inputs only, except the PS_IntegrateEnvBRDF checks, which run on
its cached listing (tools/disasm.sh a467d848ace5810d) when it is there and
are skipped otherwise (the game's code is not in the repo).
"""

import json
import math
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gcn_emu  # noqa: E402
import rflib  # noqa: E402

import numpy as np  # noqa: E402


def listing(*lines, stage='Ps'):
    """A listing in the disassembler's layout from instruction texts (words
    0: no encoding to check; run with check_encoding=False)."""
    out = [f'/x/shaders.rpf@0x10 TEST_{stage}_Wrapped: no parsable DXIL program, native {stage} 64 B']
    for i, text in enumerate(lines):
        out.append(f'    {4 * i:06x}: 00000000                                     {text}')
    return gcn_emu.Listing(text='\n'.join(out))


def run(L, **kw):
    kw.setdefault('check_encoding', False)
    m = gcn_emu.Machine(L, **kw)
    m.run()
    return m


def fv(m, n):
    return gcn_emu.b2f(m.v.get(n, 0))


class Operands(unittest.TestCase):
    def test_split(self):
        self.assertEqual(gcn_emu.split_operands('v11, -v3, v10, 1.0 clamp'), (['v11', '-v3', 'v10', '1.0'], ['clamp']))
        self.assertEqual(gcn_emu.split_operands('mrt0, v0, v0, v1, v1 done compr vm'),
                         (['mrt0', 'v0', 'v0', 'v1', 'v1'], ['done', 'compr', 'vm']))
        self.assertEqual(gcn_emu.split_operands('v[28:31], [v38,v36], s[8:15], s[0:3] dim:SQ_RSRC_IMG_2D')[0],
                         ['v[28:31]', '[v38,v36]', 's[8:15]', 's[0:3]'])
        self.assertEqual(gcn_emu.split_operands('v14, v23, -abs(v18), s0')[0], ['v14', 'v23', '-abs(v18)', 's0'])

    def test_half(self):
        self.assertEqual(gcn_emu.h2f(gcn_emu.f2h(1.5)), 1.5)
        x = 1.0 + 3 * 2 ** -11   # between two halves, nearer the upper
        self.assertEqual(gcn_emu.h2f(gcn_emu.f2h(x)), 1.0 + 2 ** -9)
        self.assertEqual(gcn_emu.h2f(gcn_emu.f2h(x, rtz=True)), 1.0 + 2 ** -10)
        self.assertEqual(gcn_emu.h2f(gcn_emu.f2h(-x, rtz=True)), -(1.0 + 2 ** -10))
        self.assertEqual(gcn_emu.h2f(gcn_emu.f2h(1e6, rtz=True)), 65504.0)


class Valu(unittest.TestCase):
    def test_float_ops_and_modifiers(self):
        m = run(listing('v_mov_b32 v0, 1.0', 'v_add_f32 v1, v0, 0.5', 'v_mul_f32 v2, v1, -v1',
                        'v_fma_f32 v3, v1, v1, -1.0', 'v_rcp_f32 v4, v1 div:2', 'v_add_f32 v5, v1, v1 clamp',
                        'v_mov_b32 v6, -1', 's_endpgm'))
        self.assertEqual(fv(m, 1), 1.5)
        self.assertEqual(fv(m, 2), -2.25)
        self.assertEqual(fv(m, 3), 1.25)
        self.assertAlmostEqual(fv(m, 4), 1 / 3, places=6)
        self.assertEqual(fv(m, 5), 1.0)
        self.assertEqual(m.v[6], 0xffffffff)
        self.assertEqual(m.omod_sites, {0x10: 1})

    def test_omod_ignored(self):
        m = run(listing('v_mov_b32 v1, 2.0', 'v_rcp_f32 v4, v1 div:2', 's_endpgm'), omod='ignore')
        self.assertEqual(fv(m, 4), 0.5)

    def test_legacy_multiply(self):
        m = run(listing('v_mov_b32 v0, lit(0x7f800000)', 'v_mul_legacy_f32 v1, 0, v0', 'v_mul_f32 v2, 0, v0',
                        's_endpgm'))
        self.assertEqual(fv(m, 1), 0.0)
        self.assertTrue(math.isnan(fv(m, 2)))

    def test_transcendentals_in_revolutions(self):
        m = run(listing('v_mov_b32 v0, 0.5', 'v_sin_f32 v1, 0.15915494', 'v_cos_f32 v2, v0', 'v_exp_f32 v3, 4.0',
                        'v_log_f32 v4, 4.0', 's_endpgm'))
        self.assertAlmostEqual(fv(m, 1), math.sin(1.0), places=6)
        self.assertAlmostEqual(fv(m, 2), -1.0, places=6)
        self.assertEqual(fv(m, 3), 16.0)
        self.assertEqual(fv(m, 4), 2.0)

    def test_integer_ops(self):
        m = run(listing('v_mov_b32 v0, 0x00000f0f', 'v_bfe_u32 v1, v0, 4, 8', 'v_lshl_or_b32 v2, v0, 4, 1',
                        'v_cvt_f32_u32 v3, v1', 'v_cndmask_b32 v4, 7, v0, vcc', 'v_mbcnt_lo_u32_b32 v5, -1, 3',
                        's_endpgm'))
        self.assertEqual(m.v[1], 0xf0)
        self.assertEqual(m.v[2], 0xf0f1)
        self.assertEqual(fv(m, 3), 240.0)
        self.assertEqual(m.v[4], 7)
        self.assertEqual(m.v[5], 3)


class Control(unittest.TestCase):
    LOOP = ('s_mov_b32 s2, 0', 'v_mov_b32 v0, 0', 'v_add_f32 v0, 1.0, v0', 's_add_i32 s2, s2, 1',
            's_cmpk_eq_i32 s2, 0x0100', 's_cbranch_scc0 label_0008', 's_endpgm')

    def test_counted_loop(self):
        m = run(listing(*self.LOOP))
        self.assertEqual(fv(m, 0), 256.0)
        self.assertEqual(m.loops[0x8][:3], [1, 256, 256])

    def test_translator_cap_halves_the_loop(self):
        m = run(listing(*self.LOOP), loop_cap=128)
        self.assertEqual(fv(m, 0), 128.0)
        self.assertEqual(m.loops[0x8][3], 1)
        report = '\n'.join(gcn_emu.loop_report(run(listing(*self.LOOP)), 'Ps'))
        self.assertIn('PAST THE STAGE CAP', report)

    def test_cap_on_unconditional_back_edge_kills(self):
        L = listing('s_mov_b32 s2, 0', 's_add_i32 s2, s2, 1', 's_cmpk_eq_i32 s2, 0x0200', 's_cbranch_scc1 label_0014',
                    's_branch label_0004', 's_endpgm')
        self.assertEqual(run(L).s[2], 0x200)
        with self.assertRaises(gcn_emu.Killed):
            run(L, loop_cap=128)

    def test_exec_masking(self):
        m = run(listing('v_mov_b32 v1, 1.0', 'v_mov_b32 v2, 5', 'v_cmpx_lt_f32 exec, v1, 0', 'v_mov_b32 v2, 9',
                        's_cbranch_execz label_0014', 'v_mov_b32 v3, 1', 's_endpgm'))
        self.assertEqual(m.v[2], 5)
        self.assertNotIn(3, m.v)

    def test_saveexec_else(self):
        m = run(listing('v_mov_b32 v1, 1.0', 'v_cmp_gt_f32 vcc, v1, 0', 's_and_saveexec_b64 s[0:1], vcc',
                        'v_mov_b32 v2, 1', 's_andn2_b64 exec, s[0:1], exec', 'v_mov_b32 v2, 2',
                        's_mov_b64 exec, s[0:1]', 's_endpgm'))
        self.assertEqual(m.v[2], 1)
        self.assertEqual(m.spec['exec'], 1)


class Io(unittest.TestCase):
    def test_interp_and_compressed_export(self):
        L = listing('v_interp_p1_f32 v2, v0, attr0.x', 'v_interp_p2_f32 v2, v1, attr0.x',
                    'v_interp_p2_f32 v3, v1, attr0.y', 'v_cvt_pkrtz_f16_f32 v4, v2, v3',
                    'v_cvt_pkrtz_f16_f32 v5, 1.0, 0.5', 'exp mrt0, v4, v4, v5, v5 done compr vm', 's_endpgm')
        m = gcn_emu.Machine(L, attrs=gcn_emu.parse_attrs(None, (63, 127), (128, 256)), check_encoding=False)
        m.run()
        self.assertEqual(m.exports['mrt0'], [0.49609375, 0.498046875, 1.0, 0.5])

    def test_scalar_loads(self):
        L = listing('s_load_dwordx2 s[4:5], s[0:1], 0x000010', 's_buffer_load_dword s6, s[8:11], 0x000004',
                    's_endpgm')
        mem = {0x1000 + 0x10: 11, 0x1000 + 0x14: 12, 0x2000 + 4: 13}
        m = run(L, sgprs={'s0': 0x1000, 's1': 0, 's8': 0x2000, 's9': 0}, memory=mem)
        self.assertEqual((m.s[4], m.s[5], m.s[6]), (11, 12, 13))
        with self.assertRaises(gcn_emu.Unsupported):
            run(L, sgprs={'s0': 0x3000})

    def test_image_load_and_sample(self):
        img = np.arange(4 * 4 * 2, dtype=np.float64).reshape(4, 4, 2)
        L = listing('v_mov_b32 v0, 2', 'v_mov_b32 v1, 3', 'image_load v[2:3], v[0:1], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm',
                    'v_mov_b32 v4, 0.5', 'v_mov_b32 v5, 0.5', 'image_sample_lz v6, v[4:5], s[16:23], s[0:3] dmask:0x1 dim:SQ_RSRC_IMG_2D',
                    's_endpgm')
        m = run(L, images={16: img})
        self.assertEqual((fv(m, 2), fv(m, 3)), (img[3, 2, 0], img[3, 2, 1]))
        self.assertEqual(fv(m, 6), (img[1, 1, 0] + img[1, 2, 0] + img[2, 1, 0] + img[2, 2, 0]) / 4)


class Files(unittest.TestCase):
    def test_png_round_trip(self):
        a = (np.arange(5 * 7 * 3) % 256).astype(np.uint8).reshape(5, 7, 3)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.png')
            rflib.write_png(p, a)
            self.assertTrue((rflib.read_png(p) == a).all())

    def test_dump_scale_from_the_log(self):
        import dumpval
        with tempfile.TemporaryDirectory() as d:
            name = 'frame-7-00-after-0x1-4x2-f10'
            a = np.zeros((2, 4, 3), dtype=np.uint8)
            a[0, 1] = [255, 128, 0]
            rflib.write_png(os.path.join(d, name + '.png'), a)
            with open(os.path.join(d, 'run.log'), 'w') as f:
                f.write('\x1b[2mx\x1b[0m INFO texture dump: frame 7 step 00 after 0x1 mip 0 (title mip 0) of 1 4x2 f10 '
                        '(4x2 f10) scaled for display (value = 0 + cube of (byte/255) * 0.5): mean rgba [1.0, 1.0, 1.0, 255.0] '
                        f'max [255, 128, 0, 255] dark 50.0% file {name}.png\n')
            v = dumpval.Dump(os.path.join(d, name + '.png'))
            self.assertAlmostEqual(v.at(1, 0)[0], 0.5)
            self.assertAlmostEqual(v.at(1, 0)[1], 0.5 * (128 / 255) ** 3)
            np.save(os.path.join(d, name + '.npy'), np.full((2, 4, 4), 0.25, dtype=np.float32))
            self.assertEqual(list(dumpval.Dump(os.path.join(d, name + '.png')).at(3, 1)), [0.25] * 4)

    def test_listing_order_and_chain(self):
        import listing as lst
        text = '\n'.join([
            '1 list 0x7ff0 SUBMIT queue kind Some(0) held false lists ["0xa"] (x)',
            '2 list 0xa dispatch 1x1x1 [compute 1111111111111111] | 1111111111111111: tables ["1111111111111111 Uav s0+0: uav texture 4x4 f10 flags 0x5 of 0x7f01"]',
            '3 list 0xb draw 3x1 [vertex 2222222222222222, pixel 3333333333333333] targets ["0x7f02 4x4 f10 mem=0x1000+0x100"] depth None state [] | 3333333333333333: tables ["3333333333333333 Srv s0+8: 4x4 f10 flags 0x5 of 0x7f01"]',
            '4 list 0xa dispatch 1x1x1 [compute 4444444444444444] | 4444444444444444: tables ["4444444444444444 Srv s0+0: placed uav=false dim 3 4x4 f10 layout 0x0 at 0x1040"]',
            '5 list 0x7ff0 SUBMIT queue kind Some(0) held false lists ["0xb", "0xa"] (x)',
        ])
        with tempfile.NamedTemporaryFile('w', suffix='-ops.txt', delete=False) as f:
            f.write(text)
        try:
            fr = lst.Frame(f.name)
            # Op 2 is list 0xa's recording submitted at line 1? No: it comes
            # after it, so it belongs to the submission at line 5.
            self.assertEqual([o.n for o in fr.order], [3, 2, 4])
            fr.order.sort(key=lambda o: {3: 1, 2: 0, 4: 2}[o.n])
            fr.pos = {id(o): i for i, o in enumerate(fr.order)}
            writers = lst.last_writers(fr, fr.order[2])
            self.assertEqual([w.n for _, w in writers], [3])     # by title memory (mem= covers 0x1040)
            writers = lst.last_writers(fr, fr.order[1])
            self.assertEqual([w.n for _, w in writers], [2])     # by object
        finally:
            os.unlink(f.name)


ENVBRDF = os.path.join(rflib.CACHE, 'disasm', 'a467d848ace5810d.txt')


@unittest.skipUnless(os.path.exists(ENVBRDF), 'PS_IntegrateEnvBRDF listing not cached (tools/disasm.sh a467d848ace5810d)')
class IntegrateEnvBrdf(unittest.TestCase):
    """The 2026-12-02 bounce-light cause: three loops of 256, 256 and 512
    trips, cut at the pixel cap of 128, halve the DFG table."""

    def pixel(self, cap):
        L = gcn_emu.Listing(ENVBRDF)
        m = gcn_emu.Machine(L, attrs=gcn_emu.parse_attrs(None, (255, 0), (256, 256)), loop_cap=cap)
        m.run()
        return m

    def test_whole_and_capped(self):
        whole = self.pixel(None)
        self.assertAlmostEqual(whole.exports['mrt0'][1], 1.0, delta=0.002)   # smooth, head-on: scale + bias ~ 1
        self.assertGreater(whole.exports['mrt0'][2], 0.9)                       # the diffuse term
        self.assertEqual(sorted(e[1] for e in whole.loops.values()), [256, 256, 512])
        capped = self.pixel(128)
        self.assertAlmostEqual(capped.exports['mrt0'][1], 0.5, delta=0.002)   # what the run drew (lut112, eb114)
        self.assertAlmostEqual(capped.exports['mrt0'][2], 0.5, delta=0.01)


if __name__ == '__main__':
    unittest.main()
