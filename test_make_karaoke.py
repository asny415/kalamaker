#!/usr/bin/env python3
"""
Unit tests for make_karaoke.py — ASS subtitle generation.

Run:  python3 test_make_karaoke.py
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Add parent dir so we can import make_karaoke
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_karaoke import (
    _ts,
    _kf,
    _kf_vertical,
    _normalize_layout,
    _estimate_text_width,
    _scale_font,
    _scale_font_vertical,
    generate_ass,
)


# ═══════════════════════════════════════════════════════════
#  Sample data
# ═══════════════════════════════════════════════════════════

SECTION_1_LINE_1 = [(0.5, '今'), (0.7, '夜'), (0.9, '星'), (1.1, '光')]
SECTION_1_LINE_2 = [(1.5, '灿'), (1.7, '烂')]
SECTION_2_LINE_1 = [(5.0, '明'), (5.3, '天'), (5.6, '会'), (5.9, '更'), (6.2, '好')]
SECTION_2_LINE_2 = [(6.8, '我'), (7.0, '们'), (7.2, '一'), (7.4, '起'), (7.6, '唱')]
LONG_LINE = [(0.5, '一'), (0.7, '二'), (0.9, '三'), (1.1, '四'), (1.3, '五'),
             (1.5, '六'), (1.7, '七'), (1.9, '八'), (2.1, '九'), (2.3, '十'),
             (2.5, '十'), (2.7, '一'), (2.9, '十'), (3.1, '二'), (3.3, '十'),
             (3.5, '三'), (3.7, '十'), (3.9, '四'), (4.1, '十'), (4.3, '五')]

TWO_SECTIONS = [
    [SECTION_1_LINE_1, SECTION_1_LINE_2],
    [SECTION_2_LINE_1, SECTION_2_LINE_2],
]


def _parse_dialogues(ass_path: str) -> list[dict]:
    """Parse ASS file into list of dialogue dicts."""
    dialogues = []
    with open(ass_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('Dialogue:'):
                continue
            parts = line.split(',', 9)
            dialogues.append({
                'layer': int(parts[0].split(':')[1].strip()),
                'start': parts[1],
                'end':   parts[2],
                'style': parts[3],
                'text':  parts[9],
            })
    return dialogues


def _parse_styles(ass_path: str) -> dict[str, dict]:
    """Parse ASS file → {StyleName: {prop: value, ...}}."""
    styles = {}
    in_styles = False
    prop_names = []
    with open(ass_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('[V4+ Styles]'):
                in_styles = True
                continue
            if in_styles and line.startswith('Format:'):
                # Split off the initial "Name" — it is handled separately below
                raw = [p.strip() for p in line.split(':', 1)[1].split(',')]
                prop_names = raw[1:]   # skip "Name"
                continue
            if in_styles and line.startswith('Style:'):
                rest = line.split(':', 1)[1]
                parts = [p.strip() for p in rest.split(',')]
                name = parts[0]
                vals = parts[1:]
                styles[name] = dict(zip(prop_names, vals))
                continue
            if in_styles and line.startswith('['):
                break
    return styles


def _render_frame_and_probe(ass_path: str, duration: float, w: int = 640, h: int = 360):
    """Render a single PNG frame at t=0.01s and probe its dimensions/format."""
    import shutil
    tmp = tempfile.mkdtemp(prefix='kalaok_test_')
    try:
        bg = os.path.join(tmp, 'bg.mp4')
        subprocess.run([
            'ffmpeg', '-y', '-f', 'lavfi', '-i',
            f'color=c=0x080820:s={w}x{h}:d={duration}:r=24',
            '-c:v', 'libx264', '-preset', 'ultrafast',
            '-crf', '23', '-pix_fmt', 'yuv420p', bg,
        ], check=True, capture_output=True)

        png = os.path.join(tmp, 'frame.png')
        subprocess.run([
            'ffmpeg', '-y', '-i', bg, '-vf', f'ass={ass_path}',
            '-vframes', '1', png,
        ], check=True, capture_output=True)

        result = subprocess.run([
            'ffprobe', '-v', 'error', '-show_entries',
            'stream=width,height,pix_fmt', '-of', 'default=noprint_wrappers=1',
            png,
        ], capture_output=True, text=True)
        return result.stdout.strip(), png
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ═══════════════════════════════════════════════════════════
#  Tests
# ═══════════════════════════════════════════════════════════

class TestNormalizeLayout(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(_normalize_layout('horizontal'), 'horizontal')
        self.assertEqual(_normalize_layout('alternating'), 'horizontal')
        self.assertEqual(_normalize_layout('bottom'), 'horizontal')
        self.assertEqual(_normalize_layout('vertical'), 'vertical-right')
        self.assertEqual(_normalize_layout('vertical-right'), 'vertical-right')
        self.assertEqual(_normalize_layout('vertical-left'), 'vertical-left')
        self.assertEqual(_normalize_layout('bogus'), 'horizontal')


class TestTimestamp(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(_ts(0.0), '0:00:00.00')

    def test_seconds(self):
        self.assertEqual(_ts(5.0), '0:00:05.00')

    def test_minutes(self):
        self.assertEqual(_ts(65.5), '0:01:05.50')

    def test_hours(self):
        self.assertEqual(_ts(3661.75), '1:01:01.75')

    def test_negative_clamped(self):
        self.assertEqual(_ts(-1.0), '0:00:00.00')


class TestEstimateTextWidth(unittest.TestCase):
    def test_cjk(self):
        self.assertAlmostEqual(_estimate_text_width('你好吗', 100), 210, delta=1)

    def test_ascii(self):
        self.assertAlmostEqual(_estimate_text_width('ABC', 100), 105, delta=1)

    def test_mixed(self):
        self.assertAlmostEqual(_estimate_text_width('A你B', 100), 140, delta=1)

    def test_empty(self):
        self.assertEqual(_estimate_text_width('', 100), 0)


class TestScaleFont(unittest.TestCase):
    def test_fits_no_scale(self):
        self.assertEqual(_scale_font('一二三四五六七八九十', 100, 700), 100)

    def test_needs_scale(self):
        # 15 CJK at 100 * 0.70 = 1050 > 500 → scale
        # needed = int(100*500/1050) = 47, min=55, max_fit=int(500/(15*0.70))=47
        # min(max(47,55),47) = 47
        self.assertEqual(_scale_font('一' * 15, 100, 500), 47)

    def test_min_scale_clamped_by_hard_cap(self):
        # 30 CJK at 100 * 0.64 = 1920 > 600 → scale
        # needed = int(100*600/1920) = 31, min=55 → 55
        # max_fit = int(600/(30*0.64)) = 31, min(55,31) = 31
        result = _scale_font('一' * 30, 100, 600, min_scale=0.55)
        self.assertLessEqual(result * 30 * 0.64, 600)

    def test_never_below_14(self):
        self.assertGreaterEqual(_scale_font('一' * 100, 100, 500), 14)


class TestScaleFontVertical(unittest.TestCase):
    def test_fits_no_scale(self):
        # 5 chars at 100 → 5*100*1.45=725, avail=800 → no scale
        self.assertEqual(_scale_font_vertical('一二三四五', 100, 800), 100)

    def test_needs_scale(self):
        # 10 chars at 100 → 10*100*1.45=1450, avail=800 → 55
        result = _scale_font_vertical('一' * 10, 100, 800)
        self.assertLess(result, 100)
        self.assertGreaterEqual(result, 55)

    def test_min_scale(self):
        # est = 20*100*0.95+10 = 1910 > 800 → scale
        # needed = int(100*800/1910) = 41, min=55 → 55
        # max_fit = int((800-10-18)/(20*0.95)) = int(772/19) = 40
        # min(55, 40) = 40
        result = _scale_font_vertical('一' * 20, 100, 800, min_scale=0.55)
        self.assertEqual(result, 40)

    def test_hard_cap_prevents_overflow(self):
        result = _scale_font_vertical('一' * 20, 100, 800, min_scale=0.9)
        self.assertLessEqual(20 * result * 0.95 + 10, 800 - 18 + 1)


class TestKf(unittest.TestCase):
    def test_single_char(self):
        line = [(0.5, 'A')]
        result = _kf(line)
        self.assertIn('A', result)
        self.assertIn('\\kf35', result)  # prev=0.35s → 35cs

    def test_two_chars(self):
        line = [(0.5, 'A'), (0.7, 'B')]
        result = _kf(line)
        self.assertIn('{\\kf20}A', result)
        self.assertIn('{\\kf20}B', result)

    def test_min_duration_14cs(self):
        line = [(0.5, 'A'), (0.5001, 'B')]
        result = _kf(line)
        # gap = 0.0001s → 0.01cs, clamped to 14
        self.assertIn('\\kf14', result)


class TestKfVertical(unittest.TestCase):
    def test_two_chars(self):
        line = [(0.5, 'A'), (0.7, 'B')]
        result = _kf_vertical(line)
        self.assertIn('\\kf', result)
        self.assertIn('\\N', result)

    def test_no_trailing_newline(self):
        line = [(0.5, 'A'), (0.7, 'B'), (0.9, 'C')]
        result = _kf_vertical(line)
        # Should have 2 \N separators for 3 chars, no trailing \N
        self.assertEqual(result.count('\\N'), 2)
        self.assertFalse(result.endswith('\\N'))


# ═══════════════════════════════════════════════════════════
#  ASS generation tests
# ═══════════════════════════════════════════════════════════

class TestAssHorizontal(unittest.TestCase):
    """Validates left/right alternating layout with UPPER/LOWER y-separation."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        cls.ass_path = os.path.join(cls.tmp, 'horizontal.ass')
        generate_ass(TWO_SECTIONS, 10.0, cls.ass_path,
                     title='Test', artist='Tester', font_size=72,
                     resolution=(1920, 1080), layout='horizontal')
        cls.styles = _parse_styles(cls.ass_path)
        cls.dialogues = _parse_dialogues(cls.ass_path)

    def test_styles_exist(self):
        self.assertIn('H_Left', self.styles)
        self.assertIn('H_Right', self.styles)

    def test_left_upper_right_lower(self):
        """H_Left must have LARGER MarginV than H_Right (left = upper, right = lower)."""
        mv_l = int(self.styles['H_Left']['MarginV'])
        mv_r = int(self.styles['H_Right']['MarginV'])
        self.assertGreater(mv_l, mv_r,
                           f"H_Left should be ABOVE H_Right: mv_l={mv_l} <= mv_r={mv_r}")

    def test_y_separation_matches_formula(self):
        glyph_h = int(72 * 0.70)
        gap_vis = max(10, int(glyph_h * 0.30))
        mv_l = int(self.styles['H_Left']['MarginV'])
        mv_r = int(self.styles['H_Right']['MarginV'])
        self.assertEqual(mv_l - mv_r, glyph_h + gap_vis)

    def test_alignment_left_and_right(self):
        self.assertEqual(self.styles['H_Left']['Alignment'], '1')
        self.assertEqual(self.styles['H_Right']['Alignment'], '3')

    def test_karaoke_has_kf(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertIn('\\kf', d['text'])

    def test_preview_has_no_kf(self):
        for d in self.dialogues:
            if d['layer'] == 2:
                self.assertNotIn('\\kf', d['text'])

    def test_slot_stable_preview_to_karaoke(self):
        """Line 0 preview of L1 uses H_Right; L1 karaoke uses H_Right → same slot."""
        prev = [d for d in self.dialogues
                if d['layer'] == 2 and d['start'] == '0:00:00.50']
        self.assertTrue(prev)
        kara = [d for d in self.dialogues
                if d['layer'] == 1 and d['start'] == '0:00:01.50']
        self.assertTrue(kara)
        self.assertEqual(prev[0]['style'], kara[0]['style'])

    def test_countdown_exists(self):
        cd = [d for d in self.dialogues if d['style'] == 'Countdown']
        self.assertGreaterEqual(len(cd), 1)

    def test_ass_syntax_valid(self):
        _render_frame_and_probe(self.ass_path, 10.0, 640, 360)

    def test_countdown_spacing_matches_cd_font(self):
        """Gap from countdown bottom to H_Left top = cd_gap (based on 80% font)."""
        from make_karaoke import _HORZ_GLYPH_RATIO
        mv_l = int(self.styles['H_Left']['MarginV'])
        mv_c = int(self.styles['Countdown']['MarginV'])
        glyph_h = int(72 * _HORZ_GLYPH_RATIO)
        cd_glyph_h = int(int(72 * 0.80) * _HORZ_GLYPH_RATIO)
        cd_gap = max(8, int(cd_glyph_h * 0.30))
        # cd_mv = mv_upper + glyph_h + cd_gap
        expected = mv_l + glyph_h + cd_gap
        self.assertEqual(mv_c, expected,
            f"Countdown MarginV={mv_c}, expected {expected} "
            f"(mv_l={mv_l}+gh={glyph_h}-cd_gap={cd_gap})")

    def test_bbox_two_lines_no_vertical_overlap(self):
        """Rendered left line and right line must NOT have overlapping y-ranges."""
        l1 = '他的身边带着一位刚刚完婚的新娘'
        l2 = '而一个西装革履的男子也站在她的身旁'
        sec = [[[(0.5 + i*0.2, c) for i, c in enumerate(l1)],
                [(3.5 + i*0.2, c) for i, c in enumerate(l2)]]]
        p = os.path.join(self.tmp, 'no_overlap.ass')
        generate_ass(sec, 8.0, p, title='', artist='', font_size=108,
                     resolution=(1920, 1080), layout='horizontal')
        blocks = _render_and_find_text_blocks(p, 0.6)
        self.assertGreaterEqual(len(blocks), 2,
                                f"Expected >=2 text blocks, got {len(blocks)}")
        # Blocks should have non-overlapping y-ranges (sorted top→bottom)
        blocks.sort(key=lambda b: b[2])  # sort by y0
        for i in range(len(blocks) - 1):
            y1_upper = blocks[i][3]
            y0_lower = blocks[i + 1][2]
            overlap = y1_upper - y0_lower
            self.assertLessEqual(overlap, 3,
                f"Blocks {i} and {i+1} vertically overlap by {overlap}px\n"
                f"  Block {i}: y=[{blocks[i][2]}, {blocks[i][3]}]\n"
                f"  Block {i+1}: y=[{blocks[i+1][2]}, {blocks[i+1][3]}]")

    def test_bbox_gap_matches_formula(self):
        """The y-gap between the two rendered lines must match glyph_h + gap_vis."""
        from make_karaoke import _HORZ_GLYPH_RATIO
        l1 = '他的身边带着一位刚刚完婚的新娘'
        l2 = '而一个西装革履的男子也站在她的身旁'
        sec = [[[(0.5 + i*0.2, c) for i, c in enumerate(l1)],
                [(3.5 + i*0.2, c) for i, c in enumerate(l2)]]]
        p = os.path.join(self.tmp, 'gap.ass')
        generate_ass(sec, 8.0, p, title='', artist='', font_size=108,
                     resolution=(1920, 1080), layout='horizontal')
        blocks = _render_and_find_text_blocks(p, 0.6)
        self.assertGreaterEqual(len(blocks), 2)
        blocks.sort(key=lambda b: b[2])
        upper_bot = blocks[0][3]
        lower_top = blocks[1][2]
        measured_gap = lower_top - upper_bot - 1
        glyph_h = int(108 * _HORZ_GLYPH_RATIO)
        expected_gap = max(10, int(glyph_h * 0.30))
        self.assertAlmostEqual(measured_gap, expected_gap, delta=8,
            msg=f"Measured gap {measured_gap}px, expected ~{expected_gap}px (glyph_h={glyph_h})")

    def test_bbox_left_right_edge_margins(self):
        """Left line starts near left margin, right line ends near right margin."""
        l1 = '短句'
        l2 = '也短'
        sec = [[[(0.5, c) for c in l1], [(1.5, c) for c in l2]]]
        p = os.path.join(self.tmp, 'margin.ass')
        generate_ass(sec, 3.0, p, title='', artist='', font_size=108,
                     resolution=(1920, 1080), layout='horizontal')
        blocks = _render_and_find_text_blocks(p, 0.6)
        self.assertGreaterEqual(len(blocks), 2)
        blocks.sort(key=lambda b: b[2])
        # Upper block = left-aligned (H_Left), should start near x=153
        # Lower block = right-aligned (H_Right), should end near x=1767
        left_x0 = blocks[0][0]
        right_x1 = blocks[1][1]
        expected_left = 153
        expected_right = 1920 - 1 - 153  # 1766
        self.assertAlmostEqual(left_x0, expected_left, delta=6,
            msg=f"Left bbox x0={left_x0}, expected ~{expected_left}")
        self.assertAlmostEqual(right_x1, expected_right, delta=6,
            msg=f"Right bbox x1={right_x1}, expected ~{expected_right}")

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)


def _render_and_find_text_blocks(ass_path: str, seek_sec: float = 0.6):
    """Render ASS at a given timestamp and return list of text blocks.
    
    Each block: (x0, x1, y0, y1) in pixel coords.
    """
    import subprocess, os, tempfile
    import numpy as np
    from PIL import Image

    tmp = tempfile.mkdtemp(prefix='bbox_test_')
    try:
        png = os.path.join(tmp, 'frame.png')
        subprocess.run([
            'ffmpeg', '-y', '-f', 'lavfi', '-i',
            'color=c=0x000000:s=1920x1080:d=10:r=24',
            '-ss', str(seek_sec), '-vf', f'ass={ass_path}',
            '-vframes', '1', png,
        ], check=True, capture_output=True)

        img = Image.open(png)
        arr = np.array(img)
        lum = (0.299 * arr[:, :, 0].astype(float) +
               0.587 * arr[:, :, 1].astype(float) +
               0.114 * arr[:, :, 2].astype(float))
        rows = np.where(lum.max(axis=1) > 64)[0]
        if len(rows) == 0:
            return []
        # Find contiguous y-blocks
        blocks = []
        start = rows[0]
        for i in range(1, len(rows)):
            if rows[i] - rows[i - 1] > 4:
                blocks.append((start, rows[i - 1]))
                start = rows[i]
        blocks.append((start, rows[-1]))
        # For each y-block, find x-range
        result = []
        for y0, y1 in blocks:
            cols = np.where(lum[y0:y1 + 1, :].max(axis=0) > 64)[0]
            if len(cols) > 0:
                result.append((int(cols[0]), int(cols[-1]), int(y0), int(y1)))
        return result
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


class TestAssVerticalRight(unittest.TestCase):
    """Validates vertical-right alternating-column layout with \\pos positioning."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        cls.ass_path = os.path.join(cls.tmp, 'vertical_right.ass')
        generate_ass(TWO_SECTIONS, 10.0, cls.ass_path,
                     title='Test', artist='Tester', font_size=72,
                     resolution=(1920, 1080), layout='vertical-right')
        cls.styles = _parse_styles(cls.ass_path)
        cls.dialogues = _parse_dialogues(cls.ass_path)

    def test_styles_exist(self):
        for s in ['Col_K', 'Col_P', 'Col_CD']:
            self.assertIn(s, self.styles, f"Missing style: {s}")

    def test_no_old_styles(self):
        for s in ['Col_Near', 'Col_Far', 'VCountdown', 'Vert_K', 'Vert_P', 'Vert_N', 'Col_Top', 'Col_Bot']:
            self.assertNotIn(s, self.styles, f"Old style leaked: {s}")

    def test_anchor_is_top_right(self):
        self.assertEqual(self.styles['Col_K']['Alignment'], '9')

    def test_styles_have_zero_margins(self):
        self.assertEqual(self.styles['Col_K']['MarginL'], '0')
        self.assertEqual(self.styles['Col_K']['MarginR'], '0')
        self.assertEqual(self.styles['Col_K']['MarginV'], '0')

    def test_anchor_is_top_right(self):
        self.assertEqual(self.styles['Col_Top']['Alignment'], '9')

    def test_col_bot_bottom_right(self):
        self.assertEqual(self.styles['Col_Bot']['Alignment'], '3')

    def test_every_dialogue_has_pos_tag(self):
        for d in self.dialogues:
            if d['style'] in ('Col_K', 'Col_P', 'Col_CD'):
                self.assertIn('\\pos(', d['text'],
                              f"Missing \\pos in {d['style']}: {d['text'][:80]}")

    def test_vertical_text_uses_backslash_N(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertIn('\\N', d['text'])

    def test_vertical_karaoke_uses_backslash_kf(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertIn('\\kf', d['text'])

    def test_preview_stays_in_same_column_when_promoted(self):
        """The \\pos x-coordinate for preview and subsequent karaoke must match."""
        prev = [d for d in self.dialogues
                if d['layer'] == 2 and d['start'] == '0:00:00.50']
        self.assertTrue(prev)
        kara = [d for d in self.dialogues
                if d['layer'] == 1 and d['start'] == '0:00:01.50']
        self.assertTrue(kara)
        # Extract x coordinates from \\pos tags
        prev_x = re.search(r'\\pos\((\d+),', prev[0]['text'])
        kara_x = re.search(r'\\pos\((\d+),', kara[0]['text'])
        self.assertIsNotNone(prev_x)
        self.assertIsNotNone(kara_x)
        self.assertEqual(prev_x.group(1), kara_x.group(1),
                         f"Column x changed: {prev_x.group(1)} → {kara_x.group(1)}")

    def test_column_spacing_relative_to_font(self):
        """Gap between near and far columns ≈ vsize * 0.5"""
        # Get first karaoke line's pos and font info
        k = [d for d in self.dialogues if d['layer'] == 1]
        self.assertTrue(k)
        # Extract \fs tag and x position
        fs_m = re.search(r'\\fs(\d+)', k[0]['text'])
        pos_m = re.search(r'\\pos\((\d+),', k[0]['text'])
        if fs_m and pos_m:
            fs_val = int(fs_m.group(1))
            # Second karaoke line (odd) should use far column
            k2 = [d for d in self.dialogues
                  if d['layer'] == 1 and d['start'] == '0:00:01.50']
            if k2:
                pos2_m = re.search(r'\\pos\((\d+),', k2[0]['text'])
                if pos2_m:
                    fs2_m = re.search(r'\\fs(\d+)', k2[0]['text'])
                    fs2_val = int(fs2_m.group(1)) if fs2_m else 72
                    gap = abs(int(pos_m.group(1)) - int(pos2_m.group(1)))
                    # gap ≈ max(vsize) + vsize * 0.5 ≈ vsize * 1.5
                    expected = max(fs_val, fs2_val) + max(2, int(max(fs_val, fs2_val) * 0.5))
                    self.assertAlmostEqual(gap, expected, delta=5,
                        msg=f"Column gap {gap}px, expected ~{expected}px (fs={max(fs_val, fs2_val)})")

    def test_font_scale_for_tall_columns(self):
        tall_section = [[[(0.5 + i*0.2, '字') for i in range(15)], [(3.5, '短')]]]
        p = os.path.join(self.tmp, 'tall_v.ass')
        generate_ass(tall_section, 5.0, p,
                     title='', artist='', font_size=72,
                     resolution=(1920, 1080), layout='vertical-right')
        k_lines = [d for d in _parse_dialogues(p) if d['layer'] == 1]
        self.assertGreaterEqual(len(k_lines), 1)
        self.assertIn('\\fs', k_lines[0]['text'])

    def test_scaled_font_never_overflows(self):
        """Even with min_scale, the hard cap must prevent overflow."""
        p = os.path.join(self.tmp, 'no_overflow_v.ass')
        long_sec = [[[(0.5 + i*0.2, '字') for i in range(20)], [(5.0, '短')]]]
        generate_ass(long_sec, 7.0, p,
                     title='', artist='', font_size=72,
                     resolution=(1920, 1080), layout='vertical-right')
        k = [d for d in _parse_dialogues(p) if d['layer'] == 1]
        self.assertTrue(k)
        fs_m = re.search(r'\\fs(\d+)', k[0]['text'])
        self.assertIsNotNone(fs_m)
        fs_val = int(fs_m.group(1))
        col_h = 20 * fs_val * 0.95 + 10
        # avail = py - top_margin - bot_margin = 1080-86-14=980 for even lines
        self.assertLessEqual(col_h, 980 + 2)
        self.assertLessEqual(col_h, 964 + 2,
            f"Font {fs_val} → column height {col_h:.0f}px > 964px (overflow!)")

    def test_ass_syntax_valid(self):
        _render_frame_and_probe(self.ass_path, 10.0, 640, 360)

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)


class TestAssVerticalLeft(unittest.TestCase):
    """Validates vertical-left alternating-column layout with \\pos positioning."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        cls.ass_path = os.path.join(cls.tmp, 'vertical_left.ass')
        generate_ass(TWO_SECTIONS, 10.0, cls.ass_path,
                     title='Test', artist='Tester', font_size=72,
                     resolution=(1920, 1080), layout='vertical-left')
        cls.styles = _parse_styles(cls.ass_path)
        cls.dialogues = _parse_dialogues(cls.ass_path)

    def test_anchor_is_top_left(self):
        self.assertEqual(self.styles['Col_K']['Alignment'], '7')

    def test_every_dialogue_has_pos_tag(self):
        for d in self.dialogues:
            if d['style'] in ('Col_K', 'Col_P', 'Col_CD'):
                self.assertIn('\\pos(', d['text'])

    def test_near_and_far_positions_different(self):
        """Near and far columns must have different x coordinates."""
        k_lines = [d for d in self.dialogues if d['layer'] == 1]
        self.assertGreaterEqual(len(k_lines), 2)
        x1 = re.search(r'\\pos\((\d+),', k_lines[0]['text']).group(1)
        x2 = re.search(r'\\pos\((\d+),', k_lines[1]['text']).group(1)
        self.assertNotEqual(x1, x2, "Near and far columns share same x position")

    def test_preview_stays_in_same_column_when_promoted(self):
        prev = [d for d in self.dialogues
                if d['layer'] == 2 and d['start'] == '0:00:00.50']
        self.assertTrue(prev)
        kara = [d for d in self.dialogues
                if d['layer'] == 1 and d['start'] == '0:00:01.50']
        self.assertTrue(kara)
        prev_x = re.search(r'\\pos\((\d+),', prev[0]['text'])
        kara_x = re.search(r'\\pos\((\d+),', kara[0]['text'])
        self.assertIsNotNone(prev_x)
        self.assertIsNotNone(kara_x)
        self.assertEqual(prev_x.group(1), kara_x.group(1),
                         f"Column x changed: {prev_x.group(1)} → {kara_x.group(1)}")

    def test_ass_syntax_valid(self):
        _render_frame_and_probe(self.ass_path, 10.0, 640, 360)


class TestAssResolutions(unittest.TestCase):
    """Test that unusual resolutions don't break anything."""

    def test_720p(self):
        tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        try:
            p = os.path.join(tmp, '720p.ass')
            generate_ass(TWO_SECTIONS, 10.0, p,
                         title='', artist='', font_size=54,
                         resolution=(1280, 720), layout='horizontal')
            styles = _parse_styles(p)
            self.assertIn('H_Left', styles)
            _render_frame_and_probe(p, 10.0, 1280, 720)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_4k(self):
        tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        try:
            p = os.path.join(tmp, '4k.ass')
            generate_ass(TWO_SECTIONS, 10.0, p,
                         title='', artist='', font_size=160,
                         resolution=(3840, 2160), layout='horizontal')
            styles = _parse_styles(p)
            self.assertIn('H_Left', styles)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


class TestAssSectionBoundaries(unittest.TestCase):
    """Countdown + preview behavior between sections."""

    def test_countdown_between_sections(self):
        tmp = tempfile.mkdtemp(prefix='kalaok_test_')
        try:
            p = os.path.join(tmp, 'sections.ass')
            generate_ass(TWO_SECTIONS, 10.0, p,
                         title='', artist='', font_size=72,
                         layout='horizontal')
            dialogues = _parse_dialogues(p)

            # Between section 1 end and section 2 start, there should be
            # a countdown and a preview of the section-2 first line
            cd = [d for d in dialogues if d['style'] == 'Countdown']
            self.assertGreaterEqual(len(cd), 1)

            # Countdown should end at or before the first karaoke line of section 2
            sec2_karaoke = [d for d in dialogues
                            if d['layer'] == 1 and d['start'] == '0:00:05.00']
            if sec2_karaoke and cd:
                self.assertLessEqual(cd[0]['end'], sec2_karaoke[0]['start'])
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    print("=" * 60)
    print("  make_karaoke.py  Unit Tests")
    print("=" * 60)
    unittest.main(verbosity=2)
