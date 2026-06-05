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
        # 3 CJK chars at font_size=100 → 300
        self.assertAlmostEqual(_estimate_text_width('你好吗', 100), 300, delta=1)

    def test_ascii(self):
        # "ABC" = 3 ASCII chars → 100 * 0.5 * 3 = 150
        self.assertAlmostEqual(_estimate_text_width('ABC', 100), 150, delta=1)

    def test_mixed(self):
        # "A你B" = 2 ASCII + 1 CJK → 50 + 100 + 50 = 200
        self.assertAlmostEqual(_estimate_text_width('A你B', 100), 200, delta=1)

    def test_empty(self):
        self.assertEqual(_estimate_text_width('', 100), 0)


class TestScaleFont(unittest.TestCase):
    def test_fits_no_scale(self):
        # 10 CJK at 100 = 1000px, avail=1200 → no scale
        self.assertEqual(_scale_font('一二三四五六七八九十', 100, 1200), 100)

    def test_needs_scale(self):
        # 15 CJK at 100 = 1500px, avail=1000 → scale to int(100*1000/1500)=66
        self.assertEqual(_scale_font('一' * 15, 100, 1000), 66)

    def test_min_scale(self):
        # min_scale=0.55 would push font to 55, but hard cap (1000/30=33) overrides
        self.assertEqual(_scale_font('一' * 30, 100, 1000, min_scale=0.55), 33)

    def test_hard_cap_prevents_overflow(self):
        # Even with min_scale=1.0, overflow is never allowed
        result = _scale_font('一' * 30, 100, 1000, min_scale=0.9)
        self.assertLessEqual(result * 30, 1000)  # width estimate must fit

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
        # est = 20*100*0.95+8 = 1908 > 800 → scale
        # needed = int(100*800/1908) = 41, min=55 → 55
        # max_fit = int((800-8-12)/(20*0.95)) = int(780/19) = 41
        result = _scale_font_vertical('一' * 20, 100, 800, min_scale=0.55)
        self.assertEqual(result, 41)

    def test_hard_cap_prevents_overflow(self):
        result = _scale_font_vertical('一' * 20, 100, 800, min_scale=0.9)
        # 20 * result * 0.95 + 8 must not exceed 800
        self.assertLessEqual(20 * result * 0.95 + 8, 800 - 12 + 1)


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
        # Uses \k (smooth sweep) for vertical
        self.assertIn('\\k', result)
        self.assertNotIn('\\kf', result)
        # Must have \N between chars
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
    """Validates the bottom-stack alternating-slot horizontal layout."""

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
        for s in ['Slot_A', 'Slot_B', 'Countdown', 'Title']:
            self.assertIn(s, self.styles, f"Missing style: {s}")

    def test_no_leftover_old_styles(self):
        for s in ['Horz_K', 'Horz_P', 'Even_K', 'Even_P']:
            self.assertNotIn(s, self.styles, f"Old style leaked: {s}")

    def test_slots_are_bottom_centered(self):
        self.assertEqual(self.styles['Slot_A']['Alignment'], '2')
        self.assertEqual(self.styles['Slot_B']['Alignment'], '2')

    def test_slot_a_above_slot_b(self):
        mv_a = int(self.styles['Slot_A']['MarginV'])
        mv_b = int(self.styles['Slot_B']['MarginV'])
        self.assertGreater(mv_a, mv_b,
                           f"Slot_A should be above Slot_B: {mv_a} <= {mv_b}")

    def test_tight_gap_between_slots(self):
        mv_a = int(self.styles['Slot_A']['MarginV'])
        mv_b = int(self.styles['Slot_B']['MarginV'])
        gap = mv_a - mv_b - 72  # subtract font size
        self.assertLess(gap, 60, f"Gap too large: {gap}px (font=72)")

    def test_karaoke_has_kf_tags(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertIn('\\kf', d['text'],
                              f"Karaoke line missing \\kf: {d['text'][:60]}")

    def test_preview_has_no_kf_tags(self):
        for d in self.dialogues:
            if d['layer'] == 2:
                self.assertNotIn('\\kf', d['text'])

    def test_countdown_between_sections(self):
        cd = [d for d in self.dialogues if d['style'] == 'Countdown']
        self.assertGreaterEqual(len(cd), 1, "Countdown missing")

    def test_title_in_header(self):
        titles = [d for d in self.dialogues if d['style'] == 'Title']
        self.assertGreaterEqual(len(titles), 1)
        self.assertIn('Test', titles[0]['text'])

    def test_ass_syntax_valid(self):
        _render_frame_and_probe(self.ass_path, 10.0, 640, 360)

    def test_font_scale_for_long_lines(self):
        giant_line = [(0.5 + i*0.2, '字') for i in range(30)]
        long_sections = [[giant_line, [(6.5, '短')]]]
        p = os.path.join(self.tmp, 'giant_h.ass')
        generate_ass(long_sections, 8.0, p,
                     title='', artist='', font_size=72,
                     resolution=(1920, 1080), layout='horizontal')
        k_lines = [d for d in _parse_dialogues(p) if d['layer'] == 1]
        self.assertGreaterEqual(len(k_lines), 1)
        self.assertIn('\\fs', k_lines[0]['text'],
                      f"Giant line should have font scale: {k_lines[0]['text'][:80]}")

    # ── NEW: position stability ──
    def test_preview_stays_in_same_slot_when_promoted_to_karaoke(self):
        """When a preview line becomes the karaoke line, its style (position) must not change."""
        # Line 0 (even) preview of line 1 uses Slot_B; line 1 karaoke must also be Slot_B
        prev_dialogue = [d for d in self.dialogues
                         if d['layer'] == 2 and d['start'] == '0:00:00.50']
        self.assertTrue(prev_dialogue, "Expected preview for line 1 at 0:00:00.50")
        preview_slot = prev_dialogue[0]['style']
        karaoke_dialogue = [d for d in self.dialogues
                            if d['layer'] == 1 and d['start'] == '0:00:01.50']
        self.assertTrue(karaoke_dialogue, "Expected line 1 karaoke at 0:00:01.50")
        karaoke_slot = karaoke_dialogue[0]['style']
        self.assertEqual(preview_slot, karaoke_slot,
                         f"Preview at {preview_slot} → karaoke at {karaoke_slot} — slot changed!")

    # ── NEW: line spacing ──
    def test_line_spacing_horizontal(self):
        """Horizontal: gap between Slot_A and Slot_B should be gap_lines (~font*0.25)."""
        mv_a = int(self.styles['Slot_A']['MarginV'])
        mv_b = int(self.styles['Slot_B']['MarginV'])
        spacing = mv_a - mv_b  # pixel distance between the two slot baselines
        expected = 72 + max(0, int(72 * 0.25))  # font_size + gap_lines
        self.assertEqual(spacing, expected,
                         f"Slot A-B spacing: {spacing}px, expected {expected}px")

    # ── NEW: overflow prevention ──
    def test_critical_long_sentence_no_overflow(self):
        """Long lyrics must auto-scale to avoid screen overflow."""
        # "而一个西装革履的男子也站在她的身旁" = 17 CJK chars
        # 17 * 108 = 1836 > avail(1728) → must trigger scaling
        long_text = '而一个西装革履的男子也站在她的身旁'
        line = [(0.5 + i*0.2, ch) for i, ch in enumerate(long_text)]
        sections = [[line, [(4.5, '短')]]]
        p = os.path.join(self.tmp, 'overflow_h.ass')
        generate_ass(sections, 6.0, p,
                     title='', artist='', font_size=108,
                     resolution=(1920, 1080), layout='horizontal')
        dialogues = _parse_dialogues(p)
        k_line = [d for d in dialogues if d['layer'] == 1][0]
        # 17 chars at 108 × 1.0 = 1836 > 1728 → MUST scale
        self.assertIn('\\fs', k_line['text'],
                      f"17 CJK at font=108 should scale (1836 > 1728)")
        # Scale should be roughly 108 * 1728/1836 ≈ 101
        # and NOT below min_scale (108*0.55=59)
        fs_match = re.search(r'\\fs(\d+)', k_line['text'])
        self.assertIsNotNone(fs_match)
        fs_val = int(fs_match.group(1))
        self.assertLess(fs_val, 108)
        self.assertGreaterEqual(fs_val, 59)
        # Also check a shorter line that fits
        short = [(0.5 + i*0.2, '一') for i in range(14)]
        p2 = os.path.join(self.tmp, 'fit_h.ass')
        generate_ass([[short, [(3.5, '短')]]], 5.0, p2,
                     title='', artist='', font_size=108,
                     resolution=(1920, 1080), layout='horizontal')
        k2 = [d for d in _parse_dialogues(p2) if d['layer'] == 1][0]
        self.assertNotIn('\\fs', k2['text'],
                         f"14 CJK at font=108 should fit (1512 < 1728)")

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)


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
        for s in ['Col_Near', 'Col_Far', 'VCountdown', 'Vert_K', 'Vert_P', 'Vert_N']:
            self.assertNotIn(s, self.styles, f"Old style leaked: {s}")

    def test_styles_have_zero_margins(self):
        """Position comes from \\pos tags, not margins."""
        self.assertEqual(self.styles['Col_K']['MarginL'], '0')
        self.assertEqual(self.styles['Col_K']['MarginR'], '0')
        self.assertEqual(self.styles['Col_K']['MarginV'], '0')

    def test_anchor_is_top_right(self):
        self.assertEqual(self.styles['Col_K']['Alignment'], '9')

    def test_every_dialogue_has_pos_tag(self):
        for d in self.dialogues:
            if d['style'] in ('Col_K', 'Col_P', 'Col_CD'):
                self.assertIn('\\pos(', d['text'],
                              f"Missing \\pos in {d['style']}: {d['text'][:80]}")

    def test_vertical_text_uses_backslash_N(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertIn('\\N', d['text'])

    def test_vertical_karaoke_uses_backslash_k(self):
        for d in self.dialogues:
            if d['layer'] == 1:
                self.assertNotIn('\\kf', d['text'])
                self.assertIn('\\k', d['text'])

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
        # 20 chars at font=72: 20*72*1.45=2088 > avail=964
        long_sec = [[[(0.5 + i*0.2, '字') for i in range(20)], [(5.0, '短')]]]
        generate_ass(long_sec, 7.0, p,
                     title='', artist='', font_size=72,
                     resolution=(1920, 1080), layout='vertical-right')
        k = [d for d in _parse_dialogues(p) if d['layer'] == 1]
        self.assertTrue(k)
        fs_m = re.search(r'\\fs(\d+)', k[0]['text'])
        self.assertIsNotNone(fs_m)
        fs_val = int(fs_m.group(1))
        # visual height = 20 * fs * 0.95 + 8, must fit within 964 with bottom pad
        col_h = 20 * fs_val * 0.95 + 8
        self.assertLessEqual(col_h, 964 - 12 + 2)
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
            self.assertIn('Slot_A', styles)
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
            self.assertIn('Slot_A', styles)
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
