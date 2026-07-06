#!/usr/bin/env python3
"""
Karaoke Video Generator — Classic KTV Style

Generates a classic two-line karaoke MKV from structured JSON (or LRC).

Two usage modes:
  1. --json mode (recommended): pre-grouped structure from tolrc.py — no auto-grouping
  2. --lrc  mode (legacy):     raw LRC + auto-grouping by time gaps

Dual audio support:
  --accomp <accompaniment.mp3>   → Track 1 (default): 伴唱
  --vocal  <original.mp3>        → Track 2 (optional): 原唱

Usage:
    # New structured mode (preferred)
    python3 make_karaoke.py --json song.karaoke.json \
        --accomp no_vocals.mp3 --vocal song.mp3 --output song.mkv

    # Legacy auto-grouping mode
    python3 make_karaoke.py --lrc karaoke.lrc \
        --accomp no_vocals.mp3 --output song.mkv
"""

import json
import os
import re
import subprocess
import sys
import argparse
import tempfile
import shutil


# ═══════════════════════════════════════════════════════════
#  LRC Parsing (legacy mode)
# ═══════════════════════════════════════════════════════════

def parse_lrc(lrc_path: str) -> list:
    """Parse LRC file → [(seconds, char), ...]."""
    entries = []
    pattern = re.compile(r'\[(\d+):(\d+(?:\.\d+)?)\]')
    with open(lrc_path, encoding='utf-8') as f:
        for line in f:
            m = pattern.search(line.strip())
            if m:
                t = int(m.group(1)) * 60 + float(m.group(2))
                txt = line.strip()[m.end():].strip()
                if txt:
                    entries.append((t, txt))
    entries.sort(key=lambda x: x[0])
    # Stagger identical timestamps
    fixed, i = [], 0
    while i < len(entries):
        t0 = entries[i][0]
        cnt = 1
        while (i + cnt < len(entries)
               and abs(entries[i + cnt][0] - t0) < 0.001):
            cnt += 1
        for off in range(cnt):
            fixed.append((t0 + off * 0.02, entries[i + off][1]))
        i += cnt
    return fixed


def group_into_lines(entries: list, gap: float = 1.0) -> list:
    """Group characters into display lines.  Gap > *gap* → new line."""
    if not entries:
        return []
    lines, cur = [], [entries[0]]
    for i in range(1, len(entries)):
        if entries[i][0] - entries[i - 1][0] > gap:
            lines.append(cur)
            cur = [entries[i]]
        else:
            cur.append(entries[i])
    if cur:
        lines.append(cur)
    return lines


def group_into_sections(lines: list, section_gap: float = 5.0) -> list:
    """Group lines into sections.  Gap > *section_gap* → new section."""
    if not lines:
        return []
    sections, cur = [], [lines[0]]
    for i in range(1, len(lines)):
        prev_end = lines[i - 1][-1][0]
        this_start = lines[i][0][0]
        if this_start - prev_end > section_gap:
            sections.append(cur)
            cur = [lines[i]]
        else:
            cur.append(lines[i])
    if cur:
        sections.append(cur)
    return sections


# ═══════════════════════════════════════════════════════════
#  JSON input (structured mode — skip all auto-grouping)
# ═══════════════════════════════════════════════════════════

def load_json(json_path: str):
    """
    Load structured JSON from tolrc.py.

    Returns: (title, artist, sections) where sections = [[line, ...], ...]
             line = [(timestamp, character), ...]
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    title = data.get("title", "")
    artist = data.get("artist", "")

    sections = []
    for sec in data.get("sections", []):
        sec_lines = []
        for line in sec:
            entries = [(item["start"], item["text"]) for item in line]
            sec_lines.append(entries)
        sections.append(sec_lines)

    return title, artist, sections


# ═══════════════════════════════════════════════════════════
#  Audio helpers
# ═══════════════════════════════════════════════════════════

def get_duration(audio_path: str) -> float:
    """Get audio duration in seconds using ffprobe."""
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-show_entries',
        'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1',
        audio_path,
    ], capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds using ffprobe (alias for get_duration)."""
    return get_duration(video_path)


# ═══════════════════════════════════════════════════════════
#  ASS Subtitle Generation
# ═══════════════════════════════════════════════════════════

def _ts(secs: float) -> str:
    """Seconds → ASS timestamp H:MM:SS.cc"""
    cs = max(0, int(round(secs * 100)))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _estimate_text_width(text: str, font_size: int) -> float:
    """Estimate pixel width of a text line at given font size.

    CJK / fullwidth characters ~= font_size wide.
    ASCII / narrow characters   ~= font_size * 0.5 wide.
    """
    cjk_ranges = [
        (0x1100, 0x11FF), (0x2E80, 0x9FFF), (0xAC00, 0xD7AF),
        (0xF900, 0xFAFF), (0xFF01, 0xFF60), (0xFFE0, 0xFFE6),
        (0x1F300, 0x1F5FF), (0x1F900, 0x1F9FF),
    ]
    def _is_cjk(c: str) -> bool:
        cp = ord(c)
        return any(lo <= cp <= hi for lo, hi in cjk_ranges)

    w = 0.0
    for ch in text:
        w += font_size if _is_cjk(ch) else font_size * 0.5
    return w * _HORZ_GLYPH_RATIO


def _scale_font(text: str, base_size: int, avail_width: float,
                min_scale: float = 0.55) -> int:
    """Return a per-line font size that fits within avail_width.

    Clamps to base_size * min_scale as a floor, but never exceeds
    what physically fits (screen boundary is always the hard cap).
    """
    est = _estimate_text_width(text, base_size)
    if est <= avail_width:
        return base_size
    needed = int(base_size * avail_width / est)
    min_allowed = int(base_size * min_scale)
    needed = max(needed, min_allowed)
    # Hard cap: never exceed what physically fits
    char_units = _estimate_text_width(text, 1)
    max_fit = int(avail_width / char_units) if char_units > 0 else base_size
    needed = min(needed, max_fit)
    return max(needed, 14)


def _kf(line: list) -> str:
    """Build \\kf-tagged ASS text for one line (horizontal)."""
    parts = []
    for j, (t, ch) in enumerate(line):
        if j < len(line) - 1:
            dur = max(14, int(round((line[j + 1][0] - t) * 100)))
        else:
            prev = t - line[j - 1][0] if j > 0 else 0.35
            dur = max(14, int(round(prev * 100)))
        parts.append(f"{{\\kf{dur}}}{ch}")
    return ''.join(parts)


def _kf_vertical(line: list) -> str:
    """Build \\kf-tagged vertical text: characters separated by \\N.

    Uses \\kf (per-character smooth fill) — each character fills
    progressively, and the vertical \\N layout makes the overall
    progression top-to-bottom.
    """
    parts = []
    for j, (t, ch) in enumerate(line):
        if j < len(line) - 1:
            dur = max(14, int(round((line[j + 1][0] - t) * 100)))
        else:
            prev = t - line[j - 1][0] if j > 0 else 0.35
            dur = max(14, int(round(prev * 100)))
        parts.append(f"{{\\kf{dur}}}{ch}")
        if j < len(line) - 1:
            parts.append("\\N")
    return ''.join(parts)


# Measured \\N line-height ratio for Noto Sans CJK HK (per-line, excluding
# the top/bottom outline/shadows at the column ends).
_VERT_LINE_HEIGHT_RATIO = 0.95
_VERT_LINE_OVERHEAD   = 10   # outline(3×2) + shadow(~4) at column tips
_VERT_BOTTOM_PAD      = 18   # minimum px between last char outline and screen edge

# Measured glyph-to-fontsize ratio for Noto Sans CJK HK in libass/ffmpeg.
# A CJK character at font_size=N actually renders at ~N*0.639 px
# (measured stable across font sizes 50–144).
_HORZ_GLYPH_RATIO = 0.70


def _scale_font_vertical(text: str, base_size: int, avail_height: float,
                         min_scale: float = 0.55) -> int:
    """Scale font so vertical column fits within avail_height.

    Clamps to base_size * min_scale but never exceeds what fits.
    """
    est = len(text) * base_size * _VERT_LINE_HEIGHT_RATIO + _VERT_LINE_OVERHEAD
    if est <= avail_height:
        return base_size
    needed = int(base_size * avail_height / est)
    min_allowed = int(base_size * min_scale)
    needed = max(needed, min_allowed)
    usable = avail_height - _VERT_LINE_OVERHEAD - _VERT_BOTTOM_PAD
    max_fit = int(usable / (len(text) * _VERT_LINE_HEIGHT_RATIO)) if len(text) > 0 else base_size
    needed = min(needed, max_fit)
    return max(needed, 14)


def generate_ass(
    sections: list,          # [[line, ...], [line, ...]]
    video_duration: float,
    output_path: str,
    title: str = "",
    artist: str = "",
    font_name: str = "Noto Sans CJK HK",
    font_size: int = 148,
    resolution: tuple = (1920, 1080),
    min_font_scale: float = 0.55,
    layout: str = "horizontal",
) -> None:
    """
    Generate ASS with karaoke subtitle layout.

    Layouts:
      "horizontal"    — two-line bottom stack, current + preview (default)
      "vertical-right" — vertical column on right side, top → bottom
      "vertical-left"  — vertical column on left side, top → bottom

    Paragraph boundaries get countdown + fade-in preview.
    """
    layout = _normalize_layout(layout)

    if layout in ("vertical-right", "vertical-left"):
        side = "left" if layout == "vertical-left" else "right"
        return _generate_ass_vertical(
            sections, video_duration, output_path,
            title, artist, font_name, font_size,
            resolution, min_font_scale, side,
        )

    # default: horizontal
    return _generate_ass_horizontal(
        sections, video_duration, output_path,
        title, artist, font_name, font_size,
        resolution, min_font_scale,
    )


def _normalize_layout(raw: str) -> str:
    """Resolve layout aliases to canonical names."""
    m = {
        "horizontal":    "horizontal",
        "bottom":        "horizontal",
        "alternating":   "horizontal",
        "vertical":      "vertical-right",
        "vertical-right": "vertical-right",
        "vertical-left":  "vertical-left",
    }
    return m.get(raw, "horizontal")


# ═══════════════════════════════════════════════════════════
#  Horizontal layout — two-line bottom stack
# ═══════════════════════════════════════════════════════════

def _generate_ass_horizontal(
    sections: list,
    video_duration: float,
    output_path: str,
    title: str,
    artist: str,
    font_name: str,
    font_size: int,
    resolution: tuple,
    min_font_scale: float,
) -> None:
    """
    Two-line horizontal layout with left/right alternating slots.

    Two fixed slots at screen bottom, one left-aligned, one right-aligned.
    They swap roles so a preview stays in place when it becomes karaoke:
      Even lines: karaoke = Left, preview = Right
      Odd  lines: karaoke = Right, preview = Left
    """
    px, py = resolution
    all_lines = [ln for sec in sections for ln in sec]
    n = len(all_lines)

    line_map = []
    for si, sec in enumerate(sections):
        for li in range(len(sec)):
            line_map.append((si, li))

    # ── Karaoke end-times ──
    k_end = []
    for gidx in range(n):
        sec_i, loc_i = line_map[gidx]
        sec = sections[sec_i]
        last_t = sec[loc_i][-1][0]
        is_last_in_section = (loc_i == len(sec) - 1)
        is_last_overall   = (gidx == n - 1)
        if is_last_overall:
            k_end.append(min(last_t + 4.0, video_duration))
        elif is_last_in_section:
            k_end.append(last_t + 2.0)
        else:
            nxt_start = all_lines[gidx + 1][0][0]
            k_end.append(nxt_start)          # exact: no overlap with next
        k_end[gidx] = max(k_end[gidx], last_t + 0.3)
        if not is_last_overall and not is_last_in_section:
            nxt_start = all_lines[gidx + 1][0][0]
            k_end[gidx] = min(k_end[gidx], nxt_start)

    # ── Layout geometry ──
    m_sides    = int(px * 0.08)
    glyph_h    = int(font_size * _HORZ_GLYPH_RATIO)
    gap_vis    = max(10, int(glyph_h * 0.30))
    mv_lower   = 14
    mv_upper   = mv_lower + glyph_h + gap_vis
    cd_fs      = int(font_size * 0.80)
    cd_glyph_h = int(cd_fs * _HORZ_GLYPH_RATIO)
    cd_gap     = max(8, int(cd_glyph_h * 0.30))            # gap based on countdown font
    cd_mv      = mv_upper + glyph_h + cd_gap
    avail_width = px - m_sides

    karaoke_color = '{\\c&H0000A5FF&}'
    preview_color = '{\\c&H00FFFFFF&}'

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(
            '[Script Info]\n'
            'Title: Karaoke\n'
            'ScriptType: v4.00+\n'
            'PlayDepth: 0\n'
            f'PlayResX: {px}\nPlayResY: {py}\n'
            'WrapStyle: 2\nScaledBorderAndShadow: yes\n'
            'YCbCr Matrix: TV.709\n\n'
            '[V4+ Styles]\n'
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, '
            'OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, '
            'ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, '
            'Alignment, MarginL, MarginR, MarginV, Encoding\n'
        )

        # H_Left  — left-aligned, UPPER slot (Alignment=1)
        f.write(
            f'Style: H_Left,{font_name},{font_size},&H0000A5FF,&H00FFFFFF,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3,1,'
            f'1,{m_sides},0,{mv_upper},1\n'
        )
        # H_Right — right-aligned, LOWER slot (Alignment=3)
        f.write(
            f'Style: H_Right,{font_name},{font_size},&H0000A5FF,&H00FFFFFF,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3,1,'
            f'3,0,{m_sides},{mv_lower},1\n'
        )
        # Countdown — above first line, left-aligned, 80% font size
        f.write(
            f'Style: Countdown,{font_name},{cd_fs},&H0000A5FF,&H00404060,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,4,0,1,4,2,'
            f'1,{m_sides},0,{cd_mv},1\n'
        )
        # Title
        f.write(
            f'Style: Title,{font_name},34,&H00CCCCFF,&H00FFFFFF,'
            f'&H00000000,&H80000000,0,0,0,0,100,100,4,0,1,2,1,'
            f'8,10,10,30,1\n'
        )

        f.write('\n[Events]\n'
                'Format: Layer, Start, End, Style, Name, '
                'MarginL, MarginR, MarginV, Effect, Text\n')

        dt = (f"{title} — {artist}" if title and artist
              else (title or artist))
        if dt:
            te = min(7.0, video_duration * 0.1, video_duration)
            f.write(f'Dialogue: 0,{_ts(0.5)},{_ts(te)},Title,,0,0,0,,'
                    f'{{\\fade(600,800)}}{dt}\n')

        # ── Lyrics ──
        for gidx in range(n):
            sec_i, loc_i = line_map[gidx]
            ln = all_lines[gidx]
            l_start = ln[0][0]
            l_end = k_end[gidx]
            l_text = ''.join(ch for _, ch in ln)

            is_first_in_section = (loc_i == 0)
            is_last_in_section  = (loc_i == len(sections[sec_i]) - 1)
            is_even = (loc_i % 2 == 0)

            k_slot = 'H_Left' if is_even else 'H_Right'
            p_slot = 'H_Right' if is_even else 'H_Left'

            hsize = _scale_font(l_text, font_size, avail_width, min_font_scale)
            fs_tag = f"{{\\fs{hsize}}}" if hsize != font_size else ""

            # ── Countdown ──
            if is_first_in_section:
                if gidx == 0:
                    cd_start = max(0.5, l_start - 4.0)
                else:
                    cd_start = max(k_end[gidx - 1], l_start - 4.0)
                cd_gap = l_start - cd_start
                if cd_gap >= 0.8:
                    n_dots = 4 if cd_gap >= 2.5 else (3 if cd_gap >= 1.8 else 2)
                    total_cs = max(1, int(round(cd_gap * 100)))
                    dot_dur = total_cs // n_dots
                    rem = total_cs - dot_dur * n_dots
                    durs = [dot_dur] * n_dots
                    for k in range(rem):
                        durs[k] += 1
                    cd_text = ''.join(f"{{\\kf{d}}}●" for d in durs)
                    f.write(f'Dialogue: 0,{_ts(cd_start)},{_ts(l_start)},'
                            f'Countdown,,0,0,0,,{cd_text}\n')
                    # Fade-in preview in the slot that will become karaoke
                    f.write(f'Dialogue: 2,{_ts(cd_start)},{_ts(l_start)},'
                            f'{k_slot},,0,0,0,,'
                            f'{fs_tag}{preview_color}{l_text}\n')

            # ── Karaoke ──
            f.write(f'Dialogue: 1,{_ts(l_start)},{_ts(l_end)},'
                    f'{k_slot},,0,0,0,,{fs_tag}{karaoke_color}{_kf(ln)}\n')

            # ── Preview of next line ──
            if not is_last_in_section:
                next_text = ''.join(ch for _, ch in all_lines[gidx + 1])
                nxsz = _scale_font(next_text, font_size, avail_width, min_font_scale)
                nfs = f"{{\\fs{nxsz}}}" if nxsz != font_size else ""
                f.write(f'Dialogue: 2,{_ts(l_start)},{_ts(l_end)},'
                        f'{p_slot},,0,0,0,,{nfs}{preview_color}{next_text}\n')


# ═══════════════════════════════════════════════════════════
#  Vertical layout — left / right column
# ═══════════════════════════════════════════════════════════

def _generate_ass_vertical(
    sections: list,
    video_duration: float,
    output_path: str,
    title: str,
    artist: str,
    font_name: str,
    font_size: int,
    resolution: tuple,
    min_font_scale: float,
    side: str = "right",
) -> None:
    """
    Vertical layout with alternating column slots positioned by \\pos.

    Each dialogue uses explicit \\pos(x, y) so column gaps scale
    with the per-line font size instead of being fixed in styles.
    """
    px, py = resolution
    all_lines = [ln for sec in sections for ln in sec]

    line_map = []
    for si, sec in enumerate(sections):
        for li in range(len(sec)):
            line_map.append((si, li))

    # ── Karaoke end-times ──
    n = len(all_lines)
    k_end = []
    for gidx in range(n):
        sec_i, loc_i = line_map[gidx]
        sec = sections[sec_i]
        last_t = sec[loc_i][-1][0]
        is_last_in_section = (loc_i == len(sec) - 1)
        is_last_overall   = (gidx == n - 1)
        if is_last_overall:
            k_end.append(min(last_t + 4.0, video_duration))
        elif is_last_in_section:
            k_end.append(last_t + 2.0)
        else:
            k_end.append(all_lines[gidx + 1][0][0])          # exact: no overlap
        k_end[gidx] = max(k_end[gidx], last_t + 0.3)
        if not is_last_overall and not is_last_in_section:
            k_end[gidx] = min(k_end[gidx], all_lines[gidx + 1][0][0])

    # ── Layout geometry ──
    is_right    = (side == "right")
    top_align   = 9 if is_right else 7                       # top-right / top-left
    side_margin = int(px * 0.06)
    top_margin  = int(py * 0.08)
    bot_margin  = 14
    vert_shift  = max(20, int(font_size * 0.5))              # y-offset for odd (lower) lines
    avail_top   = py - top_margin - bot_margin                # even lines: full height
    avail_bot   = avail_top - vert_shift                      # odd lines: offset by shift

    karaoke_color = '{\\c&H0000A5FF&}'
    preview_color = '{\\c&H00FFFFFF&}'

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(
            '[Script Info]\n'
            'Title: Karaoke\n'
            'ScriptType: v4.00+\n'
            'PlayDepth: 0\n'
            f'PlayResX: {px}\nPlayResY: {py}\n'
            'WrapStyle: 2\nScaledBorderAndShadow: yes\n'
            'YCbCr Matrix: TV.709\n\n'
            '[V4+ Styles]\n'
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, '
            'OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, '
            'ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, '
            'Alignment, MarginL, MarginR, MarginV, Encoding\n'
        )

        # All columns use top-alignment — y-offset in \\pos controls position
        f.write(
            f'Style: Col_K,{font_name},{font_size},&H0000A5FF,&H00FFFFFF,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3,1,'
            f'{top_align},0,0,0,1\n'
        )
        f.write(
            f'Style: Col_P,{font_name},{int(font_size * 0.75)},&H00606060,&H00404040,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,2,1,'
            f'{top_align},0,0,0,1\n'
        )
        f.write(
            f'Style: Col_CD,{font_name},{font_size + 10},&H0000A5FF,&H00404060,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,4,0,1,4,2,'
            f'{top_align},0,0,0,1\n'
        )

        # Col_P — preview (smaller, for next-line)
        f.write(
            f'Style: Col_P,{font_name},{int(font_size * 0.75)},&H00606060,&H00404040,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,2,1,'
            f'{top_align},0,0,0,1\n'
        )
        f.write(
            f'Style: Col_CD,{font_name},{int(font_size * 0.80)},&H0000A5FF,&H00404060,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,4,0,1,4,2,'
            f'{top_align},0,0,0,1\n'
        )
        # Title
        f.write(
            f'Style: Title,{font_name},34,&H00CCCCFF,&H00FFFFFF,'
            f'&H00000000,&H80000000,0,0,0,0,100,100,4,0,1,2,1,'
            f'8,10,10,30,1\n'
        )

        f.write('\n[Events]\n'
                'Format: Layer, Start, End, Style, Name, '
                'MarginL, MarginR, MarginV, Effect, Text\n')

        dt = (f"{title} — {artist}" if title and artist
              else (title or artist))
        if dt:
            te = min(7.0, video_duration * 0.1, video_duration)
            f.write(f'Dialogue: 0,{_ts(0.5)},{_ts(te)},Title,,0,0,0,,'
                    f'{{\\fade(600,800)}}{dt}\n')

        # ── Lyrics ──
        for gidx in range(n):
            sec_i, loc_i = line_map[gidx]
            ln = all_lines[gidx]
            l_start = ln[0][0]
            l_end = k_end[gidx]
            l_text = ''.join(ch for _, ch in ln)

            is_first_in_section = (loc_i == 0)
            is_last_in_section  = (loc_i == len(sections[sec_i]) - 1)
            is_even = (loc_i % 2 == 0)

            # Font scaling: use per-slot available height
            slot_avail = avail_top if is_even else avail_bot
            vsize = _scale_font_vertical(l_text, font_size, slot_avail, min_font_scale)
            fs_tag = f"{{\\fs{vsize}}}" if vsize != font_size else ""

            # Column x-positions
            col_gap = max(2, int(vsize * 0.5))
            cd_fs_actual = int(font_size * 0.80)
            cd_gap = max(2, int(cd_fs_actual * 0.5))
            if is_right:
                near_x = px - side_margin
                far_x  = px - side_margin - vsize - col_gap
                cd_x   = px - side_margin - cd_fs_actual - cd_gap
            else:
                near_x = side_margin
                far_x  = side_margin + vsize + col_gap
                cd_x   = side_margin - cd_fs_actual - cd_gap

            cd_pos = f"{{\\pos({cd_x},{top_margin})}}"

            # Slot assignment: even lines use near_x, odd lines use far_x
            if is_even:
                k_y = top_margin
                k_pos = f"{{\\pos({near_x},{k_y})}}"
            else:
                k_y = top_margin + vert_shift
                k_pos = f"{{\\pos({far_x},{k_y})}}"

            # ── Countdown ──
            if is_first_in_section:
                if gidx == 0:
                    cd_start = max(0.5, l_start - 4.0)
                else:
                    cd_start = max(k_end[gidx - 1], l_start - 4.0)
                cd_gap = l_start - cd_start
                if cd_gap >= 0.8:
                    n_dots = 4 if cd_gap >= 2.5 else (3 if cd_gap >= 1.8 else 2)
                    total_cs = max(1, int(round(cd_gap * 100)))
                    dot_dur = total_cs // n_dots
                    rem = total_cs - dot_dur * n_dots
                    durs = [dot_dur] * n_dots
                    for k in range(rem):
                        durs[k] += 1
                    cd_text_vert = '\\N'.join(f"{{\\kf{d}}}●" for d in durs)
                    f.write(f'Dialogue: 0,{_ts(cd_start)},{_ts(l_start)},'
                            f'Col_CD,,0,0,0,,{cd_pos}{cd_text_vert}\n')
                    cd_preview = '\\N'.join(ch for _, ch in ln)
                    f.write(f'Dialogue: 2,{_ts(cd_start)},{_ts(l_start)},'
                            f'Col_K,,0,0,0,,{k_pos}'
                            f'{fs_tag}{preview_color}{cd_preview}\n')

            # ── Karaoke ──
            f.write(f'Dialogue: 1,{_ts(l_start)},{_ts(l_end)},'
                    f'Col_K,,0,0,0,,{k_pos}{fs_tag}{karaoke_color}{_kf_vertical(ln)}\n')

            # ── Preview of next line ──
            if not is_last_in_section:
                next_text = ''.join(ch for _, ch in all_lines[gidx + 1])
                next_is_even = ((loc_i + 1) % 2 == 0)
                next_avail = avail_top if next_is_even else avail_bot
                nk_vsize = _scale_font_vertical(next_text, font_size, next_avail, min_font_scale)
                nk_gap = max(2, int(nk_vsize * 0.5))
                if is_right:
                    n_near_x = px - side_margin
                    n_far_x  = px - side_margin - nk_vsize - nk_gap
                else:
                    n_near_x = side_margin
                    n_far_x  = side_margin + nk_vsize + nk_gap
                n_p_y = top_margin if next_is_even else top_margin + vert_shift
                n_p_x = n_near_x if next_is_even else n_far_x
                n_p_pos = f"{{\\pos({n_p_x},{n_p_y})}}"
                next_base = int(font_size * 0.75)
                nvsize = _scale_font_vertical(next_text, next_base, next_avail, min_font_scale)
                nfs = f"{{\\fs{nvsize}}}" if nvsize != next_base else ""
                next_vert = '\\N'.join(ch for _, ch in all_lines[gidx + 1])
                f.write(f'Dialogue: 2,{_ts(l_start)},{_ts(l_end)},'
                        f'Col_P,,0,0,0,,{n_p_pos}{nfs}{preview_color}{next_vert}\n')


# ═══════════════════════════════════════════════════════════
#  Video & Audio render
# ═══════════════════════════════════════════════════════════

def create_background(duration: float, out: str,
                      w: int = 1920, h: int = 1080,
                      crf: int = 23) -> None:
    subprocess.run([
        'ffmpeg', '-y', '-f', 'lavfi', '-i',
        f'color=c=0x080820:s={w}x{h}:d={duration}:r=24',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', str(crf),
        '-pix_fmt', 'yuv420p', out,
    ], check=True, capture_output=True)


def parse_background_arg(arg: str) -> tuple[str, float]:
    """Parse 'path' or 'path,+offset' or 'path,-offset'."""
    if ',' in arg:
        path, offset_str = arg.rsplit(',', 1)
        return path.strip(), float(offset_str.strip())
    return arg, 0.0


def prepare_custom_background(bg_path: str, out: str, duration: float,
                               w: int = 1920, h: int = 1080,
                               fps: int = 24, fade_sec: float = 2.0,
                               offset: float = 0.0,
                               crf: int = 23) -> None:
    """
    Preprocess custom bg.mp4: offset→fps→scale→pad→clip→fade.
    
    offset > 0: seek into bg.mp4 by offset seconds (skip beginning)
    offset < 0: delay video by |offset| seconds (black lead-in, fade in)
    """
    bg_dur = get_video_duration(bg_path)
    ffmpeg_input_opts = []

    if offset > 0:
        ffmpeg_input_opts.extend(['-ss', str(offset)])
        bg_dur -= offset
    elif offset < 0:
        bg_dur += abs(offset)

    vf_parts = [f'fps={fps}']

    if offset < 0:
        pad_start = abs(offset)
        vf_parts.append(
            f'tpad=start_mode=add:start_duration={pad_start:.6f}:start_color=black'
        )
        vf_parts.append(f'fade=in:st={pad_start}:d={fade_sec}')

    vf_parts.append(
        f'scale=w={w}:h={h}:force_original_aspect_ratio=decrease'
    )
    vf_parts.append(
        f'pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black'
    )

    if bg_dur < duration:
        extra = duration - bg_dur
        if extra > 0.001:
            vf_parts.append(
                f'tpad=stop_mode=clone:stop_duration={extra:.6f}'
            )

    fade_start = max(0, duration - fade_sec)
    vf_parts.append(f'fade=out:st={fade_start}:d={fade_sec}')

    subprocess.run([
        'ffmpeg', '-y',
        *ffmpeg_input_opts, '-i', bg_path,
        '-vf', ','.join(vf_parts),
        '-t', str(duration),
        '-c:v', 'libx264', '-preset', 'fast', '-crf', str(crf),
        '-pix_fmt', 'yuv420p', '-an',
        out,
    ], check=True, capture_output=True)


def render(bg: str, accomp: str, ass: str | None, out: str,
           vocal: str | None = None,
           crf: int = 23) -> None:
    """
    Render MKV with 1 or 2 audio tracks.

    - Track 1 (default): accompaniment only → "伴唱"
    - Track 2 (optional): original vocal → "原唱"
    - If ass is None, no subtitle overlay is applied.
    """
    if vocal is None:
        cmd = ['ffmpeg', '-y', '-i', bg, '-i', accomp]
        if ass:
            cmd.extend(['-vf', f'ass={ass}'])
        cmd.extend([
            '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
            '-c:a', 'aac', '-q:a', '2',
            '-shortest', '-map', '0:v:0', '-map', '1:a:0',
            '-metadata:s:a:0', 'title=伴唱',
            out,
        ])
        subprocess.run(cmd, check=True)
    else:
        cmd = ['ffmpeg', '-y',
               '-i', bg,
               '-i', accomp,
               '-i', vocal]
        if ass:
            cmd.extend(['-vf', f'ass={ass}'])
        cmd.extend([
            '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
            '-c:a:0', 'aac', '-q:a:0', '2',
            '-c:a:1', 'aac', '-q:a:1', '2',
            '-map', '0:v:0',
            '-map', '1:a:0',
            '-map', '2:a:0',
            '-metadata:s:a:0', 'title=伴唱',
            '-metadata:s:a:1', 'title=原唱',
            out,
        ])
        subprocess.run(cmd, check=True)


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description='Generate karaoke MKV from structured JSON or raw LRC.')
    ap.add_argument('--json', default=None,
                    help='Structured JSON from tolrc.py (structured mode)')
    ap.add_argument('--lrc', default=None,
                    help='Raw LRC file (legacy auto-grouping mode)')
    ap.add_argument('--accomp', required=True,
                    help='Accompaniment MP3 (no_vocals) → default audio track')
    ap.add_argument('--vocal', default=None,
                    help='Original vocal MP3 → second audio track (原唱)')
    ap.add_argument('--output', default='karaoke.mkv',
                    help='Output MKV path')
    ap.add_argument('--font', default='Noto Sans CJK HK',
                    help='Subtitle font')
    ap.add_argument('--font-size', type=int, default=108,
                    help='Subtitle font size')
    ap.add_argument('--title', default='',
                    help='Song title')
    ap.add_argument('--artist', default='',
                    help='Artist name')
    ap.add_argument('--line-gap', type=float, default=1.0,
                    help='[LRC mode] Min gap (s) between chars to form a line')
    ap.add_argument('--section-gap', type=float, default=5.0,
                    help='[LRC mode] Min gap (s) between lines to form a paragraph')
    ap.add_argument('--resolution', default='1920x1080',
                    help='Video resolution')
    ap.add_argument('--background', default=None,
                    help='Custom background video. '
                         'Append ,+N to seek forward N seconds (skip beginning). '
                         'Append ,-N to delay N seconds (black lead-in + fade in). '
                         'Example: "bg.mp4,+2.1" or "bg.mp4,-2.1"')
    ap.add_argument('--crf', type=int, default=23,
                    help='Video quality CRF (0=lossless, 23=default, 28=smaller). '
                         'Lower = better quality / larger file.')
    ap.add_argument('--keep-temp', action='store_true',
                    help='Keep temporary files')
    ap.add_argument('--min-font-scale', type=float, default=0.55,
                    help='Minimum font scale for long lines (0.0-1.0, default 0.55). '
                         'Lines too wide for screen are scaled down but not below '
                         'font_size * min_font_scale.')
    ap.add_argument('--layout', default='horizontal',
                    choices=['horizontal', 'vertical-right', 'vertical-left'],
                    help='Subtitle layout: horizontal (default, bottom two-line stack), '
                         'vertical-right (right-side column), vertical-left (left-side column).')
    ap.add_argument('--save-ass', default=None,
                    help='Copy generated ASS file to this path')
    args = ap.parse_args()

    skip_subtitles = not args.json and not args.lrc

    try:
        w_str, h_str = args.resolution.split('x')
        w, h = int(w_str), int(h_str)
    except ValueError:
        print(f"Bad resolution '{args.resolution}', using 1920x1080")
        w, h = 1920, 1080

    # ── Validate inputs ──
    if not os.path.exists(args.accomp):
        print(f"✗ Accompaniment not found: {args.accomp}")
        sys.exit(1)
    if args.vocal and not os.path.exists(args.vocal):
        print(f"✗ Vocal not found: {args.vocal}")
        sys.exit(1)
    if args.background:
        bg_src, _ = parse_background_arg(args.background)
        if not os.path.exists(bg_src):
            print(f"✗ Background video not found: {bg_src}")
            sys.exit(1)

    tmp = tempfile.mkdtemp(prefix='karaoke_')
    try:
        if skip_subtitles:
            print("[1/3] 无歌词文件，跳过字幕制作")

            print("[2/3] Computing audio duration …")
            dur_accomp = get_duration(args.accomp)
            dur = dur_accomp
            if args.vocal:
                dur_vocal = get_duration(args.vocal)
                dur = max(dur_accomp, dur_vocal)
                print(f"       accomp {dur_accomp:.1f}s, vocal {dur_vocal:.1f}s → video {dur:.1f}s")
            else:
                print(f"       {dur:.1f}s")

            print("[3/3] Background video & render …")
            bg = os.path.join(tmp, 'bg.mp4')
            if args.background:
                bg_src, bg_offset = parse_background_arg(args.background)
                prepare_custom_background(bg_src, bg, dur, w, h, offset=bg_offset, crf=args.crf)
            else:
                create_background(dur, bg, w, h, crf=args.crf)

            render(bg, args.accomp, None, args.output, vocal=args.vocal, crf=args.crf)

        elif args.json:
            # ═══════════════ STRUCTURED MODE ═══════════════
            if not os.path.exists(args.json):
                print(f"✗ JSON not found: {args.json}")
                sys.exit(1)

            print("[1/5] Loading structured JSON …")
            title, artist, sections = load_json(args.json)
            title = args.title or title
            artist = args.artist or artist
            n_lines = sum(len(s) for s in sections)
            print(f"       {len(sections)} section(s), {n_lines} line(s)")

            print("[2/5] Computing audio duration …")
            dur_accomp = get_duration(args.accomp)
            dur = dur_accomp
            if args.vocal:
                dur_vocal = get_duration(args.vocal)
                dur = max(dur_accomp, dur_vocal)
                print(f"       accomp {dur_accomp:.1f}s, vocal {dur_vocal:.1f}s → video {dur:.1f}s")
            else:
                print(f"       {dur:.1f}s")

            print("[3/5] Generating ASS …")
            ass = args.save_ass or os.path.join(tmp, 'karaoke.ass')
            if args.save_ass:
                os.makedirs(os.path.dirname(args.save_ass) or '.', exist_ok=True)
            generate_ass(sections, dur, ass,
                         title=title, artist=artist,
                         font_name=args.font, font_size=args.font_size,
                         resolution=(w, h),
                         min_font_scale=args.min_font_scale,
                         layout=args.layout)

            print("[4/5] Background video …")
            bg = os.path.join(tmp, 'bg.mp4')
            if args.background:
                bg_src, bg_offset = parse_background_arg(args.background)
                prepare_custom_background(bg_src, bg, dur, w, h, offset=bg_offset, crf=args.crf)
            else:
                create_background(dur, bg, w, h, crf=args.crf)

            print("[5/5] Rendering → MKV …")
            render(bg, args.accomp, ass, args.output, vocal=args.vocal, crf=args.crf)

        else:
            # ═══════════════ LEGACY LRC MODE ═══════════════
            from pydub import AudioSegment

            if not os.path.exists(args.lrc):
                print(f"✗ LRC not found: {args.lrc}")
                sys.exit(1)

            print("[1/7] Parsing LRC …")
            entries = parse_lrc(args.lrc)
            print(f"      {len(entries)} character entries")

            print(f"[2/7] Grouping lines  (char-gap ≥ {args.line_gap}s) …")
            lines = group_into_lines(entries, args.line_gap)
            print(f"      {len(lines)} lines")

            print(f"[3/7] Grouping sections  (line-gap ≥ {args.section_gap}s) …")
            sections = group_into_sections(lines, args.section_gap)
            print(f"      {len(sections)} paragraph(s)")
            for si, sec in enumerate(sections):
                t0 = sec[0][0][0]
                t1 = sec[-1][-1][0]
                print(f"      ── Section {si+1} ({len(sec)} lines, "
                      f"{t0:.1f}s – {t1:.1f}s) ──")
                for li, ln in enumerate(sec):
                    txt = ''.join(c for _, c in ln)
                    print(f"         {'↑' if li%2==0 else '↓'} [{_ts(ln[0][0])}]  {txt}")
            print()

            # In legacy mode, if vocal is provided, mix it with accomp
            if args.vocal:
                print("[4/7] Mixing audio (accomp + guide vocal) …")
                vo = AudioSegment.from_mp3(args.vocal)
                ac = AudioSegment.from_mp3(args.accomp)
                mx = max(len(vo), len(ac))
                if len(vo) < mx:
                    vo += AudioSegment.silent(duration=mx - len(vo))
                if len(ac) < mx:
                    ac += AudioSegment.silent(duration=mx - len(ac))
                combined = ac.overlay(vo - 6.0)
                audio = os.path.join(tmp, 'mixed.wav')
                combined.export(audio, format='wav')
                dur = mx / 1000.0
                print(f"      {dur:.1f}s  (vocal -6 dB)")
                vocal_for_render = None
            else:
                print("[4/7] Using accompaniment only …")
                dur = get_duration(args.accomp)
                audio = args.accomp
                vocal_for_render = None
                print(f"      {dur:.1f}s")

            print("[5/7] Generating ASS …")
            ass = args.save_ass or os.path.join(tmp, 'karaoke.ass')
            if args.save_ass:
                os.makedirs(os.path.dirname(args.save_ass) or '.', exist_ok=True)
            generate_ass(sections, dur, ass,
                         title=args.title, artist=args.artist,
                         font_name=args.font, font_size=args.font_size,
                         resolution=(w, h),
                         min_font_scale=args.min_font_scale,
                         layout=args.layout)

            print("[6/7] Background video …")
            bg = os.path.join(tmp, 'bg.mp4')
            if args.background:
                bg_src, bg_offset = parse_background_arg(args.background)
                prepare_custom_background(bg_src, bg, dur, w, h, offset=bg_offset, crf=args.crf)
            else:
                create_background(dur, bg, w, h, crf=args.crf)

            print("[7/7] Rendering → MKV …")
            render(bg, audio, ass, args.output, vocal=vocal_for_render, crf=args.crf)

        sz = os.path.getsize(args.output) / (1024 * 1024)
        print(f"\n  ✓ {args.output}  ({sz:.1f} MB)")

    except subprocess.CalledProcessError as e:
        print(f"✗ FFmpeg error: {' '.join(e.cmd)}")
        if e.stderr:
            print(e.stderr.decode(errors='replace')[-2000:])
        sys.exit(1)
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
