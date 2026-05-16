#!/usr/bin/env python3
"""
Karaoke Video Generator — Classic KTV Style

Generates a classic two-line karaoke MKV from LRC lyrics + vocal/accomp MP3s.

Visual behaviour:
  ┌─────────────────────────────────────────────┐
  │  思念观世音 — 李志        (title, top)       │
  │                                              │
  │  ● ● ● ●                 (countdown dots)   │
  │  我愿去             [next preview →]  阿弥陀 │
  │                                              │
  │  Lines alternate left/right so the current   │
  │  singing line never jumps across the screen. │
  │                                              │
  │  Sentences form paragraphs; the display only │
  │  clears between paragraphs (long gaps).      │
  │  Within a paragraph the two-line preview     │
  │  is continuous — no flashing, no countdown.  │
  └─────────────────────────────────────────────┘

Features:
  - Alternating left/right position per line – no flickering
  - Paragraph / sentence distinction (section_gap)
  - Countdown dots with \\kf gradient only between paragraphs
  - Continuous two-line preview within paragraphs
  - Mixed audio (accompaniment + guide vocal)

Usage:
    python3 make_karaoke.py
    python3 make_karaoke.py --section-gap 4.5 --line-gap 1.0
"""

import re
import subprocess
import sys
import os
import argparse
import tempfile
import shutil
from pathlib import Path
from pydub import AudioSegment


# ═══════════════════════════════════════════════════════════
#  LRC Parsing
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
    """
    Group lines into paragraphs/sections.
    A gap between the end of one line and the start of the next that
    exceeds *section_gap* is considered a paragraph boundary.
    Returns [[line, line, ...], [line, ...], ...].
    """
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
#  ASS Subtitle Generation
# ═══════════════════════════════════════════════════════════

def _ts(secs: float) -> str:
    """Seconds → ASS timestamp H:MM:SS.cc"""
    cs = max(0, int(round(secs * 100)))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _kf(line: list) -> str:
    """Build \\kf-tagged ASS text for one line."""
    parts = []
    for j, (t, ch) in enumerate(line):
        if j < len(line) - 1:
            dur = max(14, int(round((line[j + 1][0] - t) * 100)))
        else:
            prev = t - line[j - 1][0] if j > 0 else 0.35
            dur = max(14, int(round(prev * 100)))
        parts.append(f"{{\\kf{dur}}}{ch}")
    return ''.join(parts)


def generate_ass(
    sections: list,          # [[line, ...], [line, ...]]
    video_duration: float,
    output_path: str,
    title: str = "",
    artist: str = "",
    font_name: str = "Noto Sans CJK HK",
    font_size: int = 58,
    resolution: tuple = (1920, 1080),
) -> None:
    """
    Generate ASS with alternating two-line karaoke layout.

    Paragraph vs sentence logic:
      - Sentences within a paragraph flow continuously — always
        show current (karaoke) + next (preview).
      - Between paragraphs the display clears, a countdown runs,
        and the first line of the next paragraph is previewed.
      - Within a paragraph, lines alternate left / right so the
        active line never jumps sides.
    """
    px, py = resolution
    all_lines = [ln for sec in sections for ln in sec]

    # Map global line index → (section_idx, local_idx)
    line_map = []          # [(sec_idx, local_idx), ...]
    for si, sec in enumerate(sections):
        for li in range(len(sec)):
            line_map.append((si, li))

    # ── Compute karaoke end-times ──
    #   Within section: end right before next line (continuous display).
    #   Section last:   clear 2s after singing finishes → clean break.
    #   Very last line: hold a few seconds after singing ends.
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
            # Clear 2s after last character; countdown fills remaining gap
            k_end.append(last_t + 2.0)
        else:
            # Continuous — extend exactly to next line start (seamless transition)
            nxt_start = all_lines[gidx + 1][0][0]
            k_end.append(nxt_start + 0.02)   # tiny overlap for zero-flicker handover
        k_end[gidx] = max(k_end[gidx], last_t + 0.3)

    # ── Vertical layout (bottom area with 天地 headroom) ──
    # Even lines live at upper position; odd lines live at lower position.
    # Each line stays at its own position through preview → karaoke — zero jump.
    # Align 1=bottom-left, 3=bottom-right, 2=bottom-centre
    # MarginV = pixels from BOTTOM (larger = higher up)
    mv_upper = int(py * 0.26)   # even lines ~280px from bottom
    mv_lower = int(py * 0.12)   # odd  lines ~130px from bottom
    mv_cd    = int(py * 0.26)   # countdown same as upper
    m_sides  = int(px * 0.08)

    with open(output_path, 'w', encoding='utf-8') as f:
        # ── Header ──
        f.write(
            '[Script Info]\n'
            'Title: Karaoke\n'
            'ScriptType: v4.00+\n'
            'PlayDepth: 0\n'
            f'PlayResX: {px}\nPlayResY: {py}\n'
            'WrapStyle: 2\nScaledBorderAndShadow: yes\n'
            'YCbCr Matrix: TV.709\n\n'
        )

        # ── Styles ──
        # Even lines = upper-left, odd lines = lower-right.
        # Each line keeps the same position in both preview and karaoke.
        f.write(
            '[V4+ Styles]\n'
            'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, '
            'OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, '
            'ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, '
            'Alignment, MarginL, MarginR, MarginV, Encoding\n'
        )

        # Even_K : upper-left, karaoke (orange↔white)
        f.write(
            f'Style: Even_K,{font_name},{font_size},&H0000A5FF,&H00FFFFFF,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,4,2,'
            f'1,{m_sides},0,{mv_upper},1\n'
        )
        # Even_P : upper-left, preview (white)
        f.write(
            f'Style: Even_P,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,'
            f'&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,'
            f'1,{m_sides},0,{mv_upper},1\n'
        )
        # Odd_K  : lower-right, karaoke (orange↔white)
        f.write(
            f'Style: Odd_K,{font_name},{font_size},&H0000A5FF,&H00FFFFFF,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,4,2,'
            f'3,0,{m_sides},{mv_lower},1\n'
        )
        # Odd_P  : lower-right, preview (white)
        f.write(
            f'Style: Odd_P,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,'
            f'&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,'
            f'3,0,{m_sides},{mv_lower},1\n'
        )
        # Countdown (Align 2 = bottom-centre)
        f.write(
            f'Style: Countdown,{font_name},{font_size + 10},&H0000A5FF,&H00404060,'
            f'&H00000000,&H80000000,1,0,0,0,100,100,4,0,1,4,2,'
            f'2,0,0,{mv_cd},1\n'
        )
        # Title
        f.write(
            f'Style: Title,{font_name},34,&H00CCCCFF,&H00FFFFFF,'
            f'&H00000000,&H80000000,0,0,0,0,100,100,4,0,1,2,1,'
            f'8,10,10,30,1\n'
        )

        # ── Events ──
        f.write('\n[Events]\n'
                'Format: Layer, Start, End, Style, Name, '
                'MarginL, MarginR, MarginV, Effect, Text\n')

        # Title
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

            # Fixed position: even lines → upper-left, odd → lower-right
            is_even = (loc_i % 2 == 0)
            k_style = 'Even_K' if is_even else 'Odd_K'

            is_first_in_section = (loc_i == 0)
            is_last_in_section  = (loc_i == len(sections[sec_i]) - 1)

            # ── Countdown (before first line of ANY section) ──
            if is_first_in_section:
                if gidx == 0:
                    cd_start = max(0.5, l_start - 4.0)
                else:
                    cd_start = max(k_end[gidx - 1], l_start - 4.0)
                cd_end = l_start
                cd_gap = cd_end - cd_start
                if cd_gap >= 0.8:
                    n_dots = 4 if cd_gap >= 2.5 else (3 if cd_gap >= 1.8 else 2)
                    total_cs = max(1, int(round(cd_gap * 100)))
                    dot_dur = total_cs // n_dots
                    rem = total_cs - dot_dur * n_dots
                    durs = [dot_dur] * n_dots
                    for k in range(rem):
                        durs[k] += 1
                    cd_text = ''.join(f"{{\\kf{d}}}●" for d in durs)
                    f.write(f'Dialogue: 0,{_ts(cd_start)},{_ts(cd_end)},'
                            f'Countdown,,0,0,0,,{cd_text}\n')
                    # First line of section is always even → upper-left preview
                    f.write(f'Dialogue: 2,{_ts(cd_start)},{_ts(l_start)},'
                            f'Even_P,,0,0,0,,{{\\fade(300,200)}}{l_text}\n')

            # ── Karaoke (line stays at its fixed position) ──
            f.write(f'Dialogue: 1,{_ts(l_start)},{_ts(l_end)},'
                    f'{k_style},,0,0,0,,{_kf(ln)}\n')

            # ── Preview of next line (only within same section) ──
            if not is_last_in_section:
                next_loc = loc_i + 1
                next_even = (next_loc % 2 == 0)
                next_style = 'Even_P' if next_even else 'Odd_P'
                next_text = ''.join(ch for _, ch in all_lines[gidx + 1])
                f.write(f'Dialogue: 2,{_ts(l_start)},{_ts(l_end)},'
                        f'{next_style},,0,0,0,,{next_text}\n')


# ═══════════════════════════════════════════════════════════
#  Video & Audio helpers
# ═══════════════════════════════════════════════════════════

def create_background(duration: float, out: str,
                      w: int = 1920, h: int = 1080) -> None:
    subprocess.run([
        'ffmpeg', '-y', '-f', 'lavfi', '-i',
        f'color=c=0x080820:s={w}x{h}:d={duration}:r=24',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '16',
        '-pix_fmt', 'yuv420p', out,
    ], check=True, capture_output=True)


def mix_audio(vocal: str, accomp: str, out: str,
              vocal_db: float = -6.0) -> float:
    vo = AudioSegment.from_mp3(vocal)
    ac = AudioSegment.from_mp3(accomp)
    mx = max(len(vo), len(ac))
    if len(vo) < mx:
        vo += AudioSegment.silent(duration=mx - len(vo))
    if len(ac) < mx:
        ac += AudioSegment.silent(duration=mx - len(ac))
    combined = ac.overlay(vo + vocal_db)
    combined.export(out, format='wav')
    return mx / 1000.0


def render(bg: str, audio: str, ass: str, out: str) -> None:
    subprocess.run([
        'ffmpeg', '-y', '-i', bg, '-i', audio,
        '-vf', f'ass={ass}',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
        '-c:a', 'aac', '-b:a', '320k',
        '-shortest', '-map', '0:v:0', '-map', '1:a:0',
        out,
    ], check=True)


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description='Generate classic karaoke MKV from LRC + vocal/accomp MP3.')
    ap.add_argument('--lrc', default='karaoke.lrc')
    ap.add_argument('--vocal', default='思念观世音.mp3')
    ap.add_argument('--accomp',
                    default='separated/htdemucs_ft/思念观世音/no_vocals.mp3')
    ap.add_argument('--output', default='karaoke.mkv')
    ap.add_argument('--font', default='Noto Sans CJK HK')
    ap.add_argument('--font-size', type=int, default=58)
    ap.add_argument('--title', default='思念观世音')
    ap.add_argument('--artist', default='李志')
    ap.add_argument('--line-gap', type=float, default=1.0,
                    help='Min gap (s) between chars to form a line')
    ap.add_argument('--section-gap', type=float, default=5.0,
                    help='Min gap (s) between lines to form a paragraph break')
    ap.add_argument('--vocal-gain', type=float, default=-6.0)
    ap.add_argument('--resolution', default='1920x1080')
    ap.add_argument('--keep-temp', action='store_true')
    args = ap.parse_args()

    try:
        w_str, h_str = args.resolution.split('x')
        w, h = int(w_str), int(h_str)
    except ValueError:
        print(f"Bad resolution '{args.resolution}', using 1920x1080")
        w, h = 1920, 1080

    for label, p in [('LRC', args.lrc), ('Vocal', args.vocal),
                      ('Accompaniment', args.accomp)]:
        if not os.path.exists(p):
            print(f"✗ {label} not found: {p}")
            sys.exit(1)

    tmp = tempfile.mkdtemp(prefix='karaoke_')
    try:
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

        print("[4/7] Mixing audio …")
        audio = os.path.join(tmp, 'mixed.wav')
        dur = mix_audio(args.vocal, args.accomp, audio, args.vocal_gain)
        print(f"      {dur:.1f}s  (vocal {args.vocal_gain:+.0f} dB)")

        print("[5/7] Generating ASS …")
        ass = os.path.join(tmp, 'karaoke.ass')
        generate_ass(sections, dur, ass,
                     title=args.title, artist=args.artist,
                     font_name=args.font, font_size=args.font_size,
                     resolution=(w, h))

        print("[6/7] Background video …")
        bg = os.path.join(tmp, 'bg.mp4')
        create_background(dur, bg, w, h)

        print("[7/7] Rendering → MKV …")
        render(bg, audio, ass, args.output)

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
