#!/usr/bin/env python3
"""
Generate LRC + structured JSON from audio + lyrics file using Qwen3ForcedAligner.

When a lyrics file is provided (--lyrics-file), it parses the file's line/paragraph
structure (blank lines = section boundaries) and produces a JSON file that
make_karaoke.py can use directly, bypassing auto-grouping.

Usage:
    # Basic: lyrics text on command line → LRC only
    python3 tolrc.py --audio vocals.mp3 --lyrics "line1\\nline2" --output song.lrc

    # Lyrics file with structure → LRC + JSON
    python3 tolrc.py --audio vocals.mp3 --lyrics-file lyrics/midian.txt \
        --output song.lrc --json-output song.karaoke.json \
        --title "米店" --artist "张玮玮"
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch
from qwen_asr import Qwen3ForcedAligner


# ── Punctuation stripped from text sent to aligner (for cleaner results) ──
_PUNCT_RE = re.compile(r'[，。！？、：；\s]+')


def strip_punct(text: str) -> str:
    """Remove Chinese punctuation and whitespace for aligner input."""
    return _PUNCT_RE.sub('', text)


def load_model(model_path: str, device: str = "cuda:0"):
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    return Qwen3ForcedAligner.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )


def read_audio(audio_path: str):
    audio, sr = sf.read(audio_path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    return audio, sr


# ═══════════════════════════════════════════════════════════
#  Lyrics file parsing — extract line/section structure
# ═══════════════════════════════════════════════════════════

def parse_lyrics_file(path: str):
    """
    Parse a lyrics text file.

    - Each non-empty line = one display line (sentence)
    - Blank lines separate sections (paragraphs)

    Returns:
        sections: [[line_text, ...], ...]
                   Outer list = sections, inner list = lines within section.
        flat_clean: flattened text string with punctuation stripped (for aligner)
        flat_raw:   flattened text string with original punctuation (for display)
        offsets:    list of (sec_idx, line_idx, char_start, char_end) for each
                    character in flat_raw, so segments can be mapped back.
    """
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split into sections by blank lines
    raw_sections = re.split(r'\n\s*\n', content.strip())
    sections = []
    for raw_sec in raw_sections:
        lines = [l.strip() for l in raw_sec.strip().split('\n') if l.strip()]
        if lines:
            sections.append(lines)

    if not sections:
        raise ValueError("歌词文件无有效内容")

    # Build flat texts and offset mapping
    flat_parts = []
    offsets = []  # (char_pos, sec_idx, line_idx)
    for si, lines in enumerate(sections):
        for li, line in enumerate(lines):
            flat_parts.append(line)
            for ch in line:
                offsets.append((si, li))

    flat_raw = ''.join(flat_parts)
    flat_clean = strip_punct(flat_raw)

    return sections, flat_clean, flat_raw, offsets


def map_segments_to_sections(segments, offsets, flat_clean, flat_raw):
    """
    Map forced-aligner segments back to original line/section structure.

    segments are in the same order as flat_clean (the text sent to aligner).
    We walk through segments and assign them to lines based on character
    position within flat_clean.

    Returns:
        structured_sections: [[[(text, start_time), ...], ...], ...]
        Same shape as sections from parse_lyrics_file, with segments attached.
    """
    # Build structure with empty lists
    sections = {}
    max_sec = max(s[0] for s in offsets) if offsets else 0
    for si in range(max_sec + 1):
        sections[si] = {}
    for si, li in offsets:
        if li not in sections[si]:
            sections[si][li] = []

    # Walk through raw characters, consuming segments where needed.
    # Use while loop so multi-character segments advance correctly.
    off_idx = 0
    seg_idx = 0

    while off_idx < len(offsets):
        si, li = offsets[off_idx]
        ch = flat_raw[off_idx]

        if _PUNCT_RE.match(ch):
            # Punctuation → borrow timing from adjacent segment
            t = 0.0
            if sections[si][li]:
                t = sections[si][li][-1][1]
            elif seg_idx < len(segments):
                t = segments[seg_idx].start_time
            sections[si][li].append((ch, t))
            off_idx += 1
            continue

        # Non-punctuation → consume one segment from aligner
        if seg_idx >= len(segments):
            break

        seg = segments[seg_idx]
        seg_text = seg.text
        seg_start = seg.start_time

        end = off_idx + len(seg_text)
        while off_idx < end and off_idx < len(offsets):
            ch_raw = flat_raw[off_idx]
            osi, oli = offsets[off_idx]
            sections[osi][oli].append((ch_raw, seg_start))
            off_idx += 1

        seg_idx += 1

    # Convert to ordered list-of-lists
    result = []
    for si in sorted(sections):
        sec_lines = []
        for li in sorted(sections[si]):
            sec_lines.append(sections[si][li])
        result.append(sec_lines)

    return result


# ═══════════════════════════════════════════════════════════
#  Output generators
# ═══════════════════════════════════════════════════════════

def generate_lrc(segments, output_path: str, title: str = "", artist: str = ""):
    """Write a simple word-level LRC file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"[ti:{title or '歌曲名称'}]\n")
        f.write(f"[ar:{artist or '歌手'}]\n\n")
        for seg in segments:
            start = seg.start_time
            mm = int(start // 60)
            ss = start % 60
            f.write(f"[{mm:02d}:{ss:05.2f}]{seg.text}\n")


def generate_lrc_from_sections(sections, output_path: str, title: str = "",
                                artist: str = ""):
    """Write character-level LRC from structured sections (post-refinement)."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"[ti:{title or '歌曲名称'}]\n")
        f.write(f"[ar:{artist or '歌手'}]\n\n")
        for sec in sections:
            for line in sec:
                for ch, t in line:
                    mm = int(t // 60)
                    ss = t % 60
                    f.write(f"[{mm:02d}:{ss:05.2f}]{ch}\n")


def _align_section(model, audio_crop, sr, crop_start, sec_lines_raw, language):
    """
    Align one lyrics section on cropped audio.
    Returns result_lines in structured format.
    """
    sec_chars = []
    for li, line_str in enumerate(sec_lines_raw):
        for ch in line_str:
            sec_chars.append((ch, li))

    clean_text = ''.join(ch for ch, _ in sec_chars
                         if not _PUNCT_RE.match(ch))
    if not clean_text:
        return None

    sec_results = model.align(
        audio=(audio_crop, sr),
        text=clean_text,
        language=language,
    )
    sec_segments = sec_results[0]

    result_lines = [[] for _ in sec_lines_raw]
    char_idx = 0
    seg_idx = 0

    while char_idx < len(sec_chars):
        ch, li = sec_chars[char_idx]

        if _PUNCT_RE.match(ch):
            t = result_lines[li][-1][1] if result_lines[li] else crop_start
            result_lines[li].append((ch, t))
            char_idx += 1
            continue

        if seg_idx >= len(sec_segments):
            t = result_lines[li][-1][1] if result_lines[li] else crop_start
            result_lines[li].append((ch, t))
            char_idx += 1
            continue

        seg = sec_segments[seg_idx]
        global_t = crop_start + seg.start_time

        for _ in seg.text:
            if char_idx < len(sec_chars):
                ch2, li2 = sec_chars[char_idx]
                result_lines[li2].append((ch2, global_t))
                char_idx += 1

        seg_idx += 1

    return result_lines


def _enforce_monotonic(sections):
    """Ensure sections appear in time order."""
    for si in range(1, len(sections)):
        prev = sections[si - 1]
        curr = sections[si]
        if not prev or not curr or not prev[-1] or not curr[0]:
            continue
        prev_end = prev[-1][-1][1]
        curr_start = curr[0][0][1]
        if curr_start < prev_end:
            gap = prev_end - curr_start + 0.5
            print(f"  [refine] ⚠ 段落 {si + 1} 时序超前, 后移 {gap:.1f}s")
            for line in curr:
                for i in range(len(line)):
                    line[i] = (line[i][0], line[i][1] + gap)


def refine_by_sections(model, audio, sr, sections, flat_clean, flat_raw,
                        offsets, language, verbose=False):
    """
    Two-pass alignment using rough-alignment gap detection.

    Pass 1: full-text alignment → rough per-section boundaries.
            Gaps between adjacent sections in the rough output reveal
            where the real section boundaries are — even though absolute
            timestamps may drift, the relative gap is still detectable.

    Pass 2: for each section, crop audio using the gap-proportioned
            window and re-align independently.
    """
    total_dur = len(audio) / sr

    # ── Pass 1: rough full-text alignment ──
    print("  [refine] 第1遍: 全文粗对齐 …")
    results = model.align(
        audio=(audio, sr),
        text=flat_clean,
        language=language,
    )
    rough_segments = results[0]
    rough = map_segments_to_sections(
        rough_segments, offsets, flat_clean, flat_raw)

    if verbose:
        print(f"\n  ┌─ 粗对齐段落总览 ─────────────────────────────")
        for si, sec in enumerate(rough):
            if not sec:
                print(f"  │ 段落{si+1}: (空)")
                continue
            t0 = sec[0][0][1] if sec and sec[0] else 0
            t1 = sec[-1][-1][1] if sec and sec[-1] else 0
            txt = ''.join(ch for line in sec for ch, _ in line)
            n_chars = sum(len(line) for line in sec)
            print(f"  │ 段落{si+1}: {t0:7.2f}s – {t1:7.2f}s  "
                  f"({t1-t0:5.1f}s, {n_chars:3d}字)  "
                  f"{txt[:30]}{'…' if len(txt) > 30 else ''}")
        print(f"  └──────────────────────────────────────────\n")

    # ── Compute inter-section gaps from rough alignment ──
    gap_after = []
    if verbose:
        print(f"  ┌─ 段间间隔检测 ──────────────────────────────")
    for si in range(len(sections)):
        if si + 1 < len(rough) and rough[si] and rough[si][-1] \
                and rough[si + 1] and rough[si + 1][0]:
            g = rough[si + 1][0][0][1] - rough[si][-1][-1][1]
            g = max(g, 0.0)
            gap_after.append(g)
            if verbose:
                print(f"  │ 段{si+1}→段{si+2}: gap = {rough[si+1][0][0][1]:.2f}"
                      f" - {rough[si][-1][-1][1]:.2f} = {g:.2f}s")
        else:
            gap_after.append(5.0)
            if verbose:
                print(f"  │ 段{si+1}: (末段/缺失, fallback 5.0s)")
    if verbose:
        print(f"  └──────────────────────────────────────────\n")

    if any(g > 1.0 for g in gap_after):
        big_gaps = [f"{g:.1f}s" for g in gap_after if g > 1.0]
        print(f"  [refine] 检测到大间隔: {', '.join(big_gaps)}")

    # ── Pass 2: per-section fine alignment ──
    fine = []
    for si, sec_lines_raw in enumerate(sections):
        if si >= len(rough) or not rough[si] or not rough[si][0]:
            fine.append([])
            continue

        sec = rough[si]
        start_a = sec[0][0][1]          # rough first character
        end_a = sec[-1][-1][1]          # rough last character

        # Next section's rough start — upper bound for this window
        if si + 1 < len(rough) and rough[si + 1] and rough[si + 1][0]:
            next_a = rough[si + 1][0][0][1]
        else:
            next_a = total_dur

        # Window: extend into the gap AFTER the section to absorb drift
        # and trailing notes, but never reach the next section's rough start.
        # Backward pad is minimal (0.5s) to avoid eating previous section's audio.
        crop_start = max(0.0, start_a - 0.5)

        if si < len(sections) - 1:
            # Non-last: extend half the gap, min 2s, cap before next_a
            crop_end = min(end_a + max(gap_after[si] * 0.5, 2.0),
                           next_a - 0.5)
        else:
            crop_end = min(total_dur, end_a + 8.0)

        if verbose:
            print(f"  ┌─ 段落{si+1}/{len(sections)} 窗口计算 ─────"
                  f"────────────────────")
            print(f"  │ rough:  {start_a:.2f}s – {end_a:.2f}s  "
                  f"({end_a - start_a:.1f}s)")
            print(f"  │ next_a: {next_a:.2f}s  |  gap: {gap_after[si]:.2f}s")
            print(f"  │ crop_start: max(0, {start_a:.2f}-0.5) = {crop_start:.2f}")
            if si < len(sections) - 1:
                print(f"  │ crop_end:   min({end_a:.2f}+max(gap×0.5,2), "
                      f"{next_a:.2f}-0.5)")
                print(f"  │           = min({end_a:.2f}+"
                      f"{max(gap_after[si]*0.5, 2.0):.1f}, "
                      f"{next_a - 0.5:.2f})")
            else:
                print(f"  │ crop_end:   min(total, {end_a:.2f}+8.0) = "
                      f"{min(total_dur, end_a + 8.0):.2f}")
            print(f"  │ crop_end = {crop_end:.2f}")
            print(f"  │ 窗口时长: {crop_end - crop_start:.1f}s  "
                  f"(rough时长: {end_a - start_a:.1f}s)")

        start_s = int(crop_start * sr)
        end_s = int(crop_end * sr)
        audio_crop = audio[start_s:end_s]

        result_lines = _align_section(
            model, audio_crop, sr, crop_start,
            sec_lines_raw, language)

        if result_lines is None:
            if verbose:
                print(f"  │ ✗ 无有效文本，跳过")
                print(f"  └──────────────────────────────────────"
                      f"──────────\n")
            fine.append([])
            continue

        if result_lines and result_lines[0]:
            t0 = result_lines[0][0][1]
            t1 = result_lines[-1][-1][1]
            delta = t0 - start_a
            txt = ''.join(ch for line in sections[si] for ch in line)
            print(f"  [refine] 段落{si + 1}/{len(sections)}: "
                  f"{t0:.1f}s – {t1:.1f}s "
                  f"(gap={gap_after[si]:.1f}s"
                  f"{f', 漂移Δ={delta:+.1f}s' if abs(delta) > 1.0 else ''})")
            if verbose:
                print(f"  │ refine: {t0:.2f}s – {t1:.2f}s  "
                      f"({t1 - t0:.1f}s)"
                      f"{f'  Δ首字={delta:+.1f}s' if abs(delta) > 0.3 else ''}")
                print(f"  │ 歌词: {txt[:50]}{'…' if len(txt) > 50 else ''}")
                print(f"  └──────────────────────────────────────"
                      f"──────────\n")

        fine.append(result_lines)

    _enforce_monotonic(fine)
    return fine


def generate_json(sections, output_path: str, title: str = "", artist: str = ""):
    """
    Write structured JSON that make_karaoke.py can consume directly.

    Format:
    {
      "title": "...",
      "artist": "...",
      "sections": [
        [  // section 0
          [{"text": "三", "start": 1.92}, {"text": "月", "start": 2.10}, ...],
          [{"text": "你", "start": 3.50}, ...]
        ],
        ...  // more sections
      ]
    }
    """
    data = {
        "title": title,
        "artist": artist,
        "sections": [
            [
                [{"text": ch, "start": t} for ch, t in line]
                for line in sec
            ]
            for sec in sections
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Generate LRC + structured JSON from audio + lyrics"
    )
    ap.add_argument("--audio", required=True,
                    help="Audio file path (recommend vocal-separated)")
    ap.add_argument("--lyrics", default=None,
                    help="Lyrics text directly on command line (use \\\\n for newlines)")
    ap.add_argument("--lyrics-file", default=None,
                    help="Lyrics text file (blank lines = section breaks)")
    ap.add_argument("--output", default="karaoke.lrc",
                    help="Output LRC file path")
    ap.add_argument("--json-output", default=None,
                    help="Output structured JSON path (default: <output>.json)")
    ap.add_argument("--title", default="", help="Song title")
    ap.add_argument("--artist", default="", help="Artist name")
    ap.add_argument("--language", default="Chinese",
                    help="Language of the lyrics")
    ap.add_argument("--model",
                    default="/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B",
                    help="Path to Qwen3ForcedAligner model")
    ap.add_argument("--device", default="cuda:0",
                    help="Device (cuda:0 or cpu)")
    ap.add_argument("--char-timestamps", action="store_true",
                    help="Return per-character timestamps instead of per-word")
    ap.add_argument("--refine", action="store_true", default=True,
                    help="Enable two-pass section refinement (default: on)")
    ap.add_argument("--no-refine", action="store_false", dest="refine",
                    help="Disable section refinement (single-pass only)")
    ap.add_argument("--verbose", action="store_true",
                    help="Show detailed alignment debug info")
    args = ap.parse_args()

    # ── Resolve lyrics ──
    if args.lyrics is not None:
        lyrics_raw = args.lyrics.replace("\\n", "\n")
        lyrics_for_aligner = strip_punct(lyrics_raw)
        use_structure = False
    elif args.lyrics_file:
        if not os.path.exists(args.lyrics_file):
            print(f"✗ 找不到歌词文件: {args.lyrics_file}", file=sys.stderr)
            sys.exit(1)
        print(f"[tolrc] 解析歌词文件: {args.lyrics_file}")
        sections, lyrics_for_aligner, lyrics_raw, offsets = parse_lyrics_file(args.lyrics_file)
        use_structure = True
        title = args.title or os.path.splitext(os.path.basename(args.lyrics_file))[0]
        artist = args.artist or ""
        print(f"      {len(sections)} 个段落, "
              f"{sum(len(s) for s in sections)} 行, "
              f"{len(lyrics_for_aligner)} 字符 (去标点)")
    else:
        print("✗ 必须提供 --lyrics 或 --lyrics-file", file=sys.stderr)
        sys.exit(1)

    if not lyrics_for_aligner:
        print("✗ 歌词内容为空", file=sys.stderr)
        sys.exit(1)

    # ── Load model & audio ──
    print(f"[tolrc] 加载模型: {args.model}")
    model = load_model(args.model, args.device)

    print(f"[tolrc] 读取音频: {args.audio}")
    audio, sr = read_audio(args.audio)

    # ── Run forced alignment ──
    use_refine = use_structure and args.refine and len(sections) > 1

    # Compute JSON output path
    json_path = args.json_output
    if not json_path and use_structure:
        json_path = os.path.splitext(args.output)[0] + ".karaoke.json"

    if use_refine:
        # ── Two-pass: rough full alignment + per-section refinement ──
        print("[tolrc] 按段落分段精对齐 …")
        structured = refine_by_sections(
            model, audio, sr, sections,
            lyrics_for_aligner, lyrics_raw, offsets, args.language,
            verbose=args.verbose)

        generate_json(structured, json_path,
                      title=args.title, artist=args.artist)
        print(f"  ✓ JSON → {json_path}")

        generate_lrc_from_sections(structured, args.output,
                                   title=args.title, artist=args.artist)
        print(f"  ✓ LRC  → {args.output}")

    else:
        # ── Single-pass alignment ──
        print(f"[tolrc] 对齐中 (语言: {args.language}, "
              f"{'字级' if args.char_timestamps else '词级'}) …")
        results = model.align(
            audio=(audio, sr),
            text=lyrics_for_aligner,
            language=args.language,
            #return_char_timestamps=args.char_timestamps,
        )
        segments = results[0]
        print(f"[tolrc] 对齐完成，共 {len(segments)} 个片段")

        if use_structure:
            if args.refine and len(sections) <= 1:
                print("[tolrc] (仅 1 个段落，无需 refine)")
            print("[tolrc] 映射到歌词结构 …")
            structured = map_segments_to_sections(
                segments, offsets, lyrics_for_aligner, lyrics_raw)
            generate_json(structured, json_path,
                          title=args.title, artist=args.artist)
            print(f"  ✓ JSON → {json_path}")

        generate_lrc(segments, args.output,
                     title=args.title, artist=args.artist)
        print(f"  ✓ LRC  → {args.output}")


if __name__ == "__main__":
    main()
