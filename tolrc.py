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

    # ── Generate outputs ──
    json_path = args.json_output
    if not json_path and use_structure:
        json_path = os.path.splitext(args.output)[0] + ".karaoke.json"

    if use_structure:
        print(f"[tolrc] 映射到歌词结构 …")
        structured = map_segments_to_sections(segments, offsets,
                                              lyrics_for_aligner, lyrics_raw)
        generate_json(structured, json_path,
                      title=args.title, artist=args.artist)
        print(f"  ✓ JSON → {json_path}")

    # Always generate simple LRC (backward compat)
    generate_lrc(segments, args.output, title=args.title, artist=args.artist)
    print(f"  ✓ LRC  → {args.output}")


if __name__ == "__main__":
    main()
