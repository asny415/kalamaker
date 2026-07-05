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
import torchaudio
from qwen_asr import Qwen3ForcedAligner
from silero_vad import load_silero_vad, get_speech_timestamps


# ── Punctuation stripped from text sent to aligner (for cleaner results) ──
_PUNCT_RE = re.compile(r'[\s，。！？、：；…—""''《》【】（）·～~]+')
#_PUNCT_RE = re.compile(r'[，。！？、：；…—""''《》【】（）·～~\s]+')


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
#  VAD — silero-vad voice activity detection + gap tracking
# ═══════════════════════════════════════════════════════════

_silero_vad_model = None

def _get_silero_vad():
    global _silero_vad_model
    if _silero_vad_model is None:
        _silero_vad_model = load_silero_vad()
    return _silero_vad_model


def vad_detect(audio: np.ndarray, sr: int,
               threshold: float = 0.5,
               min_speech_duration_ms: int = 500,
               min_silence_duration_ms: int = 500,
               speech_pad_ms: int = 100):
    """
    Detect speech segments via silero-vad.

    Returns list of (start_sec, end_sec) in original audio timeline.
    """
    audio_tensor = torch.from_numpy(audio.copy()).float()
    orig_sr = sr

    if sr != 16000:
        if sr % 16000 == 0:
            step = sr // 16000
            audio_tensor = audio_tensor[::step]
            sr = 16000
        else:
            audio_tensor = torchaudio.functional.resample(
                audio_tensor, sr, 16000)
            sr = 16000

    model = _get_silero_vad()

    speeches = get_speech_timestamps(
        audio_tensor,
        model,
        threshold=threshold,
        sampling_rate=sr,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=True,
    )

    segments = [(s['start'], min(s['end'], len(audio) / orig_sr))
                for s in speeches]
    return segments


class VADTracker:
    """
    Removes silent gaps from audio and maps timestamps between
    the trimmed timeline and the original timeline.
    """

    def __init__(self, audio: np.ndarray, sr: int,
                 segments: list = None,
                 threshold: float = 0.5,
                 min_speech_duration_ms: int = 500,
                 min_silence_duration_ms: int = 500,
                 speech_pad_ms: int = 100):
        self.sr = sr
        self.original_duration = len(audio) / sr

        if segments is None:
            segments = vad_detect(
                audio, sr,
                threshold=threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                min_silence_duration_ms=min_silence_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )

        self.segments = segments
        self._build_trimmed(audio)
        self._build_cumulative()

    def _build_trimmed(self, audio: np.ndarray):
        if not self.segments:
            self.trimmed_audio = audio
            self.trim_dur = len(audio) / self.sr
            return
        chunks = []
        for s, e in self.segments:
            s_samp = max(0, int(s * self.sr))
            e_samp = min(len(audio), int(e * self.sr))
            if e_samp > s_samp:
                chunks.append(audio[s_samp:e_samp])
        if chunks:
            self.trimmed_audio = np.concatenate(chunks)
            self.trim_dur = len(self.trimmed_audio) / self.sr
        else:
            self.trimmed_audio = audio
            self.trim_dur = len(audio) / self.sr

    def _build_cumulative(self):
        self._cum = [0.0]
        for s, e in self.segments:
            self._cum.append(self._cum[-1] + (e - s))

    @property
    def num_segments(self) -> int:
        return len(self.segments)

    def to_original_time(self, trimmed_t: float) -> float:
        """Map a timestamp from trimmed timeline to original timeline."""
        if not self.segments:
            return trimmed_t
        for i, (seg_s, seg_e) in enumerate(self.segments):
            seg_dur = seg_e - seg_s
            if trimmed_t <= self._cum[i] + seg_dur + 1e-9:
                offset = trimmed_t - self._cum[i]
                return seg_s + max(0.0, min(offset, seg_dur))
        last_end = self.segments[-1][1]
        beyond = trimmed_t - self._cum[-1]
        return last_end + beyond

    def to_original_boundary(self, trimmed_t: float, prefer_end: bool = False) -> float:
        """Map boundary timestamp, snapping to gap edges when timestamp falls
        in a removed gap region."""
        if not self.segments:
            return trimmed_t
        for i, (seg_s, seg_e) in enumerate(self.segments):
            seg_dur = seg_e - seg_s
            seg_trim_end = self._cum[i] + seg_dur
            if trimmed_t <= seg_trim_end + 1e-9:
                offset = trimmed_t - self._cum[i]
                if offset >= -1e-9 and offset <= seg_dur + 1e-9:
                    return seg_s + max(0.0, min(offset, seg_dur))
                return seg_s
            if i + 1 < len(self.segments):
                next_seg_start = self.segments[i + 1][0]
                if trimmed_t < self._cum[i + 1]:
                    if prefer_end:
                        return seg_e
                    else:
                        return next_seg_start
        return self.segments[-1][1] + max(0.0, trimmed_t - self._cum[-1])

    def remap_section_boundaries(self, boundaries: list) -> list:
        """Map per-section (start_trimmed, end_trimmed) to original timeline."""
        result = []
        for t0, t1 in boundaries:
            result.append((
                self.to_original_boundary(t0, prefer_end=False),
                self.to_original_boundary(t1, prefer_end=True),
            ))
        return result

    def print_summary(self):
        print(f"  [VAD] 检测到 {len(self.segments)} 个有声片段:")
        for i, (s, e) in enumerate(self.segments):
            print(f"        #{i+1}: {s:7.2f}s – {e:7.2f}s  ({e-s:.1f}s)")
        total_speech = sum(e - s for s, e in self.segments)
        print(f"        有声总长: {total_speech:.1f}s / "
              f"原始: {self.original_duration:.1f}s  "
              f"(去除了 {self.original_duration - total_speech:.1f}s 空白)")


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

    content = content.replace('\r\n', '\n').replace('\r', '\n')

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

    Key improvements over naive mapping:
    - Multi-character segments: interpolate timestamps between start_time / end_time
    - Punctuation within segment range: properly skipped, assigned interpolated time
    - Punctuation outside segments: uses end_time of previous segment (trailing)
      or start_time of next segment (leading) instead of only start_time
    - Segment exhaustion: remaining characters receive last known timestamp
      instead of being silently dropped
    """
    sections = {}
    max_sec = max(s[0] for s in offsets) if offsets else 0
    for si in range(max_sec + 1):
        sections[si] = {}
    for si, li in offsets:
        if li not in sections[si]:
            sections[si][li] = []

    off_idx = 0
    seg_idx = 0
    prev_end_time = 0.0

    while off_idx < len(offsets):
        si, li = offsets[off_idx]
        ch = flat_raw[off_idx]

        if _PUNCT_RE.match(ch):
            if sections[si][li]:
                t = prev_end_time
            elif seg_idx < len(segments):
                t = segments[seg_idx].start_time
            else:
                t = prev_end_time
            sections[si][li].append((ch, t))
            off_idx += 1
            continue

        if seg_idx >= len(segments):
            t = prev_end_time
            if sections[si][li]:
                t = max(t, sections[si][li][-1][1])
            sections[si][li].append((ch, t))
            off_idx += 1
            continue

        seg = segments[seg_idx]
        seg_len = len(seg.text)
        seg_start = seg.start_time
        seg_end = seg.end_time
        step = (seg_end - seg_start) / seg_len if seg_len > 1 else 0.0

        end_idx = off_idx
        non_punct = 0
        while non_punct < seg_len and end_idx < len(offsets):
            if not _PUNCT_RE.match(flat_raw[end_idx]):
                non_punct += 1
            end_idx += 1

        char_in_seg = 0
        while off_idx < end_idx and off_idx < len(offsets):
            ch_raw = flat_raw[off_idx]
            osi, oli = offsets[off_idx]

            if _PUNCT_RE.match(ch_raw):
                t = seg_start + char_in_seg * step
            else:
                t = seg_start + char_in_seg * step
                char_in_seg += 1
            sections[osi][oli].append((ch_raw, t))
            off_idx += 1

        prev_end_time = seg_end
        seg_idx += 1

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

    Improvements:
    - Interpolate per-character timestamps within multi-character segments
      using both start_time and end_time from the aligner
    - Properly skip punctuation characters inside segment ranges
    - Use end_time of previous segment for trailing punctuation timing
    - Graceful fallback when segments are exhausted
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
    prev_end_time = crop_start

    while char_idx < len(sec_chars):
        ch, li = sec_chars[char_idx]

        if _PUNCT_RE.match(ch):
            t = prev_end_time
            if result_lines[li]:
                t = max(t, result_lines[li][-1][1])
            result_lines[li].append((ch, t))
            char_idx += 1
            continue

        if seg_idx >= len(sec_segments):
            t = prev_end_time
            if result_lines[li]:
                t = max(t, result_lines[li][-1][1])
            result_lines[li].append((ch, t))
            char_idx += 1
            continue

        seg = sec_segments[seg_idx]
        seg_len = len(seg.text)
        global_start = crop_start + seg.start_time
        global_end = crop_start + seg.end_time
        step = (global_end - global_start) / seg_len if seg_len > 1 else 0.0

        char_in_seg = 0
        while char_in_seg < seg_len and char_idx < len(sec_chars):
            ch2, li2 = sec_chars[char_idx]

            if _PUNCT_RE.match(ch2):
                t = global_start + char_in_seg * step
                result_lines[li2].append((ch2, t))
            else:
                t = global_start + char_in_seg * step
                result_lines[li2].append((ch2, t))
                char_in_seg += 1
            char_idx += 1

        prev_end_time = global_end
        seg_idx += 1

    return result_lines


def _enforce_monotonic(sections, rough_boundaries=None):
    """Ensure timestamps are monotonically non-decreasing within and across sections.

    rough_boundaries: optional list of (start, end) from rough alignment,
    used to clamp sections that drift past their rough boundary.
    """
    if rough_boundaries:
        for si in range(len(sections)):
            if si >= len(rough_boundaries) or not sections[si]:
                continue
            _, rough_end = rough_boundaries[si]
            max_t = rough_end
            if si + 1 < len(rough_boundaries):
                next_rough_start = rough_boundaries[si + 1][0]
                max_t = min(max_t, next_rough_start - 0.1)
            clamped = False
            for line in sections[si]:
                for i in range(len(line)):
                    if line[i][1] > max_t:
                        line[i] = (line[i][0], max_t)
                        clamped = True
            if clamped:
                print(f"  [refine] ⚠ 段落{si+1} 超出粗对齐边界, "
                      f"截断至 {max_t:.1f}s")

    for sec in sections:
        prev_t = 0.0
        for line in sec:
            for i in range(len(line)):
                if line[i][1] < prev_t:
                    line[i] = (line[i][0], prev_t)
                prev_t = line[i][1]

    for si in range(1, len(sections)):
        prev = sections[si - 1]
        curr = sections[si]
        if not prev or not curr or not prev[-1] or not curr[0]:
            continue
        prev_end = prev[-1][-1][1]
        curr_start = curr[0][0][1]
        if curr_start < prev_end:
            gap = prev_end - curr_start + 0.01
            print(f"  [refine] ⚠ 段落 {si + 1} 时序超前, 后移 {gap:.2f}s")
            for line in curr:
                for i in range(len(line)):
                    line[i] = (line[i][0], line[i][1] + gap)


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


def load_aligned_cache(cache_path: str):
    """Load structured alignment data from cache JSON.

    Returns sections in the same format as align_with_asr_guidance():
    [[[(ch, t), ...], ...], ...]  (section → line → char+timestamp)
    """
    with open(cache_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    sections = []
    for sec in data.get('sections', []):
        sec_lines = []
        for line in sec:
            sec_lines.append([(item['text'], item['start']) for item in line])
        sections.append(sec_lines)
    print(f"[tolrc] 从缓存加载对齐结果: {cache_path}")
    print(f"        {len(sections)} 个段落, "
          f"{sum(len(s) for s in sections)} 行")
    return sections


def save_aligned_cache(structured, cache_path: str):
    """Save structured alignment data to cache JSON."""
    data = {
        "sections": [
            [
                [{"text": ch, "start": t} for ch, t in line]
                for line in sec
            ]
            for sec in structured
        ],
    }
    os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[tolrc] 对齐缓存 → {cache_path}")


def save_segment_cache(matches, discarded, line_assembly, segments, sections,
                       sr, total_dur, cache_path: str):
    """Save pre-alignment segmentation data (VAD boundaries + matched lyrics).

    Includes all ASR segments and all lyrics lines:
    - Unmatched ASR segments have empty "lines"
    - Unmatched lyrics are attached to time-appropriate segments via
      interpolation between enclosing matched lines

    Users can edit 'start'/'end' in this file to correct segment boundaries,
    then re-run to get better forced-alignment results without editing per-character
    timestamps.
    """
    seg_records = []

    # ── Matched segments ──
    for seg_indices, matched_indices, _conf in matches:
        first_seg = seg_indices[0]
        last_seg = seg_indices[-1]
        seg_start, _ = segments[first_seg]
        _, seg_end = segments[last_seg]

        lines = []
        for si, li in matched_indices:
            lines.append({
                "section": int(si),
                "line": int(li),
                "text": sections[si][li],
            })

        seg_records.append({
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "lines": lines,
        })

    # ── Unmatched ASR segments (discarded) → empty lines ──
    for seg_idx, _text in discarded:
        seg_start, seg_end = segments[seg_idx]
        seg_records.append({
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "lines": [],
        })

    # ── Unmatched lyrics → insert in (section, line) order ──
    matched_keys = set(line_assembly.keys())
    # Build flat index map for all lyrics lines (natural order)
    flat_keys = []
    for si in range(len(sections)):
        for li in range(len(sections[si])):
            flat_keys.append((si, li))
    key_to_flat = {k: i for i, k in enumerate(flat_keys)}

    # Map each matched line to the index of its segment record
    key_to_seg_idx = {}
    for idx, rec in enumerate(seg_records):
        for line_info in rec["lines"]:
            key_to_seg_idx[(line_info["section"], line_info["line"])] = idx

    if matched_keys and key_to_seg_idx:
        for key in flat_keys:
            if key in matched_keys:
                continue
            # Find closest matched lines before/after by natural order
            fidx = key_to_flat.get(key)
            if fidx is None:
                continue
            before_key = None
            after_key = None
            for mk in matched_keys:
                mfi = key_to_flat.get(mk)
                if mfi is None:
                    continue
                if mfi < fidx:
                    if before_key is None or mfi > key_to_flat.get(before_key, -1):
                        before_key = mk
                elif mfi > fidx:
                    if after_key is None or mfi < key_to_flat.get(after_key, float('inf')):
                        after_key = mk

            # Attach to the closer of the two enclosing matched segments
            if before_key is not None and after_key is not None:
                dist_before = fidx - key_to_flat[before_key]
                dist_after = key_to_flat[after_key] - fidx
                chosen = before_key if dist_before <= dist_after else after_key
            else:
                chosen = before_key or after_key

            if chosen and chosen in key_to_seg_idx:
                seg_idx = key_to_seg_idx[chosen]
            else:
                continue

            seg_records[seg_idx]["lines"].append({
                "section": int(key[0]),
                "line": int(key[1]),
                "text": sections[key[0]][key[1]],
            })

    # ── Sort lines within each segment by (section, line) ──
    for rec in seg_records:
        rec["lines"].sort(key=lambda l: (l["section"], l["line"]))

    # ── Sort segment records by start time (mixed matched + discarded) ──
    seg_records.sort(key=lambda r: r["start"])

    # ── Global order correction ──
    seg_records = _fix_global_line_order(seg_records)

    data = {
        "audio_duration_s": round(total_dur, 3),
        "sample_rate": sr,
        "alignment_segments": seg_records,
    }
    os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[tolrc] 分段边界缓存 → {cache_path}")


def _fix_global_line_order(seg_records: list):
    """Ensure lines across segments (sorted by start time) follow
    monotonic (section, line) order. Moves out-of-place lines backward
    and removes emptied segments. Iterates to convergence."""
    changed = True
    while changed:
        changed = False
        for i in range(len(seg_records) - 1, 0, -1):
            prev = seg_records[i - 1]
            curr = seg_records[i]
            if not curr["lines"]:
                continue
            if not prev["lines"]:
                prev["lines"] = curr["lines"]
                curr["lines"] = []
                changed = True
                continue
            prev_max_key = max((l["section"], l["line"]) for l in prev["lines"])
            to_move = []
            keep = []
            for l in curr["lines"]:
                if (l["section"], l["line"]) <= prev_max_key:
                    to_move.append(l)
                else:
                    keep.append(l)
            if to_move:
                prev["lines"].extend(to_move)
                prev["lines"].sort(key=lambda l: (l["section"], l["line"]))
                curr["lines"] = keep
                curr["lines"].sort(key=lambda l: (l["section"], l["line"]))
                changed = True
        seg_records = [r for r in seg_records if r["lines"]]
    return seg_records


def load_segment_cache(cache_path: str):
    """Load segmentation boundaries from cache.

    Returns list of (start, end, [(section_idx, line_idx, raw_text), ...])
    ready to feed into forced-alignment step.
    """
    with open(cache_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    seg_records = []
    for seg in data.get("alignment_segments", []):
        lines = [{"section": l["section"], "line": l["line"], "text": l["text"]}
                 for l in seg.get("lines", [])]
        lines.sort(key=lambda l: (l["section"], l["line"]))
        seg_records.append({
            "start": seg["start"],
            "end": seg["end"],
            "lines": lines,
        })

    if not seg_records:
        raise ValueError("缓存中没有有效分段")

    # Sort by start time, then fix global line order
    seg_records.sort(key=lambda r: r["start"])
    seg_records = _fix_global_line_order(seg_records)

    seg_list = []
    total_lines = 0
    for rec in seg_records:
        lines = [(l["section"], l["line"], l["text"]) for l in rec["lines"]]
        seg_list.append((rec["start"], rec["end"], lines))
        total_lines += len(lines)

    print(f"[tolrc] 从分段缓存加载: {cache_path}")
    print(f"        {len(seg_list)} 个对齐段, {total_lines} 行歌词")
    return seg_list


def _run_forced_alignment(align_model, audio, sr, segments_data,
                           sections, language, verbose=False):
    """Run forced alignment on each segment (step 4).

    segments_data: list of (start, end, [(si, li, raw_text), ...])
    Returns all_results dict.
    """
    print("[tolrc] 逐段强制对齐 …")
    all_results = {}

    for seg_idx, (seg_start, seg_end, lines) in enumerate(segments_data):
        s_samp = max(0, int(seg_start * sr))
        e_samp = min(len(audio), int(seg_end * sr))
        segment_audio = audio[s_samp:e_samp]
        if len(segment_audio) < sr * 0.1:
            continue

        seg_lines_raw = [text for _, _, text in lines]
        sec_line_keys = [(si, li) for si, li, _ in lines]

        result_lines = _align_section(
            align_model, segment_audio, sr, seg_start,
            seg_lines_raw, language)

        if result_lines is None:
            if verbose:
                raw_preview = ''.join(seg_lines_raw)[:30]
                print(f"  [align] 片段{seg_idx+1}: 对齐失败, 跳过 "
                      f"\"{raw_preview}…\"")
            continue

        for (si, li), line_chars in zip(sec_line_keys, result_lines):
            if si not in all_results:
                all_results[si] = {}
            all_results[si][li] = line_chars

        if verbose:
            t0 = result_lines[0][0][1] if result_lines and result_lines[0] else seg_start
            t1 = (result_lines[-1][-1][1] if result_lines and result_lines[-1]
                  else seg_end)
            raw_preview = ''.join(seg_lines_raw)[:40]
            print(f"  [align] 片段{seg_idx+1} ({seg_start:.1f}s-{seg_end:.1f}s): "
                  f"{t0:.1f}s-{t1:.1f}s "
                  f"({len(lines)}行) "
                  f"\"{raw_preview}{'…' if len(raw_preview)>40 else ''}\"")

    return all_results


def _assemble_structured(all_results, sections):
    """Step 5: build structured sections from all_results dict."""
    print("[tolrc] 组装输出结构 …")
    structured = []
    unmatched_count = 0
    for si in range(len(sections)):
        sec_result = []
        for li in range(len(sections[si])):
            if si in all_results and li in all_results[si]:
                sec_result.append(all_results[si][li])
            else:
                unmatched_count += 1
                sec_result.append([(ch, 0.0) for ch in sections[si][li]])
        structured.append(sec_result)

    if unmatched_count:
        print(f"[tolrc] ⚠ {unmatched_count} 行歌词未匹配到音频片段")

    _enforce_monotonic(structured)
    return structured


# ═══════════════════════════════════════════════════════════
#  ASR-guided alignment — VAD → ASR per segment → lyrics
#  matching → per-sentence forced alignment
# ═══════════════════════════════════════════════════════════

def load_asr_model(model_path: str, device: str = "cuda:0"):
    from qwen_asr import Qwen3ASRModel
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(f"  [ASR] 加载模型: {model_path}")
    return Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )


def transcribe_segments(asr_model, audio, sr, segments, language="Chinese",
                        verbose=False):
    """Run ASR on each VAD segment. Returns [(text, seg_idx), ...]."""
    results = []
    for i, (start_s, end_s) in enumerate(segments):
        s_samp = max(0, int(start_s * sr))
        e_samp = min(len(audio), int(end_s * sr))
        dur = end_s - start_s
        if dur < 0.2:
            if verbose:
                print(f"  [ASR] 片段{i+1}: 过短 ({dur:.1f}s), 跳过")
            continue

        seg_audio = audio[s_samp:e_samp]
        try:
            asr_results = asr_model.transcribe(
                audio=(seg_audio, sr),
                language=language,
            )
            text = asr_results[0].text.strip()
            if text:
                results.append((text, i))
                if verbose:
                    print(f"  [ASR] 片段{i+1} ({start_s:.1f}s-{end_s:.1f}s, "
                          f"{dur:.1f}s): \"{text[:60]}{'…' if len(text)>60 else ''}\"")
            elif verbose:
                print(f"  [ASR] 片段{i+1} ({start_s:.1f}s-{end_s:.1f}s): (空)")
        except Exception as e:
            if verbose:
                print(f"  [ASR] 片段{i+1} 识别异常: {e}")
    return results


def _char_overlap(a: str, b: str) -> float:
    """Fraction of unique characters in 'a' that also appear in 'b'."""
    sa = set(a)
    if not sa:
        return 0.0
    sb = set(b)
    return len(sa & sb) / len(sa)


def _abs_char_overlap(a: str, b: str):
    """Return (ratio, abs_count) of character overlap: a's chars found in b."""
    sa = set(a)
    if not sa:
        return 0.0, 0
    sb = set(b)
    common = sa & sb
    return len(common) / len(sa), len(common)


def match_asr_to_lyrics(asr_outputs, lyrics_lines, verbose=False):
    """
    Multi-pass matching of ASR segments to lyrics lines.

    Pass 1: greedy forward matching (conservative)
    Pass 2: independent noise absorption (each noise segment assigned
            to the match with highest overlap, min 2-char absolute)
    Pass 3: second-chance matching for short discarded segments
            against ALL remaining unmatched lines

    Returns: (refined_matches, line_assembly, discarded)
    """
    asr_dict = {seg_idx: text for text, seg_idx in asr_outputs}
    all_seg_indices = sorted(asr_dict.keys())

    # Build global line index
    line_global = {}
    for gi, (_, si, li, _) in enumerate(lyrics_lines):
        line_global[(si, li)] = gi

    # ── Pass 1: greedy forward matching (conservative) ──
    matches = []  # [[seg_indices], [line_indices], confidence]
    matched_seg_set = set()
    line_assembly = {}  # (si, li) -> [seg_idx, ...]
    line_ptr = 0

    for asr_text, seg_idx in asr_outputs:
        if line_ptr >= len(lyrics_lines):
            break

        best_end = line_ptr
        best_score = 0.0

        max_window = min(len(lyrics_lines) + 1, line_ptr + 4)
        for end in range(line_ptr + 1, max_window):
            candidate = ''.join(lyrics_lines[j][0] for j in range(line_ptr, end))
            fwd = _char_overlap(asr_text, candidate)
            rev = _char_overlap(candidate, asr_text)
            score = fwd * rev
            if score > best_score:
                best_score = score
                best_end = end

        if best_score > 0.05 and best_end > line_ptr:
            matched_indices = [(lyrics_lines[j][1], lyrics_lines[j][2])
                               for j in range(line_ptr, best_end)]
            matches.append(([seg_idx], matched_indices, best_score))
            matched_seg_set.add(seg_idx)
            for si, li in matched_indices:
                line_assembly.setdefault((si, li), []).append(seg_idx)
            if verbose:
                raw_preview = ''.join(lyrics_lines[j][3]
                                      for j in range(line_ptr, best_end))
                print(f"  [match] 片段{seg_idx+1} ASR\"{asr_text[:30]}…\" → "
                      f"行{line_ptr+1}-{best_end} ({best_score:.2f}) "
                      f"\"{raw_preview[:30]}{'…' if len(raw_preview)>30 else ''}\"")
            line_ptr = best_end
        elif verbose:
            print(f"  [match] 片段{seg_idx+1} ASR\"{asr_text[:30]}…\" → "
                  f"无歌词匹配 (最佳分数={best_score:.2f}, 可能为杂音/间奏)")

    if not matches:
        discarded = [(s, asr_dict[s]) for s in all_seg_indices]
        return [], {}, discarded

    # ── Pass 2: independent noise absorption ──
    # Each unmatched ASR segment checks overlap with ALL matches,
    # and is assigned to the best one (if above threshold).
    # Requires ≥2 characters of absolute overlap to prevent
    # single-char false positives.
    if verbose:
        print(f"  [pass2] 尝试吸收 {len(all_seg_indices) - len(matched_seg_set)} 个杂音片段 …")

    absorbed_count = 0
    for seg_idx in all_seg_indices:
        if seg_idx in matched_seg_set:
            continue
        asr_text = asr_dict.get(seg_idx, '')
        if not asr_text:
            continue

        best_match = None  # (match_idx, mode, score)
        best_line_key = None

        for mi, (seg_indices, line_indices, conf) in enumerate(matches):
            # A: same-line absorption (noise continues current last line)
            last_key = line_indices[-1]
            last_gi = line_global.get(last_key)
            if last_gi is not None:
                # 时序约束: 仅吸收时间上邻近的片段
                last_seg = seg_indices[-1]
                if seg_idx > last_seg and seg_idx - last_seg <= 5:
                    ratio, abs_n = _abs_char_overlap(asr_text, lyrics_lines[last_gi][0])
                    if ratio > 0.12 and abs_n >= 2:
                        if best_match is None or ratio > best_match[2]:
                            best_match = (mi, 'same', ratio)
                            best_line_key = last_key

            # B: next-line absorption (noise extends to next unmatched line)
            if last_gi is not None and last_gi + 1 < len(lyrics_lines):
                next_key = (lyrics_lines[last_gi + 1][1], lyrics_lines[last_gi + 1][2])
                # Check if next line is NOT already matched by another group
                already_claimed = any(next_key in m[1] for m in matches)
                if not already_claimed:
                    last_seg = seg_indices[-1]
                    if seg_idx > last_seg and seg_idx - last_seg <= 5:
                        ratio, abs_n = _abs_char_overlap(
                            asr_text, lyrics_lines[last_gi + 1][0])
                        if ratio > 0.12 and abs_n >= 2:
                            score = ratio * 0.95  # slight penalty vs same-line
                            if best_match is None or score > best_match[2]:
                                best_match = (mi, 'next', score)
                                best_line_key = next_key

            # C: prepend to first line (noise before match)
            first_key = line_indices[0]
            first_gi = line_global.get(first_key)
            if first_gi is not None and first_gi > 0:
                prev_key = (lyrics_lines[first_gi - 1][1], lyrics_lines[first_gi - 1][2])
                already_claimed = any(prev_key in m[1] for m in matches)
                if not already_claimed:
                    first_seg = seg_indices[0]
                    if seg_idx < first_seg and first_seg - seg_idx <= 5:
                        ratio, abs_n = _abs_char_overlap(
                            asr_text, lyrics_lines[first_gi - 1][0])
                        if ratio > 0.12 and abs_n >= 2:
                            score = ratio * 0.90  # slight penalty
                            if best_match is None or score > best_match[2]:
                                best_match = (mi, 'prev', score)
                                best_line_key = prev_key

        if best_match is None:
            continue

        mi, mode, score = best_match
        seg_indices, line_indices, conf = matches[mi]

        if mode == 'same':
            seg_indices.append(seg_idx)
            line_assembly.setdefault(best_line_key, []).append(seg_idx)
            if verbose:
                print(f"  [merge] 片段{seg_idx+1} ({asr_text[:20]}…) "
                      f"→ 并入 匹配{mi+1}, 同句 (重叠={score:.2f})")
        elif mode == 'next':
            seg_indices.append(seg_idx)
            line_indices.append(best_line_key)
            line_assembly.setdefault(best_line_key, []).append(seg_idx)
            if verbose:
                print(f"  [merge] 片段{seg_idx+1} ({asr_text[:20]}…) "
                      f"→ 并入 匹配{mi+1}, 扩展行 (重叠={score:.2f})")
        elif mode == 'prev':
            seg_indices.insert(0, seg_idx)
            line_indices.insert(0, best_line_key)
            line_assembly.setdefault(best_line_key, []).insert(0, seg_idx)
            if verbose:
                print(f"  [merge] 片段{seg_idx+1} ({asr_text[:20]}…) "
                      f"→ 前插至 匹配{mi+1} (重叠={score:.2f})")

        matched_seg_set.add(seg_idx)
        absorbed_count += 1

    if verbose and absorbed_count > 0:
        print(f"  [pass2] 吸收了 {absorbed_count} 个杂音片段")

    # ── Pass 3: second-chance for short discarded segments ──
    # Short ASR outputs (< 8 chars) often contain valid lyrics
    # that didn't match the greedy window. Try them against
    # ALL remaining unmatched lyrics lines.
    matched_line_keys = set()
    for _, line_indices, _ in matches:
        for k in line_indices:
            matched_line_keys.add(k)

    second_chance = 0
    for seg_idx in all_seg_indices:
        if seg_idx in matched_seg_set:
            continue
        asr_text = asr_dict.get(seg_idx, '')
        if not asr_text or len(asr_text) > 8:
            continue

        best_key = None
        best_overlap = 0.0
        for gi, (clean, si, li, raw) in enumerate(lyrics_lines):
            key = (si, li)
            if key in matched_line_keys:
                continue
            ratio, abs_n = _abs_char_overlap(asr_text, clean)
            if ratio > 0.08 and ratio > best_overlap:
                best_overlap = ratio
                best_key = key

        if best_key and best_overlap > 0.06:
            matches.append(([seg_idx], [best_key], best_overlap))
            matched_seg_set.add(seg_idx)
            matched_line_keys.add(best_key)
            line_assembly.setdefault(best_key, []).append(seg_idx)
            second_chance += 1
            if verbose:
                raw = [l[3] for l in lyrics_lines if (l[1], l[2]) == best_key][0]
                print(f"  [2nd] 片段{seg_idx+1} ({asr_text[:20]}…) "
                      f"→ 独立匹配 \"{raw[:20]}\" (重叠={best_overlap:.2f})")

    if verbose and second_chance > 0:
        print(f"  [pass3] 二次匹配恢复 {second_chance} 个片段")

    # ── Compute discarded ──
    discarded = [(s, asr_dict[s]) for s in all_seg_indices
                 if s not in matched_seg_set]

    return matches, line_assembly, discarded


def align_with_asr_guidance(align_model, asr_model, audio, sr,
                             sections, flat_clean, flat_raw, offsets,
                             language, verbose=False,
                             vad_asr_cache_path=None,
                             segment_cache_path=None,
                             min_silence_duration_ms: int = 500):
    """
    VAD → ASR per segment → match to lyrics → forced align per segment.

    Steps:
      0. Load VAD+ASR from cache if available
      1. VAD: detect speech segments
      2. ASR: transcribe each segment
      3. Match: map ASR texts to consecutive lyrics lines
      4. Align: forced-align matched segment audio with its lyrics lines
      5. Assemble: build structured output with original-timeline timestamps
    """
    total_dur = len(audio) / sr
    cache_loaded = False
    matches = None

    # ── Try loading segmentation cache (skip VAD/ASR/Matching → run Step 4) ──
    if segment_cache_path and os.path.exists(segment_cache_path):
        try:
            seg_list = load_segment_cache(segment_cache_path)
            print(f"[tolrc] 跳过 VAD/ASR/匹配, 使用分段缓存直接对齐")
            all_results = _run_forced_alignment(
                align_model, audio, sr, seg_list,
                sections, language, verbose=verbose)
            return _assemble_structured(all_results, sections)
        except Exception as e:
            print(f"[tolrc] ⚠ 分段缓存加载失败 ({e}), 重新运行对齐")

    # ── Step 0: try loading from cache ──
    if vad_asr_cache_path and os.path.exists(vad_asr_cache_path):
        try:
            with open(vad_asr_cache_path, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            if (cache.get('audio_duration_s') and
                    abs(cache['audio_duration_s'] - total_dur) < 1.0):
                if 'segments' in cache:
                    # 新版合并格式: segments=[{start, end, text}, ...]
                    segments = []
                    asr_outputs = []
                    for idx, entry in enumerate(cache['segments']):
                        segments.append((entry['start'], entry['end']))
                        if entry.get('text'):
                            asr_outputs.append((entry['text'], idx))
                else:
                    # 旧版分离格式: vad_segments + asr_results
                    segments = [(s, e) for s, e in cache['vad_segments']]
                    asr_outputs = [(r['text'], r['seg_idx'])
                                   for r in cache['asr_results']]
                print(f"[tolrc] 从缓存加载 VAD+ASR: {vad_asr_cache_path}")
                print(f"        VAD 片段: {len(segments)}, "
                      f"ASR 有效: {len(asr_outputs)}")
                cache_loaded = True
        except Exception as e:
            print(f"[tolrc] ⚠ 缓存加载失败 ({e}), 重新运行 VAD+ASR")

    if not cache_loaded:
        # ── Step 1: VAD ──
        vad_tracker = VADTracker(audio, sr,
                                 min_silence_duration_ms=min_silence_duration_ms)
        vad_tracker.print_summary()
        segments = vad_tracker.segments

        # ── Step 2: ASR per segment ──
        print("[tolrc] 逐段 ASR 识别 …")
        asr_outputs = transcribe_segments(
            asr_model, audio, sr, segments, language, verbose=verbose)
        print(f"[tolrc] ASR 有效输出: {len(asr_outputs)}/{len(segments)} 个片段")

        # ── Save cache ──
        if vad_asr_cache_path:
            asr_map = {idx: text for text, idx in asr_outputs}
            seg_entries = []
            for idx, (s, e) in enumerate(segments):
                entry = {
                    'start': round(float(s), 3),
                    'end': round(float(e), 3),
                    'text': asr_map.get(idx, ''),
                }
                seg_entries.append(entry)
            cache_data = {
                'audio_duration_s': total_dur,
                'sample_rate': sr,
                'segments': seg_entries,
            }
            os.makedirs(os.path.dirname(vad_asr_cache_path) or '.', exist_ok=True)
            with open(vad_asr_cache_path, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
            print(f"[tolrc] VAD+ASR 缓存 → {vad_asr_cache_path}")

    # ── Step 3: Match ASR to lyrics ──
    lyrics_lines = []
    for si, lines in enumerate(sections):
        for li, line in enumerate(lines):
            lyrics_lines.append((strip_punct(line), si, li, line))

    if verbose:
        print(f"\n  ┌─ ASR → 歌词 逐段匹配 ─────────────────────────")
    matches, line_assembly, discarded = match_asr_to_lyrics(
        asr_outputs, lyrics_lines, verbose=verbose)
    if verbose:
        print(f"  └──────────────────────────────────────────")
    print(f"[tolrc] 匹配成功: {len(matches)} 组 (覆盖 "
          f"{sum(len(m[1]) for m in matches)} 行歌词)")

    # ── Save segmentation cache (pre-alignment) ──
    if segment_cache_path:
        save_segment_cache(matches, discarded, line_assembly, segments,
                           sections, sr, total_dur,
                           segment_cache_path)

    # ── Verbose: assembly summary ──
    if verbose and (line_assembly or discarded):
        print(f"\n  ┌─ 最终歌词←ASR句 归属总览 ───────────────────")
        asr_dict = {seg_idx: text for text, seg_idx in asr_outputs}
        for si in range(len(sections)):
            for li in range(len(sections[si])):
                key = (si, li)
                raw = sections[si][li]
                segs = line_assembly.get(key, [])
                if segs:
                    seg_labels = [f"#{s+1}" for s in segs]
                    seg_texts = [asr_dict.get(s, '?')[:20] for s in segs]
                    details = ', '.join(
                        f"#{s+1}\"{t}\"" for s, t in zip(segs, seg_texts))
                    print(f"  │ 行{si+1}.{li+1} \"{raw[:25]}{'…' if len(raw)>25 else ''}\""
                          f" ← {details}")
                else:
                    print(f"  │ 行{si+1}.{li+1} \"{raw[:25]}{'…' if len(raw)>25 else ''}\""
                          f" ← (未匹配)")
        if discarded:
            print(f"  ├─ 放弃的ASR句 ({len(discarded)}):")
            for seg_idx, text in discarded:
                print(f"  │  #{seg_idx+1} \"{text[:40]}{'…' if len(text)>40 else ''}\"")
        print(f"  └──────────────────────────────────────────\n")

    # ── Step 4: Forced alignment per matched segment ──
    # Build segments_data from matches + VAD segments
    segments_data = []
    for seg_indices, matched_indices, _conf in matches:
        first_seg = seg_indices[0]
        last_seg = seg_indices[-1]
        seg_start, _ = segments[first_seg]
        _, seg_end = segments[last_seg]
        lines = [(si, li, sections[si][li]) for si, li in matched_indices]
        segments_data.append((seg_start, seg_end, lines))

    all_results = _run_forced_alignment(
        align_model, audio, sr, segments_data,
        sections, language, verbose=verbose)

    return _assemble_structured(all_results, sections)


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
    ap.add_argument("--verbose", action="store_true",
                    help="Show detailed alignment debug info")
    ap.add_argument("--asr-model",
                    default="/home/wwq/develope/jetson-containers/data/models/Qwen3-ASR-1.7B",
                    help="Path to Qwen3-ASR model (for segment transcription)")
    ap.add_argument("--no-asr", action="store_true",
                    help="Disable ASR-guided alignment (use VAD+align only)")
    ap.add_argument("--cache", default=None,
                    help="VAD+ASR 缓存路径 (默认: <output>.vad_asr.json)")
    ap.add_argument("--no-cache", action="store_true",
                    help="Disable VAD+ASR caching")
    ap.add_argument("--force", action="store_true",
                    help="Force re-alignment, ignore existing aligned cache")
    ap.add_argument("--min-silence", type=float, default=0.5,
                    help="VAD 最小静音时长(秒) (默认: 0.5)")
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

    # Compute paths
    json_path = args.json_output
    if not json_path and use_structure:
        json_path = os.path.splitext(args.output)[0] + ".karaoke.json"
    aligned_cache_path = os.path.splitext(args.output)[0] + ".aligned.json"
    segment_cache_path = os.path.splitext(args.output)[0] + ".segments.json"

    # ── Check aligned cache (final assembled result) ──
    if use_structure and os.path.exists(aligned_cache_path) and not args.force:
        try:
            structured = load_aligned_cache(aligned_cache_path)
            generate_json(structured, json_path,
                          title=args.title, artist=args.artist)
            print(f"  ✓ JSON → {json_path}")
            generate_lrc_from_sections(structured, args.output,
                                       title=args.title, artist=args.artist)
            print(f"  ✓ LRC  → {args.output}")
            return
        except Exception as e:
            print(f"[tolrc] ⚠ 缓存加载失败 ({e}), 重新运行对齐")

    # ── Load model & audio ──
    print(f"[tolrc] 加载对齐模型: {args.model}")
    model = load_model(args.model, args.device)

    print(f"[tolrc] 读取音频: {args.audio}")
    audio, sr = read_audio(args.audio)

    # ── Decide alignment strategy ──
    asr_available = (
        not args.no_asr
        and use_structure
        and os.path.isdir(args.asr_model)
    )

    if asr_available:
        # ═══ ASR-guided alignment ═══
        print("[tolrc] 使用 ASR 引导对齐策略 …")
        asr_model = load_asr_model(args.asr_model, args.device)

        cache_path = None
        if not args.no_cache:
            cache_path = args.cache or (os.path.splitext(args.output)[0] + ".vad_asr.json")

        structured = align_with_asr_guidance(
            model, asr_model, audio, sr,
            sections, lyrics_for_aligner, lyrics_raw, offsets,
            args.language, verbose=args.verbose,
            vad_asr_cache_path=cache_path,
            segment_cache_path=(segment_cache_path if use_structure and not args.force else None),
            min_silence_duration_ms=int(args.min_silence * 1000))

        del asr_model
        torch.cuda.empty_cache()

        if use_structure:
            save_aligned_cache(structured, aligned_cache_path)

        generate_json(structured, json_path,
                      title=args.title, artist=args.artist)
        print(f"  ✓ JSON → {json_path}")

        generate_lrc_from_sections(structured, args.output,
                                   title=args.title, artist=args.artist)
        print(f"  ✓ LRC  → {args.output}")

    else:
        if not use_structure and not args.no_asr:
            print("[tolrc] (无歌词文件, 回退到标准对齐模式)")
        elif args.no_asr:
            print("[tolrc] (--no-asr, 标准对齐模式)")

        # ═══ Standard single-pass alignment ═══
        print(f"[tolrc] 对齐中 (语言: {args.language}) …")
        results = model.align(
            audio=(audio, sr),
            text=lyrics_for_aligner,
            language=args.language,
        )
        segments = results[0]
        print(f"[tolrc] 对齐完成，共 {len(segments)} 个片段")

        if use_structure:
            print("[tolrc] 映射到歌词结构 …")
            structured = map_segments_to_sections(
                segments, offsets, lyrics_for_aligner, lyrics_raw)
            save_aligned_cache(structured, aligned_cache_path)
            generate_json(structured, json_path,
                          title=args.title, artist=args.artist)
            print(f"  ✓ JSON → {json_path}")

        generate_lrc(segments, args.output,
                     title=args.title, artist=args.artist)
        print(f"  ✓ LRC  → {args.output}")


if __name__ == "__main__":
    main()
