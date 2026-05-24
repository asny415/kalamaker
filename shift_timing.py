#!/usr/bin/env python3
"""Shift all timestamps in an aligned.json cache file by a given offset.

The .aligned.json is the cache that tolrc.py reads to regenerate .karaoke.json.
Shifting this cache ensures timing adjustments persist across re-runs.

Usage:
    python shift_timing.py <song_name> <offset>
    python shift_timing.py <song_name> <offset> -o <output_path>

Examples:
    python shift_timing.py 郭源潮 +1.1         # delay by 1.1s
    python shift_timing.py 郭源潮 -2.15        # advance by 2.15s
    python shift_timing.py 郭源潮 +0.5 -o custom.json
"""

import argparse
import json
import re
import sys
import os
from pathlib import Path


# ── LRC helpers (kept for legacy LRC support) ──

def parse_lrc_time(s):
    m, rest = s.split(":")
    sec, cs = rest.split(".")
    return int(m) * 60 + int(sec) + int(cs) / 100.0


def format_lrc_time(seconds):
    seconds = max(seconds, 0)
    m = int(seconds // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        s += 1
        cs -= 100
        if s >= 60:
            m += 1
            s -= 60
    return f"[{m:02d}:{s:02d}.{cs:02d}]"


def shift_lrc(input_path, output_path, offset):
    results = []
    timestamp_re = re.compile(r"^\[(\d+:\d+\.\d+)\]")
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            m = timestamp_re.match(line)
            if m:
                old_time = m.group(1)
                new_seconds = parse_lrc_time(old_time) + offset
                new_timestamp = format_lrc_time(new_seconds)
                results.append(new_timestamp + line[m.end():] + "\n")
            else:
                results.append(line + "\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(results)
    print(f"LRC written to {output_path}")


# ── JSON (aligned / karaoke) helpers ──

def shift_sections_json(input_path, output_path, offset):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    for section in data.get("sections", []):
        for line in section:
            for char in line:
                char["start"] = round(max(char["start"] + offset, 0), 2)
                count += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"JSON written to {output_path} ({count} timestamps shifted)")


# ── Main ──

def main():
    parser = argparse.ArgumentParser(
        description="Shift timestamps in aligned.json cache by song name")
    parser.add_argument("song", help="Song name (auto-resolves cache/<song>/<song>.aligned.json)")
    parser.add_argument("offset", type=float,
                        help="Time offset in seconds (e.g. +1.1 or -2.15)")
    parser.add_argument("-o", "--output",
                        help="Output path (default: overwrite source file)")
    parser.add_argument("--cache-dir", default=None,
                        help="Cache directory (default: cache/<song>/)")
    parser.add_argument("--lrc", action="store_true",
                        help="Operate on .lrc file instead of .aligned.json")
    parser.add_argument("--karaoke-json", action="store_true",
                        help="Operate on .karaoke.json instead of .aligned.json (legacy mode)")
    args = parser.parse_args()

    song = args.song
    offset = args.offset
    base_dir = Path(__file__).resolve().parent

    if args.cache_dir:
        cache_dir = Path(args.cache_dir)
    else:
        cache_dir = base_dir / "cache" / song

    if args.lrc:
        input_path = cache_dir / f"{song}.lrc"
    elif args.karaoke_json:
        input_path = cache_dir / f"{song}.karaoke.json"
    else:
        input_path = cache_dir / f"{song}.aligned.json"

    if not input_path.exists():
        print(f"✗ 找不到文件: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or str(input_path)

    ext = input_path.suffix
    if ext == ".json":
        shift_sections_json(str(input_path), output_path, offset)
        if not args.output:
            print(f"  (已原地覆盖: {input_path})")
    elif ext == ".lrc":
        shift_lrc(str(input_path), output_path, offset)
    else:
        print(f"✗ 无法识别的文件类型: {ext}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
