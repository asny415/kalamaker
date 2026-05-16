#!/usr/bin/env python3
"""
Generate LRC file from audio + lyrics text using Qwen3ForcedAligner.

Usage:
    # From lyrics text directly
    python3 tolrc.py --audio vocals.mp3 --lyrics "我愿去..." --output karaoke.lrc

    # From lyrics file
    python3 tolrc.py --audio vocals.mp3 --lyrics-file lyrics.txt --output karaoke.lrc

    # With title/artist
    python3 tolrc.py --audio vocals.mp3 --lyrics "我愿去..." --title "思念观世音" --artist "李志"
"""

import argparse
import sys
import torch
import soundfile as sf
import numpy as np
from qwen_asr import Qwen3ForcedAligner


def load_model(model_path: str = "/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B",
               device: str = "cuda:0"):
    """Load the forced alignment model."""
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3ForcedAligner.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
    )
    return model


def read_audio(audio_path: str):
    """Read audio file, return (samples, sample_rate) as mono."""
    audio, sr = sf.read(audio_path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    return audio, sr


def generate_lrc(segments, output_path: str, title: str = "", artist: str = ""):
    """Write LRC file from alignment segments."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"[ti:{title or '歌曲名称'}]\n")
        f.write(f"[ar:{artist or '歌手'}]\n\n")
        for seg in segments:
            start = seg.start_time
            mm = int(start // 60)
            ss = start % 60
            f.write(f"[{mm:02d}:{ss:05.2f}]{seg.text}\n")


def main():
    ap = argparse.ArgumentParser(
        description="Generate LRC file from audio + lyrics using Qwen3ForcedAligner"
    )
    ap.add_argument("--audio", required=True, help="Path to audio file (recommend vocal-separated)")
    ap.add_argument("--lyrics", default=None, help="Lyrics text directly on command line")
    ap.add_argument("--lyrics-file", default=None, help="Path to lyrics text file")
    ap.add_argument("--output", default="karaoke.lrc", help="Output LRC file path")
    ap.add_argument("--title", default="", help="Song title")
    ap.add_argument("--artist", default="", help="Artist name")
    ap.add_argument("--language", default="Chinese", help="Language of the lyrics")
    ap.add_argument("--model", default="/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B",
                    help="Path to Qwen3ForcedAligner model")
    ap.add_argument("--device", default="cuda:0", help="Device (cuda:0 or cpu)")
    ap.add_argument("--char-timestamps", action="store_true",
                    help="Return per-character timestamps instead of per-word")
    args = ap.parse_args()

    # Resolve lyrics
    if args.lyrics:
        lyrics = args.lyrics
    elif args.lyrics_file:
        with open(args.lyrics_file, "r", encoding="utf-8") as f:
            lyrics = f.read().strip()
    else:
        print("✗ 必须提供 --lyrics 或 --lyrics-file", file=sys.stderr)
        sys.exit(1)

    if not lyrics:
        print("✗ 歌词内容为空", file=sys.stderr)
        sys.exit(1)

    print(f"[tolrc] 加载模型: {args.model}")
    model = load_model(args.model, args.device)

    print(f"[tolrc] 读取音频: {args.audio}")
    audio, sr = read_audio(args.audio)

    print(f"[tolrc] 对齐中 (语言: {args.language}) …")
    results = model.align(
        audio=(audio, sr),
        text=lyrics,
        language=args.language,
        #return_char_timestamps=args.char_timestamps,
    )

    segments = results[0]
    print(f"[tolrc] 对齐完成，共 {len(segments)} 个片段")

    generate_lrc(segments, args.output, args.title, args.artist)
    print(f"  ✓ LRC → {args.output}")


if __name__ == "__main__":
    main()
