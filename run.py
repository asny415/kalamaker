#!/usr/bin/env python3
"""
Karaoke Video Pipeline — one command from MP3 + lyrics to final video.

Steps:
  1. demucs: separate vocals / accompaniment from original MP3
  2. tolrc:  forced alignment → LRC lyric file
  3. make_karaoke: render final MKV karaoke video

Usage:
    # Direct lyrics text
    python3 run.py 思念观世音.mp3 --lyrics "我愿去阿弥陀的极乐世界..." \
        --title "思念观世音" --artist "李志"

    # From lyrics file
    python3 run.py song.mp3 --lyrics-file lyrics.txt \
        --title "My Song" --artist "Singer"

    # Skip demucs if already separated
    python3 run.py song.mp3 --lyrics "..." --skip-demucs
"""

import argparse
import os
import sys
import subprocess
import shutil
from pathlib import Path


# ── Configurable defaults ──
DEMUCS_MODEL = "htdemucs_ft"
DEMUCS_STEMS = 2
FORCED_ALIGNER_MODEL = "/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B"


def run_step(cmd: list, desc: str, check: bool = True):
    """Run a subprocess step with pretty output."""
    print(f"\n{'─' * 50}")
    print(f"  [{desc}]")
    print(f"  {' '.join(cmd)}")
    print(f"{'─' * 50}")
    result = subprocess.run(cmd)
    if check and result.returncode != 0:
        print(f"\n✗ 步骤失败: {desc} (exit code {result.returncode})")
        sys.exit(result.returncode)
    return result


def main():
    ap = argparse.ArgumentParser(
        description="一键生成卡拉OK视频: MP3 + 歌词 → MKV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python3 run.py 思念观世音.mp3 --lyrics-file lyrics.txt --title "思念观世音" --artist "李志"
  python3 run.py song.mp3 --lyrics "歌词第一行\\n歌词第二行" --title "歌名" --artist "歌手"
  python3 run.py song.mp3 --lyrics-file lyrics.txt --skip-demucs
        """,
    )
    ap.add_argument("input", help="原始 MP3 文件路径")
    ap.add_argument("--lyrics", default=None,
                    help="歌词文本（直接在命令行提供，用 \\\\n 分行）")
    ap.add_argument("--lyrics-file", default=None,
                    help="歌词文本文件路径")
    ap.add_argument("--output", default=None,
                    help="输出视频路径（默认: <歌名>.mkv）")
    ap.add_argument("--title", default="",
                    help="歌曲标题")
    ap.add_argument("--artist", default="",
                    help="歌手名")
    ap.add_argument("--language", default="Chinese",
                    help="歌词语言 (默认: Chinese)")
    ap.add_argument("--demucs-model", default=DEMUCS_MODEL,
                    help=f"demucs 模型名 (默认: {DEMUCS_MODEL})")
    ap.add_argument("--aligner-model", default=FORCED_ALIGNER_MODEL,
                    help="Qwen3ForcedAligner 模型路径")
    ap.add_argument("--device", default="cuda:0",
                    help="对齐模型设备 (默认: cuda:0, 无GPU用 cpu)")
    ap.add_argument("--skip-demucs", action="store_true",
                    help="跳过 demucs 分离步骤（假设已有 separated/ 目录）")
    ap.add_argument("--font", default="Noto Sans CJK HK",
                    help="字幕字体")
    ap.add_argument("--font-size", type=int, default=58,
                    help="字幕字号")
    ap.add_argument("--vocal-gain", type=float, default=-6.0,
                    help="导唱轨增益 dB (默认: -6)")
    ap.add_argument("--line-gap", type=float, default=1.0,
                    help="分行间隔秒数 (默认: 1.0)")
    ap.add_argument("--section-gap", type=float, default=5.0,
                    help="分段间隔秒数 (默认: 5.0)")
    ap.add_argument("--resolution", default="1920x1080",
                    help="视频分辨率 (默认: 1920x1080)")
    ap.add_argument("--char-timestamps", action="store_true",
                    help="按字对齐而非按词对齐")
    ap.add_argument("--keep-temp", action="store_true",
                    help="保留中间文件")
    args = ap.parse_args()

    # ── Validate inputs ──
    if not os.path.exists(args.input):
        print(f"✗ 找不到文件: {args.input}")
        sys.exit(1)

    if args.lyrics is not None:
        lyrics_text = args.lyrics.replace("\\n", "\n")
    elif args.lyrics_file:
        if not os.path.exists(args.lyrics_file):
            print(f"✗ 找不到歌词文件: {args.lyrics_file}")
            sys.exit(1)
        with open(args.lyrics_file, "r", encoding="utf-8") as f:
            lyrics_text = f.read().strip()
    else:
        print("✗ 必须提供 --lyrics 或 --lyrics-file")
        sys.exit(1)

    if not lyrics_text:
        print("✗ 歌词内容为空")
        sys.exit(1)

    # ── Compute paths ──
    input_path = Path(args.input).resolve()
    song_name = input_path.stem   # filename without extension
    base_dir = input_path.parent

    demucs_out_dir = base_dir / "separated" / args.demucs_model / song_name
    vocal_path = demucs_out_dir / "vocals.mp3"
    accomp_path = demucs_out_dir / "no_vocals.mp3"

    lrc_path = base_dir / f"{song_name}.lrc"
    output_path = args.output or (base_dir / f"{song_name}.mkv")
    output_path = Path(output_path)

    # temp lyrics file (need file for tolrc to read)
    tmp_lyrics = base_dir / f".tmp_{song_name}_lyrics.txt"

    print("╔══════════════════════════════════════╗")
    print("║      Karaoke Video Pipeline          ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  输入:  {input_path.name}")
    print(f"║  歌名:  {args.title or song_name}")
    print(f"║  歌手:  {args.artist or '(未指定)'}")
    print(f"║  歌词:  {len(lyrics_text)} 字符")
    print(f"║  输出:  {output_path}")
    print("╚══════════════════════════════════════╝")

    # ── Save temp lyrics file ──
    with open(tmp_lyrics, "w", encoding="utf-8") as f:
        f.write(lyrics_text)

    try:
        # ═══════════════════════════════════════════
        # Step 1: demucs — separate vocals/accomp
        # ═══════════════════════════════════════════
        if args.skip_demucs:
            if vocal_path.exists() and accomp_path.exists():
                print(f"\n[1/3] ⏭  跳过 demucs (已找到分离文件)")
            else:
                print(f"\n✗ --skip-demucs 但找不到分离文件:")
                print(f"   {vocal_path}")
                print(f"   {accomp_path}")
                sys.exit(1)
        else:
            if vocal_path.exists() and accomp_path.exists():
                print(f"\n[1/3] ⏭  已存在分离文件，跳过 demucs")
            else:
                run_step(
                    ["demucs", "--two-stems=vocals", "--mp3",
                     "-n", args.demucs_model, str(input_path)],
                    "Step 1/3: demucs 分离人声/伴奏"
                )

            if not vocal_path.exists() or not accomp_path.exists():
                print(f"\n✗ demucs 输出文件缺失")
                print(f"   期望: {vocal_path}")
                print(f"   期望: {accomp_path}")
                sys.exit(1)
            print(f"  ✓ vocals → {vocal_path}")
            print(f"  ✓ accomp → {accomp_path}")

        # ═══════════════════════════════════════════
        # Step 2: tolrc — forced alignment → LRC
        # ═══════════════════════════════════════════
        tolrc_cmd = [
            sys.executable, str(base_dir / "tolrc.py"),
            "--audio", str(vocal_path),
            "--lyrics-file", str(tmp_lyrics),
            "--output", str(lrc_path),
            "--language", args.language,
            "--model", args.aligner_model,
            "--device", args.device,
        ]
        if args.title:
            tolrc_cmd.extend(["--title", args.title])
        if args.artist:
            tolrc_cmd.extend(["--artist", args.artist])
        if args.char_timestamps:
            tolrc_cmd.append("--char-timestamps")

        run_step(tolrc_cmd, "Step 2/3: tolrc 生成 LRC 歌词")
        print(f"  ✓ LRC → {lrc_path}")

        # ═══════════════════════════════════════════
        # Step 3: make_karaoke — render video
        # ═══════════════════════════════════════════
        karaoke_cmd = [
            sys.executable, str(base_dir / "make_karaoke.py"),
            "--lrc", str(lrc_path),
            "--vocal", str(input_path),       # 原曲作为导唱轨
            "--accomp", str(accomp_path),     # 分离的伴奏
            "--output", str(output_path),
            "--title", args.title or song_name,
            "--artist", args.artist or "未知",
            "--font", args.font,
            "--font-size", str(args.font_size),
            "--vocal-gain", str(args.vocal_gain),
            "--line-gap", str(args.line_gap),
            "--section-gap", str(args.section_gap),
            "--resolution", args.resolution,
        ]
        if args.keep_temp:
            karaoke_cmd.append("--keep-temp")

        run_step(karaoke_cmd, "Step 3/3: make_karaoke 渲染视频")

        # ── Done ──
        print(f"\n{'═' * 50}")
        print(f"  ✓ 完成! 输出文件: {output_path}")
        if output_path.exists():
            sz = output_path.stat().st_size / (1024 * 1024)
            print(f"    大小: {sz:.1f} MB")
        print(f"{'═' * 50}")

    except KeyboardInterrupt:
        print("\n\n⚠ 用户中断")
        sys.exit(130)
    finally:
        # Cleanup temp lyrics
        if tmp_lyrics.exists():
            tmp_lyrics.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
