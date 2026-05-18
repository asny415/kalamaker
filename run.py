#!/usr/bin/env python3
"""
Karaoke Video Pipeline — one command from MP3 + lyrics file → dual-audio MKV.

Steps:
  1. audio-separator: separate vocals / accompaniment from original MP3
  2. tolrc:  forced alignment → LRC + structured JSON (respects lyrics structure)
  3. make_karaoke: render MKV with dual audio tracks (伴唱 + 原唱)

Audio tracks in output MKV:
  - Track 1 (default): Accompaniment only (no_vocals.mp3 from audio-separator)
  - Track 2:           Original full mix (the input MP3)

Usage:
    python3 run.py 思念观世音.mp3 --lyrics-file lyrics/midian.txt \
        --title "米店" --artist "张玮玮"

    # Skip separation if already separated
    python3 run.py song.mp3 --lyrics-file lyrics/song.txt --skip-separate

    # Without lyrics (just separate → video, using existing LRC/JSON)
    python3 run.py song.mp3 --no-tolrc
"""

import argparse
import os
import shutil
import sys
import subprocess
from pathlib import Path


SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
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


def merge_audio_files(input_files: list, output_file: Path):
    """Merge multiple audio files into one using ffmpeg. Copies if single file."""
    if not input_files:
        return False
    if len(input_files) == 1:
        shutil.copy2(input_files[0], output_file)
        return True

    cmd = ["ffmpeg", "-y"]
    for f in input_files:
        cmd.extend(["-i", str(f)])
    labels = "".join(f"[{i}:a]" for i in range(len(input_files)))
    cmd.extend(["-filter_complex", f"{labels}amix=inputs={len(input_files)}:duration=longest", str(output_file)])
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def normalize_loudness(input_path: Path, target_lufs: float):
    """Normalize audio loudness to target LUFS using ffmpeg loudnorm (two-pass)."""
    temp_path = input_path.with_suffix(".norm_tmp.mp3")
    cmd_pass1 = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "/dev/null"
    ]
    result = subprocess.run(cmd_pass1, capture_output=True, text=True)
    if result.returncode != 0:
        return False

    measured = {}
    for line in result.stderr.splitlines():
        try:
            import json
            data = json.loads(line.strip())
            measured = {k: float(v) for k, v in data.items()}
            break
        except (json.JSONDecodeError, ValueError):
            continue

    if not measured:
        cmd_pass2 = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
            str(temp_path)
        ]
    else:
        cmd_pass2 = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
                   f"measured_I={measured['input_i']}:"
                   f"measured_TP={measured['input_tp']}:"
                   f"measured_LRA={measured['input_lra']}:"
                   f"measured_thresh={measured['input_thresh']}:"
                   f"linear=true:print_format=summary",
            str(temp_path)
        ]
    result2 = subprocess.run(cmd_pass2, capture_output=True)
    if result2.returncode != 0:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return False
    temp_path.replace(input_path)
    return True


def main():
    ap = argparse.ArgumentParser(
        description="一键生成卡拉OK视频: MP3 + 歌词 → 双音轨 MKV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python3 run.py 思念观世音.mp3 --lyrics-file lyrics/midian.txt \\
      --title "米店" --artist "张玮玮"
  python3 run.py song.mp3 --lyrics-file lyrics/song.txt --skip-separate
  python3 run.py song.mp3 --lyrics-file lyrics/song.txt --output my_karaoke.mkv
        """,
    )
    ap.add_argument("input", help="原始 MP3 文件路径")
    ap.add_argument("--lyrics-file", default=None,
                    help="歌词文本文件路径（按行分句，空行分段）")
    ap.add_argument("--output", default=None,
                    help="输出视频路径（默认: <歌名>.mkv）")
    ap.add_argument("--title", default="",
                    help="歌曲标题")
    ap.add_argument("--artist", default="",
                    help="歌手名")
    ap.add_argument("--language", default="Chinese",
                    help="歌词语言 (默认: Chinese)")
    ap.add_argument("--separator-model", default=SEPARATOR_MODEL,
                    help=f"audio-separator 模型文件名 (默认: {SEPARATOR_MODEL})")
    ap.add_argument("--aligner-model", default=FORCED_ALIGNER_MODEL,
                    help="Qwen3ForcedAligner 模型路径")
    ap.add_argument("--device", default="cuda:0",
                    help="对齐模型设备 (默认: cuda:0, 无GPU用 cpu)")
    ap.add_argument("--skip-separate", action="store_true",
                    help="跳过人声/伴奏分离步骤")
    ap.add_argument("--no-tolrc", action="store_true",
                    help="跳过 tolrc 对齐步骤（使用已有的 LRC/JSON）")
    ap.add_argument("--font", default="Noto Sans CJK HK",
                    help="字幕字体")
    ap.add_argument("--font-size", type=int, default=108,
                    help="字幕字号")
    ap.add_argument("--resolution", default="1920x1080",
                    help="视频分辨率 (默认: 1920x1080)")
    ap.add_argument("--no-asr", action="store_true",
                    help="tolrc 禁用 ASR 引导对齐（标准单遍对齐）")
    ap.add_argument("--no-cache", action="store_true",
                    help="tolrc 禁用 VAD+ASR 缓存")
    ap.add_argument("--asr-cache", default=None,
                    help="tolrc VAD+ASR 缓存路径（默认: lrc/<歌名>.vad_asr.json）")
    ap.add_argument("--keep-temp", action="store_true",
                    help="保留中间文件")
    ap.add_argument("--skip-normalize", action="store_true",
                    help="跳过伴奏响度归一化")
    ap.add_argument("--target-lufs", type=float, default=-14.0,
                    help="伴奏响度归一化目标 LUFS (默认: -14)")
    ap.add_argument("--verbose", action="store_true",
                    help="tolrc 详细调试输出")
    args = ap.parse_args()

    # ── Validate inputs ──
    if not os.path.exists(args.input):
        print(f"✗ 找不到文件: {args.input}")
        sys.exit(1)

    if not args.no_tolrc and not args.lyrics_file:
        print("✗ 必须提供 --lyrics-file 或使用 --no-tolrc")
        sys.exit(1)

    # ── Compute paths ──
    input_path = Path(args.input).resolve()
    song_name = input_path.stem
    base_dir = Path(__file__).resolve().parent

    sep_out_dir = base_dir / "separated" / song_name
    vocal_sep_path = sep_out_dir / "vocals.mp3"
    accomp_path = sep_out_dir / "no_vocals.mp3"

    # Generated files go into organised subdirectories
    lrc_dir = base_dir / "lrc"
    mkv_dir = base_dir / "mkvs"
    lrc_dir.mkdir(parents=True, exist_ok=True)
    mkv_dir.mkdir(parents=True, exist_ok=True)

    json_path = lrc_dir / f"{song_name}.karaoke.json"
    lrc_path  = lrc_dir / f"{song_name}.lrc"
    output_path = Path(args.output) if args.output else (mkv_dir / f"{song_name}.mkv")

    print("╔══════════════════════════════════════╗")
    print("║      Karaoke Video Pipeline          ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  输入:  {input_path.name}")
    print(f"║  歌名:  {args.title or song_name}")
    print(f"║  歌手:  {args.artist or '(未指定)'}")
    if args.lyrics_file:
        print(f"║  歌词:  {args.lyrics_file}")
    print(f"║  输出:  {output_path}")
    print("╚══════════════════════════════════════╝")

    try:
        # ═══════════════════════════════════════════
        # Step 1: audio-separator
        # ═══════════════════════════════════════════
        if args.skip_separate:
            if vocal_sep_path.exists() and accomp_path.exists():
                print(f"\n[1/4] ⏭  跳过分离 (已找到分离文件)")
            else:
                print(f"\n✗ --skip-separate 但找不到:")
                print(f"   {vocal_sep_path}")
                print(f"   {accomp_path}")
                sys.exit(1)
        else:
            if vocal_sep_path.exists() and accomp_path.exists():
                print(f"\n[1/4] ⏭  已存在分离文件，跳过分离")
            else:
                run_step(
                    ["audio-separator", str(input_path),
                     "--model_filename", args.separator_model,
                     "--output_dir", str(sep_out_dir),
                     "--output_format", "MP3",
                     "--custom_output_names",
                     '{"Vocals": "vocals", "Instrumental": "no_vocals"}'],
                    "Step 1/4: audio-separator 分离人声/伴奏"
                )

            # Demucs-style models output multiple stems (Bass, Drums, Other)
            # instead of a single Instrumental -> merge non-vocal stems
            if vocal_sep_path.exists() and not accomp_path.exists():
                other_stems = sorted(
                    f for f in sep_out_dir.glob("*.mp3")
                    if f.name != vocal_sep_path.name
                )
                if other_stems:
                    print(f"  检测到多轨分离输出 (非单一伴奏轨)，合并 {len(other_stems)} 轨 → no_vocals.mp3")
                    if merge_audio_files(other_stems, accomp_path):
                        print(f"  ✓ 合并完成: {accomp_path}")
                    else:
                        print(f"\n✗ 合并伴奏轨失败")
                        sys.exit(1)

            if not vocal_sep_path.exists() or not accomp_path.exists():
                print(f"\n✗ 分离输出文件缺失")
                print(f"   期望: {vocal_sep_path}")
                print(f"   期望: {accomp_path}")
                sys.exit(1)
            print(f"  ✓ vocals → {vocal_sep_path}")
            print(f"  ✓ accomp → {accomp_path}")

        # ═══════════════════════════════════════════
        # Step 2: tolrc — forced alignment → LRC + JSON
        # ═══════════════════════════════════════════
        if args.no_tolrc:
            print(f"\n[2/4] ⏭  跳过 tolrc")
            if not json_path.exists() and not lrc_path.exists():
                print(f"  ⚠ 警告: 找不到 {lrc_path} 或 {json_path}，make_karaoke 可能会失败")
        else:
            tolrc_cmd = [
                sys.executable, str(base_dir / "tolrc.py"),
                "--audio", str(vocal_sep_path),
                "--lyrics-file", args.lyrics_file,
                "--output", str(lrc_path),
                "--json-output", str(json_path),
                "--language", args.language,
                "--model", args.aligner_model,
                "--device", args.device,
            ]
            if args.title:
                tolrc_cmd.extend(["--title", args.title])
            if args.artist:
                tolrc_cmd.extend(["--artist", args.artist])
            if args.no_asr:
                tolrc_cmd.append("--no-asr")
            if args.no_cache:
                tolrc_cmd.append("--no-cache")
            if args.asr_cache:
                tolrc_cmd.extend(["--cache", args.asr_cache])
            if args.verbose:
                tolrc_cmd.append("--verbose")

            run_step(tolrc_cmd, "Step 2/4: tolrc 歌词对齐")
            print(f"  ✓ JSON → {json_path}")
            print(f"  ✓ LRC  → {lrc_path}")

        # ═══════════════════════════════════════════
        # Step 3: loudness normalization for accompaniment
        # ═══════════════════════════════════════════
        if args.skip_normalize:
            print(f"\n[3/4] ⏭  跳过伴奏响度归一化")
        else:
            print(f"\n{'─' * 50}")
            print(f"  [Step 3/4: 伴奏响度归一化 → {args.target_lufs} LUFS]")
            print(f"{'─' * 50}")
            if normalize_loudness(accomp_path, args.target_lufs):
                print(f"  ✓ 归一化完成: {accomp_path}")
            else:
                print(f"\n✗ 响度归一化失败")
                sys.exit(1)

        # ═══════════════════════════════════════════
        # Step 4: make_karaoke — render video
        # ═══════════════════════════════════════════
        karaoke_cmd = [
            sys.executable, str(base_dir / "make_karaoke.py"),
            "--accomp", str(accomp_path),
            "--vocal", str(input_path),
            "--output", str(output_path),
            "--title", args.title or song_name,
            "--artist", args.artist or "未知",
            "--font", args.font,
            "--font-size", str(args.font_size),
            "--resolution", args.resolution,
        ]

        # Prefer JSON (structured) if exists, fallback to LRC
        if json_path.exists():
            karaoke_cmd.extend(["--json", str(json_path)])
        elif lrc_path.exists():
            karaoke_cmd.extend(["--lrc", str(lrc_path)])
        else:
            print("✗ 未找到 LRC/JSON 文件，无法渲染视频")
            sys.exit(1)

        if args.keep_temp:
            karaoke_cmd.append("--keep-temp")

        run_step(karaoke_cmd, "Step 4/4: make_karaoke 渲染视频")

        # ── Done ──
        print(f"\n{'═' * 50}")
        print(f"  ✓ 完成! 输出文件: {output_path}")
        print(f"    音轨 1 (默认): 伴唱")
        print(f"    音轨 2:         原唱")
        if output_path.exists():
            sz = output_path.stat().st_size / (1024 * 1024)
            print(f"    大小: {sz:.1f} MB")
        print(f"{'═' * 50}")

    except KeyboardInterrupt:
        print("\n\n⚠ 用户中断")
        sys.exit(130)


if __name__ == "__main__":
    main()
