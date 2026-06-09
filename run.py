#!/usr/bin/env python3
"""
Karaoke Video Pipeline — one command from song name → dual-audio MKV.

Input:  sources/<song>/song.{mp3,wav,flac,...} + sources/<song>/lyric.txt
Cache:  cache/<song>/ (intermediate files)
Output: mkvs/<song>.mkv

Steps:
  1. audio-separator: separate vocals / accompaniment from original audio
  2. tolrc:  forced alignment → LRC + structured JSON (respects lyrics structure)
  3. make_karaoke: render MKV with dual audio tracks (伴唱 + 原唱)

Audio tracks in output MKV:
  - Track 1 (default): Accompaniment only (no_vocals.mp3 from audio-separator)
  - Track 2:           Original full mix (the input audio)

Usage:
    python3 run.py 米店 --title "米店" --artist "张玮玮"

    # Skip separation if already separated
    python3 run.py 米店 --skip-separate

    # Without lyrics (just separate → video, using existing LRC/JSON)
    python3 run.py 米店 --no-tolrc

    # Keep original audio for intro/outro (avoid mis-separation)
    python3 run.py 米店 --keep-before 0:25 --keep-after 3:50
"""

import argparse
import os
import re
import shutil
import sys
import subprocess
from pathlib import Path


SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
FORCED_ALIGNER_MODEL = "/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B"
SEPARATOR_MODEL_DIR = os.path.expanduser("~/.cache/audio-separator-models")

AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma')


def find_audio_file(source_dir: Path) -> Path | None:
    """Find song.{ext} in source_dir, return first match or None."""
    for ext in AUDIO_EXTENSIONS:
        candidate = source_dir / f"song{ext}"
        if candidate.exists():
            return candidate
    return None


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


def parse_time(time_str: str) -> float:
    """Parse time string '1:30', '0:45.5', '90' → seconds."""
    m = re.match(r'(?:(\d+):)?(\d+(?:\.\d+)?)', time_str.strip())
    if not m:
        raise ValueError(f"无效的时间格式: {time_str}")
    minutes = int(m.group(1)) if m.group(1) else 0
    seconds = float(m.group(2))
    return minutes * 60 + seconds


def get_audio_duration(path: Path) -> float:
    """Get audio duration in seconds via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def get_segment_lufs(path: Path, start: float, duration: float) -> float | None:
    """Measure integrated LUFS of a sub-segment (start → start+duration)."""
    if duration <= 0.05:
        return None
    try:
        result = subprocess.run(
            ["ffmpeg", "-v", "info", "-nostats",
             "-i", str(path), "-ss", str(start), "-t", str(duration),
             "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True, timeout=30,
        )
        for line in (result.stderr or "").splitlines():
            m = re.search(r'I:\s+([-\d.]+)\s+LUFS', line)
            if m:
                val = float(m.group(1))
                if val > -60:   # skip placeholder values from silence
                    return val
    except (subprocess.TimeoutExpired, ValueError):
        pass
    return None


def apply_keep_segments(original: Path, accomp: Path, output: Path,
                        keep_before: float | None, keep_after: float | None,
                        fade: float = 0.0, match_loudness: bool = True):
    """
    Replace time ranges in accompaniment with original audio.

    Uses ffmpeg concat (zero timing drift). Loudness is matched locally at
    each splice boundary (±0.5s) so transitions are volume-smooth without
    any crossfade overlap that would shift timing.

    keep_before: keep original from 0 → keep_before (seconds)
    keep_after:  keep original from keep_after → end (seconds)
    fade:        edge fade duration at splice points (0 = hard cut)
    match_loudness: locally match loudness across splice boundaries
    """
    duration = get_audio_duration(original)
    WINDOW = 0.5  # seconds to sample on each side of a splice

    b = max(0.0, keep_before) if keep_before else 0.0
    a = min(max(0.0, keep_after), duration) if keep_after else duration

    if b > a:
        b = a  # full song is original

    pieces: list[tuple[float, float, Path, float]] = []
    if b > 0:
        pieces.append((0, b, original, 0.0))
    if b < a:
        pieces.append((b, a, accomp, 0.0))  # gain will be filled below
    if a < duration - 0.01:
        pieces.append((a, duration, original, 0.0))

    if len(pieces) == 1:
        shutil.copy2(pieces[0][2], output)
        return True

    # ── Per-segment local loudness matching at splice boundaries ──
    if match_loudness:
        for i in range(1, len(pieces)):
            seg = pieces[i]
            prev = pieces[i - 1]
            splice_t = seg[0]

            before_lufs = get_segment_lufs(
                prev[2], max(0, splice_t - WINDOW),
                min(WINDOW, splice_t - prev[0]),
            )
            after_lufs = get_segment_lufs(
                seg[2], splice_t,
                min(WINDOW, seg[1] - splice_t),
            )

            if before_lufs is not None and after_lufs is not None:
                gain = before_lufs - after_lufs
                if abs(gain) > 0.2:
                    pieces[i] = (seg[0], seg[1], seg[2], round(gain, 1))
                    tag = "原曲" if seg[2] == original else "伴奏"
                    print(f"  拼接点 {splice_t:.1f}s 响度匹配: "
                          f"前 {before_lufs:.1f} LUFS / 后 {after_lufs:.1f} LUFS, "
                          f"{tag} gain={gain:+.1f} dB")

    # ── Build ffmpeg concat filtergraph ──
    inputs, in_idx = [], {}
    for _, _, p, _ in pieces:
        if p not in in_idx:
            in_idx[p] = len(inputs)
            inputs.append(p)

    filter_parts = []
    labels = []
    n = len(pieces)
    tiny_fade = min(fade, 0.01) if fade and fade > 0 else 0

    for i, (start, end, p, gain) in enumerate(pieces):
        idx = in_idx[p]
        label = f"s{i}"
        seg_dur = end - start
        chain = f"[{idx}:a]atrim={start:.6f}:{end:.6f}"

        if abs(gain) > 0.05:
            chain += f",volume={gain:.1f}dB"

        if tiny_fade > 0:
            if i > 0:
                chain += f",afade=t=in:d={tiny_fade:.4f}"
            if i < n - 1 and seg_dur > tiny_fade:
                out_st = seg_dur - tiny_fade
                chain += f",afade=t=out:st={out_st:.4f}:d={tiny_fade:.4f}"

        chain += f",asetpts=PTS-STARTPTS[{label}]"
        filter_parts.append(chain)
        labels.append(label)

    # concat — zero overlap, preserves exact duration
    joined = "".join(f"[{l}]" for l in labels)
    filter_parts.append(f"{joined}concat=n={n}:v=0:a=1[out]")

    filter_cmplx = ";".join(filter_parts)

    cmd = ["ffmpeg", "-y"]
    for p in inputs:
        cmd.extend(["-i", str(p)])
    cmd.extend(["-filter_complex", filter_cmplx, "-map", "[out]", str(output)])

    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"  ffmpeg 错误:\n{result.stderr.decode()}")
        return False
    return True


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
  python3 run.py 米店 --title "米店" --artist "张玮玮"
  python3 run.py 米店 --skip-separate
  python3 run.py 米店 --output my_karaoke.mkv
        """,
    )
    ap.add_argument("song", help="歌曲名 (对应 sources/<歌曲名>/ 目录)")
    ap.add_argument("--lyrics-file", default=None,
                    help="歌词文本文件路径 (默认: sources/<歌曲名>/lyric.txt)")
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
    ap.add_argument("--skip-karaoke-sep", action="store_true",
                    help="跳过第二阶段卡拉OK分离（退回单阶段分离）")
    ap.add_argument("--keep-before", default=None,
                    help="在此时间点之前，伴奏直接使用原曲（不分离），格式如 0:30 或 45.5")
    ap.add_argument("--keep-after", default=None,
                    help="在此时间点之后，伴奏直接使用原曲（不分离），格式如 3:00 或 180")
    ap.add_argument("--keep-crossfade", type=float, default=0.0,
                    help="拼接点防爆音淡入淡出时长(秒)，默认 0（硬切）；如 0.005 表示 5ms")
    ap.add_argument("--keep-no-match-loudness", action="store_true",
                    help="禁用原曲/伴奏响度匹配（可能导致拼接点音量突变）")
    ap.add_argument("--karaoke-model", default=KARAOKE_MODEL,
                    help=f"第二阶段卡拉OK分离模型 (默认: {KARAOKE_MODEL})")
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
    ap.add_argument("--font-size", type=int, default=148,
                    help="字幕字号")
    ap.add_argument("--resolution", default="1920x1080",
                    help="视频分辨率 (默认: 1920x1080)")
    ap.add_argument("--background-offset", default=None,
                    help="bg.mp4 偏移量。+N=前跳N秒, -N=推迟N秒(黑屏淡入)")
    ap.add_argument("--no-asr", action="store_true",
                    help="tolrc 禁用 ASR 引导对齐（标准单遍对齐）")
    ap.add_argument("--no-cache", action="store_true",
                    help="tolrc 禁用 VAD+ASR 缓存")
    ap.add_argument("--asr-cache", default=None,
                    help="tolrc VAD+ASR 缓存路径 (默认: cache/<歌名>/<歌名>.vad_asr.json)")
    ap.add_argument("--keep-temp", action="store_true",
                    help="保留中间文件")
    ap.add_argument("--skip-normalize", action="store_true",
                    help="跳过伴奏响度归一化")
    ap.add_argument("--target-lufs", type=float, default=-14.0,
                    help="伴奏响度归一化目标 LUFS (默认: -14)")
    ap.add_argument("--verbose", action="store_true",
                    help="tolrc 详细调试输出")
    ap.add_argument("--min-silence", type=float, default=0.5,
                    help="VAD 最小静音时长(秒) (默认: 0.5)")
    ap.add_argument("--use-source-audio", action="store_true",
                    help="歌词对齐使用 sources 中的原始音频，而非分离后的人声")
    ap.add_argument("--use-lead-vocals", action="store_true",
                    help="歌词对齐使用 lead_vocals.mp3（二阶段分离后主唱人声）")
    ap.add_argument("--use-raw-vocals", action="store_true",
                    help="歌词对齐使用 raw_vocals.mp3（一阶段分离后含和声的人声）")
    ap.add_argument("--crf", type=int, default=23,
                    help="视频质量 CRF (0=无损, 23=默认, 28=更小体积) (默认: 23)")
    ap.add_argument("--layout", default="horizontal",
                    choices=["horizontal", "vertical-right", "vertical-left"],
                    help="字幕布局: horizontal (默认, 底部两行堆叠), "
                         "vertical-right (右侧竖列), vertical-left (左侧竖列)")
    ap.add_argument("--min-font-scale", type=float, default=0.55,
                    help="长行最小字号缩放比例 (0.0-1.0, 默认 0.55)")
    args = ap.parse_args()

    # ── Validate inputs ──
    base_dir = Path(__file__).resolve().parent
    song_name = args.song
    source_dir = base_dir / "sources" / song_name

    if not source_dir.is_dir():
        print(f"✗ 找不到歌曲目录: {source_dir}")
        print(f"  请创建 sources/{song_name}/ 并放入 song.mp3 和 lyric.txt")
        sys.exit(1)

    input_path = find_audio_file(source_dir)
    if input_path is None:
        print(f"✗ 在 {source_dir} 中找不到音频文件")
        print(f"  支持格式: {', '.join(AUDIO_EXTENSIONS)}")
        sys.exit(1)

    lyrics_file = args.lyrics_file or str(source_dir / "lyric.txt")
    if not Path(lyrics_file).exists():
        if args.no_tolrc:
            pass
        else:
            print(f"⚠ 未找到歌词文件: {lyrics_file}，将跳过字幕制作")
            args.no_tolrc = True
            lyrics_file = None

    # ── Compute paths ──
    cache_dir = base_dir / "cache" / song_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Two-stage separation intermediate files
    raw_vocals_path = cache_dir / "raw_vocals.mp3"
    raw_instrumental_path = cache_dir / "raw_instrumental.mp3"
    lead_vocals_path = cache_dir / "lead_vocals.mp3"
    harmony_path = cache_dir / "harmony.mp3"

    # Final outputs
    accomp_path = cache_dir / "no_vocals.mp3"
    if args.skip_karaoke_sep:
        vocal_sep_path = raw_vocals_path
    else:
        vocal_sep_path = lead_vocals_path

    mkv_dir = base_dir / "mkvs"
    mkv_dir.mkdir(parents=True, exist_ok=True)

    json_path = cache_dir / f"{song_name}.karaoke.json"
    lrc_path  = cache_dir / f"{song_name}.lrc"
    output_path = Path(args.output) if args.output else (mkv_dir / f"{song_name}.mkv")

    print("╔══════════════════════════════════════╗")
    print("║      Karaoke Video Pipeline          ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  歌曲:  {song_name}")
    print(f"║  输入:  {input_path}")
    print(f"║  标题:  {args.title or song_name}")
    print(f"║  歌手:  {args.artist or '(未指定)'}")
    if args.lyrics_file:
        print(f"║  歌词:  {args.lyrics_file}")
    print(f"║  输出:  {output_path}")
    print("╚══════════════════════════════════════╝")

    try:
        # ═══════════════════════════════════════════
        # Step 1: 两阶段套娃分离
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
                # ── Step 1a: BS-RoFormer 纯人声/纯乐器 ──
                if raw_vocals_path.exists() and raw_instrumental_path.exists():
                    print(f"\n[1a/4] ⏭  已存在 BS-RoFormer 分离文件")
                else:
                    run_step(
                        ["audio-separator", str(input_path),
                         "--model_filename", args.separator_model,
                         "--model_file_dir", SEPARATOR_MODEL_DIR,
                         "--output_dir", str(cache_dir),
                         "--output_format", "MP3",
                         "--custom_output_names",
                         '{"Vocals": "raw_vocals", "Instrumental": "raw_instrumental"}'],
                        "Step 1a/4: BS-RoFormer 分离纯人声/纯乐器"
                    )

                # Demucs-style multi-stem fallback for BS-RoFormer
                if raw_vocals_path.exists() and not raw_instrumental_path.exists():
                    other_stems = sorted(
                        f for f in cache_dir.glob("*.mp3")
                        if f.name != raw_vocals_path.name
                    )
                    if other_stems:
                        print(f"  检测到多轨分离输出，合并 {len(other_stems)} 轨 → raw_instrumental.mp3")
                        if not merge_audio_files(other_stems, raw_instrumental_path):
                            print(f"\n✗ 合并纯乐器轨失败")
                            sys.exit(1)

                if not raw_vocals_path.exists() or not raw_instrumental_path.exists():
                    print(f"\n✗ BS-RoFormer 分离输出缺失")
                    sys.exit(1)
                print(f"  ✓ raw_vocals → {raw_vocals_path}")
                print(f"  ✓ raw_instrumental → {raw_instrumental_path}")

                if args.skip_karaoke_sep:
                    # Single-stage mode: use raw instrumental directly as accompaniment
                    shutil.copy2(raw_instrumental_path, accomp_path)
                    print(f"  ✓ accomp → {accomp_path}")
                else:
                    # ── Step 1b: Karaoke 模型从纯人声分离主唱/和声 ──
                    if lead_vocals_path.exists() and harmony_path.exists():
                        print(f"\n[1b/4] ⏭  已存在 Karaoke 分离文件")
                    else:
                        run_step(
                            ["audio-separator", str(raw_vocals_path),
                             "--model_filename", args.karaoke_model,
                             "--model_file_dir", SEPARATOR_MODEL_DIR,
                             "--output_dir", str(cache_dir),
                             "--output_format", "MP3",
                             "--custom_output_names",
                             '{"Vocals": "lead_vocals", "Instrumental": "harmony"}'],
                            "Step 1b/4: Karaoke 模型分离主唱/和声"
                        )

                    # Demucs-style multi-stem fallback for Karaoke model
                    if lead_vocals_path.exists() and not harmony_path.exists():
                        known = {raw_vocals_path.name, raw_instrumental_path.name, lead_vocals_path.name}
                        other_stems = sorted(
                            f for f in cache_dir.glob("*.mp3")
                            if f.name not in known
                        )
                        if other_stems:
                            print(f"  检测到多轨分离输出，合并 {len(other_stems)} 轨 → harmony.mp3")
                            if not merge_audio_files(other_stems, harmony_path):
                                print(f"\n✗ 合并和声轨失败")
                                sys.exit(1)

                    if not lead_vocals_path.exists() or not harmony_path.exists():
                        print(f"\n✗ Karaoke 分离输出缺失")
                        sys.exit(1)
                    print(f"  ✓ lead_vocals → {lead_vocals_path}")
                    print(f"  ✓ harmony → {harmony_path}")

                    # ── Step 1c: 纯乐器 + 和声 → 最终伴奏 ──
                    if accomp_path.exists():
                        print(f"\n[1c/4] ⏭  已存在最终伴奏文件")
                    else:
                        print(f"\n{'─' * 50}")
                        print(f"  [Step 1c/4: 合并纯乐器 + 和声 → 伴奏]")
                        print(f"{'─' * 50}")
                        if merge_audio_files([raw_instrumental_path, harmony_path], accomp_path):
                            print(f"  ✓ accomp → {accomp_path}")
                        else:
                            print(f"\n✗ 合并最终伴奏失败")
                            sys.exit(1)

            print(f"  ✓ vocals → {vocal_sep_path}")
            print(f"  ✓ accomp → {accomp_path}")

        # ── Apply keep-original segments: overlay original audio on specified
        #    time ranges in the accompaniment for cleaner results ──
        keep_before_s = parse_time(args.keep_before) if args.keep_before else None
        keep_after_s = parse_time(args.keep_after) if args.keep_after else None

        if keep_before_s or keep_after_s:
            keep_out = accomp_path.with_suffix(".keep_tmp.mp3")
            print(f"\n{'─' * 50}")
            parts = []
            if keep_before_s:
                parts.append(f"保留 0:00 → {keep_before_s:.1f}s 原曲")
            if keep_after_s:
                parts.append(f"保留 {keep_after_s:.1f}s → 结尾 原曲")
            print(f"  [伴奏保留原曲段落] {'，'.join(parts)}")
            if args.keep_crossfade > 0:
                print(f"  fade: {args.keep_crossfade*1000:.0f}ms")
            else:
                print(f"  fade: 0 (硬切)")
            print(f"{'─' * 50}")
            if apply_keep_segments(input_path, accomp_path, keep_out,
                                   keep_before_s, keep_after_s,
                                   args.keep_crossfade,
                                   match_loudness=not args.keep_no_match_loudness):
                keep_out.replace(accomp_path)
                print(f"  ✓ 已应用保留段落 → {accomp_path}")
            else:
                print(f"\n✗ 保留段落处理失败")
                sys.exit(1)

        # ═══════════════════════════════════════════
        # Step 2: tolrc — forced alignment → LRC + JSON
        # ═══════════════════════════════════════════
        if args.no_tolrc:
            print(f"\n[2/4] ⏭  跳过 tolrc")
            if not json_path.exists() and not lrc_path.exists():
                print(f"  ⚠ 警告: 找不到 {lrc_path} 或 {json_path}，make_karaoke 可能会失败")
        else:
            if args.use_source_audio:
                align_audio = input_path
            elif args.use_lead_vocals:
                align_audio = lead_vocals_path
            elif args.use_raw_vocals:
                align_audio = raw_vocals_path
            else:
                align_audio = vocal_sep_path
            tolrc_cmd = [
                sys.executable, str(base_dir / "tolrc.py"),
                "--audio", str(align_audio),
                "--lyrics-file", lyrics_file,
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
            tolrc_cmd.extend(["--min-silence", str(args.min_silence)])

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
            "--crf", str(args.crf),
        ]

        # Prefer JSON (structured) if exists, fallback to LRC
        if json_path.exists():
            karaoke_cmd.extend(["--json", str(json_path)])
        elif lrc_path.exists():
            karaoke_cmd.extend(["--lrc", str(lrc_path)])
        else:
            print("  ℹ 未找到 LRC/JSON 文件，将跳过字幕")

        if args.keep_temp:
            karaoke_cmd.append("--keep-temp")
        if args.layout != "horizontal":
            karaoke_cmd.extend(["--layout", args.layout])
        karaoke_cmd.extend(["--min-font-scale", str(args.min_font_scale)])

        ass_cache = cache_dir / f"{song_name}.karaoke.ass"
        karaoke_cmd.extend(["--save-ass", str(ass_cache)])

        bg_path = source_dir / "bg.mp4"
        if bg_path.exists():
            bg_arg = str(bg_path)
            if args.background_offset:
                bg_arg += "," + args.background_offset
            karaoke_cmd.extend(["--background", bg_arg])

        run_step(karaoke_cmd, "Step 4/4: make_karaoke 渲染视频")

        # ── Cleanup intermediate files ──
        if not args.keep_temp:
            for p in [raw_vocals_path, raw_instrumental_path, harmony_path]:
                if p.exists() and p != vocal_sep_path:
                    p.unlink()
                    print(f"  清理中间文件: {p.name}")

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
