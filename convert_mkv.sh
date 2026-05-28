#!/bin/bash

# 检查输入参数
if [ "$#" -ne 2 ]; then
    echo "用法: $0 <输入文件.mkv> <输出文件.mkv>"
    echo "环境变量: TARGET_LUFS  响度归一化目标 (默认: -14)"
    echo ""
    echo "音轨映射: 输入音轨2 → 输出音轨1(默认), 输入音轨1 → 输出音轨2"
    echo "对默认音轨进行响度归一化处理 (loudnorm, 目标 ${TARGET_LUFS:--14} LUFS)"
    exit 1
fi

INPUT="$1"
OUTPUT="$2"
TARGET_LUFS="${TARGET_LUFS:--14}"

# 检查 ffmpeg 是否已安装
if ! command -v ffmpeg &> /dev/null; then
    echo "未检测到 ffmpeg，请先运行: pkg install ffmpeg"
    exit 1
fi

echo "正在处理: $INPUT -> $OUTPUT"
echo "目标响度: ${TARGET_LUFS} LUFS"

# ── 第一遍: 测量默认音轨 (输入音轨2 → 输出音轨1) 的响度 ──
echo "正在测量默认音轨响度..."
LOUDNORM_OUTPUT=$(ffmpeg -y -i "$INPUT" \
    -map 0:a:1 \
    -af "loudnorm=I=${TARGET_LUFS}:TP=-1.5:LRA=11:print_format=json" \
    -f null /dev/null 2>&1)

MEASURED_I=$(echo "$LOUDNORM_OUTPUT" | sed -n 's/.*"input_i"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
MEASURED_TP=$(echo "$LOUDNORM_OUTPUT" | sed -n 's/.*"input_tp"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
MEASURED_LRA=$(echo "$LOUDNORM_OUTPUT" | sed -n 's/.*"input_lra"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
MEASURED_THRESH=$(echo "$LOUDNORM_OUTPUT" | sed -n 's/.*"input_thresh"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')

# ── 第二遍: 使用测量值进行归一化转换 ──
if [ -n "$MEASURED_I" ] && [ -n "$MEASURED_TP" ] && [ -n "$MEASURED_LRA" ] && [ -n "$MEASURED_THRESH" ]; then
    echo "  测得: input_i=${MEASURED_I}, input_tp=${MEASURED_TP}, input_lra=${MEASURED_LRA}, input_thresh=${MEASURED_THRESH}"
    echo "正在转换并应用归一化..."
    LOUDNORM_FILTER="loudnorm=I=${TARGET_LUFS}:TP=-1.5:LRA=11:measured_I=${MEASURED_I}:measured_TP=${MEASURED_TP}:measured_LRA=${MEASURED_LRA}:measured_thresh=${MEASURED_THRESH}:linear=true:print_format=summary"
else
    echo "  警告: 无法解析测量值，使用单遍线性归一化"
    LOUDNORM_FILTER="loudnorm=I=${TARGET_LUFS}:TP=-1.5:LRA=11"
fi

# ffmpeg 参数说明：
# -map 0:v:0        选择输入文件的第一个视频轨道
# -map 0:a:1        将输入文件的第二个音轨映射到输出的第一个音轨位置
# -map 0:a:0        将输入文件的第一个音轨映射到输出的第二个音轨位置
# -filter:a:0       对输出第一个音轨 (默认音轨) 应用响度归一化
# -c:v libx264      使用 H.264 编码 (Chrome 兼容性最好)
# -c:a aac          使用 AAC 音频编码 (Chrome 兼容性最好)
# -disposition:a:0 default  将输出的第一个音轨设为默认
# -disposition:a:1 0        取消输出的第二个音轨的默认标记

ffmpeg -i "$INPUT" \
    -map 0:v:0 \
    -map 0:a:1 \
    -map 0:a:0 \
    -c:v libx264 \
    -preset fast \
    -filter:a:0 "$LOUDNORM_FILTER" \
    -c:a aac \
    -disposition:a:0 default \
    -disposition:a:1 0 \
    "$OUTPUT"

if [ $? -eq 0 ]; then
    echo "转换成功！"
else
    echo "转换过程中出错。"
fi
