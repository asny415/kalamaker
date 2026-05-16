import torch
import soundfile as sf
import numpy as np
from qwen_asr import Qwen3ForcedAligner

# 加载模型
model = Qwen3ForcedAligner.from_pretrained(
    "/home/wwq/develope/jetson-containers/data/models/Qwen3-ForcedAligner-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",   # 没GPU就改成 "cpu"
)

# 读取音频（整首歌或人声轨）
audio_path = "separated/htdemucs_ft/思念观世音/vocals.mp3"   # 推荐先UVR分离人声
audio, sr = sf.read(audio_path)
if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

# === 你的纯歌词（不要带时间戳）===
lyrics = """我愿去阿弥陀的极乐世界
盛开那美丽的莲花
请施我身心无畏的力量
观世音观世音菩萨
我愿去最深的阿鼻地狱
盛开着美丽的莲花
请施我身心无畏的力量
观世音观世音菩萨
娑婆世界是多姿多彩的空间
器宇里有不息的欲望
看的远些再远一些
放心在生死间穿梭延绵
留恋的少些再少一些
却忍不住在转变的瞬间怅然"""

# 执行对齐
results = model.align(
    audio=(audio, sr),
    text=lyrics,
    language="Chinese",          # 根据歌曲改
    #return_char_timestamps=True  # 如果想按“字”而不是“词”对齐，可打开
)

segments = results[0]

# 生成 LRC 文件（卡拉OK最常用格式）
with open("karaoke.lrc", "w", encoding="utf-8") as f:
    f.write("[ti:歌曲名称]\n")
    f.write("[ar:歌手]\n\n")
    
    for seg in segments:
        start = seg.start_time
        min_start = int(start // 60)
        sec_start = start % 60
        # LRC 常用格式 [mm:ss.xx]
        f.write(f"[{min_start:02d}:{sec_start:05.2f}]{seg.text}\n")

print("✅ LRC 文件生成完成！")
