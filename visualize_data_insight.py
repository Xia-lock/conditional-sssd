import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
from scipy.signal import welch, butter, filtfilt

# === 配置 ===
# 请确认这是您存放 csv_data_normalized 的父级目录
DATA_ROOT = "./DataToProcess"
FS = 2000  # 采样率


def load_sample(sub, gest, post, trial):
    """ 精准读取一个样本文件 """
    # 文件名格式: Pos{p}_Gest{g}_Trial{t}.csv (注意 p,g,t 从1开始)
    # 搜索路径: DataToProcess/SubX/csv_data_normalized/
    pattern = os.path.join(DATA_ROOT, f"Sub{sub}", "**", f"Pos{post}_Gest{gest}_Trial{trial}.csv")
    files = glob.glob(pattern, recursive=True)
    if not files:
        print(f"❌ 未找到文件: Sub{sub}, Gest{gest}, Pos{post}, Trial{trial}")
        return None

    df = pd.read_csv(files[0])
    # 只取前4通道 (手腕) 用于展示，避免图太乱
    return df.values[:, :4]


def get_envelope(data, window=50):
    """ 计算信号包络 (整流 + 滑动平均) """
    return pd.DataFrame(np.abs(data)).rolling(window=window, center=True).mean().values


def visualize_insight():
    print("🚀 开始数据深度透视...")

    # 设定观察对象：受试者1
    sub_id = 1

    # 1. 获取对比数据
    # A. 标准手势 (姿态1, 手势2-握拳)
    data_base = load_sample(sub_id, gest=2, post=1, trial=1)
    # B. 干扰姿态 (姿态5, 手势2-握拳) -> 同手势，异姿态
    data_diff_post = load_sample(sub_id, gest=2, post=5, trial=1)
    # C. 不同手势 (姿态1, 手势3-伸掌) -> 同姿态，异手势
    data_diff_gest = load_sample(sub_id, gest=3, post=1, trial=1)

    if data_base is None or data_diff_post is None: return

    time_axis = np.arange(len(data_base)) / FS

    # === 图1: 信号形态与姿态效应 (The Limb Position Effect) ===
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # 子图1: 基准 (姿态1, 手势2)
    axes[0].plot(time_axis, data_base, alpha=0.7)
    axes[0].set_title(f"Baseline: Gesture 2 (Fist) @ Posture 1")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    # 子图2: 姿态干扰 (姿态5, 手势2)
    axes[1].plot(time_axis, data_diff_post, alpha=0.7)
    axes[1].set_title(f"Posture Effect: Gesture 2 (Fist) @ Posture 5 (Same Gesture, Different Arm Position)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)

    # 子图3: 语义差异 (姿态1, 手势3)
    axes[2].plot(time_axis, data_diff_gest, alpha=0.7)
    axes[2].set_title(f"Semantic Difference: Gesture 3 (Open) @ Posture 1")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("insight_1_waveforms.png")
    print("✅ 波形对比图已保存: insight_1_waveforms.png")

    # === 图2: 能量包络对比 (Activation Pattern) ===
    # sEMG 的核心特征是肌肉激活的“包络”
    env_base = get_envelope(data_base)
    env_post = get_envelope(data_diff_post)

    plt.figure(figsize=(12, 5))
    plt.plot(time_axis, env_base[:, 0], 'r', label='Posture 1 (Ch1 Envelope)', linewidth=2)
    plt.plot(time_axis, env_post[:, 0], 'b--', label='Posture 5 (Ch1 Envelope)', linewidth=2)
    plt.title("Envelope Comparison: How Posture Changes Muscle Activation Strength")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("insight_2_envelope.png")
    print("✅ 包络对比图已保存: insight_2_envelope.png")

    # === 图3: 频域分析 (PSD) ===
    f, Pxx_base = welch(data_base[:, 0], fs=FS, nperseg=1024)
    f, Pxx_post = welch(data_diff_post[:, 0], fs=FS, nperseg=1024)

    plt.figure(figsize=(10, 5))
    plt.semilogy(f, Pxx_base, 'r', label='Posture 1 PSD')
    plt.semilogy(f, Pxx_post, 'b', label='Posture 5 PSD')
    plt.title("Spectral Comparison")
    plt.xlim(0, 500)
    plt.xlabel("Frequency (Hz)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("insight_3_psd.png")
    print("✅ 频谱对比图已保存: insight_3_psd.png")


if __name__ == "__main__":
    visualize_insight()