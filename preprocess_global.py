import numpy as np
import pandas as pd
import os
import glob
from scipy.signal import butter, filtfilt, iirnotch
from tqdm import tqdm
import torch


def get_script_dir():
    return os.path.dirname(os.path.abspath(__file__))


# === 配置 ===
RAW_DATA_ROOT = os.path.join(get_script_dir(), "DataToProcess")
# 新的输出目录：Global (全局)
OUTPUT_ROOT = os.path.join(get_script_dir(), "Global_Processed_Data")
FS = 2000


def apply_filters(data):
    # 50Hz 陷波
    b_notch, a_notch = iirnotch(50.0, 30.0, FS)
    data = filtfilt(b_notch, a_notch, data, axis=0)
    # 20-500Hz 带通
    nyq = 0.5 * FS
    b_band, a_band = butter(4, [20. / nyq, 500. / nyq], btype='band')
    data = filtfilt(b_band, a_band, data, axis=0)
    return data


def process():
    print(f"🚀 开始全局预处理 (Global Normalization)...")

    if not os.path.exists(RAW_DATA_ROOT):
        print(f"❌ 找不到数据目录: {RAW_DATA_ROOT}");
        return

    # 1. 扫描所有文件
    pattern = os.path.join(RAW_DATA_ROOT, "**", "csv_data", "*.csv")
    all_files = glob.glob(pattern, recursive=True)
    if not all_files:
        pattern = os.path.join(RAW_DATA_ROOT, "**", "csv_data_normalized", "*.csv")
        all_files = glob.glob(pattern, recursive=True)

    print(f"📄 扫描到 {len(all_files)} 个文件，开始计算全局统计量...")

    # 2. 计算全局最大值 (Global Max)
    # 为了防止内存爆炸，我们分批读取或者只读一部分来估算
    # 这里为了准确，我们遍历一遍求绝对值的最大值
    global_max = 0.0
    valid_files = []

    for f in tqdm(all_files, desc="计算全局最值"):
        try:
            df = pd.read_csv(f)
            if df.shape[1] < 4: continue
            data = df.values[:, :4]
            # 简单的滤波
            data = apply_filters(data)

            # 更新最大值
            current_max = np.max(np.abs(data))
            if current_max > global_max:
                global_max = current_max
            valid_files.append(f)
        except:
            pass

    # 加上一点余量防止溢出
    # 如果 global_max 异常大(比如伪影)，可以设置一个上限，例如 5000 uV
    limit = 5000.0
    if global_max > limit:
        print(f"⚠️ 检测到异常大值 {global_max}，截断为 {limit}")
        global_max = limit

    print(f"📊 全局最大幅值 (Global Max): {global_max:.4f}")

    # 3. 正式处理并保存
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    count = 0

    for f in tqdm(valid_files, desc="归一化并保存"):
        try:
            df = pd.read_csv(f)
            data = df.values[:, :4]
            data = apply_filters(data)

            # [核心] 全局归一化 -> 映射到 [-1, 1]
            data_norm = data / global_max
            # 截断防止溢出
            data_norm = np.clip(data_norm, -1.0, 1.0)

            base_name = os.path.basename(f)
            # 保存原始
            np.save(os.path.join(OUTPUT_ROOT, base_name.replace('.csv', '.npy')), data_norm)
            count += 1

            # 保存一个扩充版 (加一点点噪，增加鲁棒性)
            noise = np.random.normal(0, 0.01, data_norm.shape)  # 极小噪声
            np.save(os.path.join(OUTPUT_ROOT, base_name.replace('.csv', '_aug.npy')), data_norm + noise)
            count += 1

        except:
            pass

    print(f"✅ 完成！数据已保存至: {OUTPUT_ROOT}")
    print(f"   共生成 {count} 个样本。")


if __name__ == "__main__":
    process()