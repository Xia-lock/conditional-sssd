import numpy as np
import pandas as pd
import os
import glob
from scipy.signal import butter, filtfilt, iirnotch
from tqdm import tqdm
# [修改] 引入 StandardScaler
from sklearn.preprocessing import StandardScaler


def get_script_dir():
    """获取脚本当前所在目录"""
    return os.path.dirname(os.path.abspath(__file__))


# === 配置 ===
# 自动定位到当前目录下的 DataToProcess
RAW_DATA_ROOT = os.path.join(get_script_dir(), "DataToProcess")
# [建议] 修改输出文件夹名字，以免和旧数据混淆
OUTPUT_ROOT = os.path.join(get_script_dir(), "Physics_Processed_Data_Std")
FS = 2000


def apply_filters(data):
    # 1. 50Hz 陷波 (去除工频干扰)
    b_notch, a_notch = iirnotch(50.0, 30.0, FS)
    data = filtfilt(b_notch, a_notch, data, axis=0)

    # 2. 20-500Hz 带通 (保留有效肌电)
    nyq = 0.5 * FS
    b_band, a_band = butter(4, [20. / nyq, 500. / nyq], btype='band')
    data = filtfilt(b_band, a_band, data, axis=0)
    return data


def augment_data(data):
    """ 物理扩充：生成变体 """
    augments = []

    # 1. 原始数据 (已标准化)
    augments.append(data)

    # 2. 幅度缩放 (模拟疲劳/用力变化)
    # 注意：虽然标准化后均值为0方差为1，但缩放依然能改变信号的相对能量感
    # 对于 Diffusion 来说，这相当于改变了信噪比 (SNR)
    augments.append(data * np.random.uniform(0.8, 1.2))

    # 3. 加噪 (模拟传感器噪声)
    # 因为数据已经标准化(std=1)，所以直接加 0.02 的高斯噪声即可
    # 0.02 相当于信噪比 SNR ≈ 34dB
    noise = np.random.normal(0, 0.02, data.shape)
    augments.append(data + noise)

    return augments


def process():
    print(f"🚀 开始物理预处理 (StandardScaler)... 扫描路径: {RAW_DATA_ROOT}")

    if not os.path.exists(RAW_DATA_ROOT):
        print(f"❌ 错误: 找不到 {RAW_DATA_ROOT}")
        return

    # 匹配 Sub1-Sub14 文件夹结构
    pattern_raw = os.path.join(RAW_DATA_ROOT, "Sub*", "csv_data", "*.csv")
    all_files = glob.glob(pattern_raw)

    if len(all_files) == 0:
        print("⚠️ 未找到 csv_data，尝试查找 csv_data_normalized...")
        pattern_norm = os.path.join(RAW_DATA_ROOT, "Sub*", "csv_data_normalized", "*.csv")
        all_files = glob.glob(pattern_norm)

    print(f"📄 找到 {len(all_files)} 个文件。")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    count = 0

    for f in tqdm(all_files):
        try:
            df = pd.read_csv(f)
            # 确保至少有4列
            if df.shape[1] < 4: continue

            data = df.values[:, :4]  # 只取前4通道

            # 1. 滤波
            data = apply_filters(data)

            # 2. [核心修改] 使用 StandardScaler 进行标准化
            # 对每个样本独立进行 fit_transform (Instance Normalization)
            # 结果：每个样本的 Mean=0, Std=1
            scaler = StandardScaler()
            data_norm = scaler.fit_transform(data)

            # 3. 扩充并保存
            augmented_list = augment_data(data_norm)

            # 解析文件名以保留标签信息
            base_name = os.path.basename(f)

            for i, aug in enumerate(augmented_list):
                save_name = base_name.replace('.csv', f'_std_aug{i}.npy')
                np.save(os.path.join(OUTPUT_ROOT, save_name), aug)
                count += 1

        except Exception as e:
            # print(f"Skipping {f}: {e}")
            pass

    print(f"✅ 完成！共生成 {count} 个标准化样本。")
    print(f"📂 数据已保存在: {OUTPUT_ROOT}")


if __name__ == "__main__":
    process()