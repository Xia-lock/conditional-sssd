import torch
import torch.nn as nn  # <--- [修复] 补上了这个
import torch.optim as optim  # <--- [修复] 补上了这个
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
import os
import sys
from tqdm import tqdm

# 导入 SSSD 组件
# 确保 SSSD_Unified.py 和 generate_sssd.py 在同一目录
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from SSSD_Unified import Config, SSSD_Model, EMGDataset
from generate_sssd import Sampler

cfg = Config()


# ==========================================
# 0. 辅助分类器 (用于计算 TSTR)
# ==========================================
class EvalGRU(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_dim, 128, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1])


def train_eval_model(train_X, train_y, test_X, test_y, epochs=40):
    """ 训练分类器并返回准确率 """
    # 动态确定分类数 (Easy Mode 下通常是 3: 0,1,2)
    num_classes = int(max(train_y.max(), test_y.max()) + 1)

    model = EvalGRU(train_X.shape[2], num_classes).to(cfg.device)
    opt = optim.Adam(model.parameters(), lr=0.001)
    crit = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(train_X).float().to(cfg.device), torch.tensor(train_y).long().to(cfg.device))
    dl = DataLoader(ds, batch_size=256, shuffle=True)

    print(f"   --> 正在训练评估分类器 ({num_classes}分类)...")
    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            opt.zero_grad();
            loss = crit(model(bx), by);
            loss.backward();
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(test_X).float().to(cfg.device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    acc = accuracy_score(test_y, preds)
    return acc, preds


# ==========================================
# 1. 核心评估流程
# ==========================================
def evaluate():
    print("🚀 开始 Easy Mode 专属评估 (V2 - Fixed)...")

    # --- A. 准备数据 ---
    print("⏳ 正在加载真实数据 (Real)...")
    dataset = EMGDataset(cfg.data_root, seq_len=cfg.seq_len)
    if len(dataset) == 0: return

    # 抽取数据
    loader = DataLoader(dataset, batch_size=2000, shuffle=True)
    try:
        real_X, real_y_g, real_y_p = next(iter(loader))
    except StopIteration:
        print("❌ 数据不足！");
        return

    real_X = real_X.to(cfg.device)
    real_y_g = real_y_g.to(cfg.device)
    real_y_p = real_y_p.to(cfg.device)

    print(f"✅ 真实数据加载完毕: {real_X.shape} (包含手势: {torch.unique(real_y_g).cpu().numpy()})")

    # --- B. 镜像生成 ---
    print("⏳ 正在生成对应的合成数据 (Synthetic)...")
    model = SSSD_Model().to(cfg.device)
    path = os.path.join(cfg.save_model_path, "sssd_model.pth")
    if not os.path.exists(path):
        print(f"❌ 未找到权重: {path}");
        return
    model.load_state_dict(torch.load(path, map_location=cfg.device))
    model.eval()

    sampler = Sampler(model)

    # 批量生成 (CFG Scale = 4.0)
    img = torch.randn_like(real_X)
    timesteps = cfg.timesteps

    for i in tqdm(reversed(range(0, timesteps)), desc='Denoising', total=timesteps):
        t = torch.full((real_X.shape[0],), i, device=cfg.device, dtype=torch.long)
        # 关键：启用 CFG (scale=4.0)
        img = sampler.p_sample_cfg(img, t, i, real_y_g, real_y_p, guidance_scale=4.0)

    fake_X = img.cpu().numpy()
    real_X_np = real_X.cpu().numpy()
    real_y_g_np = real_y_g.cpu().numpy()

    print("✅ 数据准备完成！")

    # ==========================================
    # C. 核心指标 1: TSTR (有效性)
    # ==========================================
    print("\n📊 [Metric 1] TSTR (Train Synthetic, Test Real)...")
    acc, preds = train_eval_model(fake_X, real_y_g_np, real_X_np, real_y_g_np, epochs=40)
    print(f"🏆 Easy Mode TSTR Accuracy: {acc:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(real_y_g_np, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['G0', 'G1', 'G2'], yticklabels=['G0', 'G1', 'G2'])
    plt.title(f"TSTR Confusion Matrix (Acc={acc:.4f})")
    plt.xlabel("Predicted (Model trained on Syn)");
    plt.ylabel("True (Real)")
    plt.savefig("eval_v2_tstr.png")
    print("   -> 混淆矩阵: eval_v2_tstr.png")

    # ==========================================
    # D. 核心指标 2: t-SNE (按类别着色!)
    # ==========================================
    print("\n🎨 [Metric 2] 绘制 t-SNE (按手势着色)...")
    vis_n = 300  # 每类取一点，避免太乱

    # 筛选索引
    idx_r = np.random.choice(len(real_X_np), vis_n, replace=False)
    idx_f = np.random.choice(len(fake_X), vis_n, replace=False)

    X_vis = np.concatenate([real_X_np[idx_r], fake_X[idx_f]])
    y_vis = np.concatenate([real_y_g_np[idx_r], real_y_g_np[idx_f]])
    # 0=Real, 1=Fake
    source_vis = np.concatenate([np.zeros(vis_n), np.ones(vis_n)])

    # 展平
    X_vis_flat = X_vis.reshape(len(X_vis), -1)

    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
    X_emb = tsne.fit_transform(X_vis_flat)

    plt.figure(figsize=(10, 8))

    # 颜色映射: G0=红, G1=绿, G2=蓝
    colors = ['#FF0000', '#00FF00', '#0000FF']
    labels = ['Gesture 0', 'Gesture 1', 'Gesture 2']

    for g in [0, 1, 2]:
        # 画真实数据 (圆点)
        mask = (y_vis == g) & (source_vis == 0)
        if np.sum(mask) > 0:
            plt.scatter(X_emb[mask, 0], X_emb[mask, 1], c=colors[g], marker='o',
                        s=30, alpha=0.4, label=f'Real {labels[g]}')

        # 画生成数据 (叉号)
        mask = (y_vis == g) & (source_vis == 1)
        if np.sum(mask) > 0:
            plt.scatter(X_emb[mask, 0], X_emb[mask, 1], c=colors[g], marker='x',
                        s=40, alpha=0.8, label=f'Syn {labels[g]}')

    plt.legend()
    plt.title(f"t-SNE: Real(o) vs Synthetic(x) by Gesture")
    plt.savefig("eval_v2_tsne_class.png")
    print("   -> t-SNE 图: eval_v2_tsne_class.png")

    # ==========================================
    # ==========================================
    # E. 核心指标 3: 波形细节对比 (修复版)
    # ==========================================
    print("\n🌊 [Metric 3] 绘制波形细节对比 (3x2 Grid)...")

    target_gestures = [0, 1, 2]
    colors = ['#FF0000', '#00FF00', '#0000FF']  # 红绿蓝

    # 1. 创建画布：3行(手势) x 2列(真/假)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True)
    fig.suptitle('Waveform Comparison: Real (Left) vs Synthetic (Right)', fontsize=16)

    # 2. 遍历填充子图
    for i, g_id in enumerate(target_gestures):
        # 找到该手势的所有样本索引
        idx_r = np.where(real_y_g_np == g_id)[0]

        if len(idx_r) > 0:
            # 随机选一个样本用于展示
            sample_idx = np.random.choice(idx_r)

            # --- 左列：真实数据 (Real) ---
            # 使用二维索引 axes[行, 列]
            ax_real = axes[i, 0]
            # 只画第1通道 (Channel 0) 保持清晰
            ax_real.plot(real_X_np[sample_idx, :, 0], color=colors[i], alpha=0.8)
            ax_real.set_ylabel(f'Gesture {g_id}\nAmplitude')
            ax_real.grid(True, alpha=0.3)

            # 仅第一行设置标题
            if i == 0: ax_real.set_title("Real Data (Ground Truth)")

            # --- 右列：合成数据 (Synthetic) ---
            # 因为是镜像生成的，对应位置的 fake 数据也是同一个手势
            ax_fake = axes[i, 1]
            ax_fake.plot(fake_X[sample_idx, :, 0], color=colors[i], linestyle='-', alpha=0.8)
            ax_fake.grid(True, alpha=0.3)

            if i == 0: ax_fake.set_title("SSSD Generated")

    plt.tight_layout()
    plt.savefig("eval_easy_waveforms.png")
    print("   -> 波形对比大图已保存: eval_easy_waveforms.png")

    print("\n✅ 所有 V2 评估完成！")


if __name__ == "__main__":
    evaluate()