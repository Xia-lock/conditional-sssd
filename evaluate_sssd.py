import torch
import torch.nn as nn
import torch.optim as optim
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
    # 动态确定分类数 (Easy Mode 下应该是 3)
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
    print("🚀 开始 Easy Mode 专属评估...")

    # --- A. 准备数据 ---
    # 1. 加载真实数据 (EMGDataset 已经过滤了只剩 0,1,2)
    print("⏳ 正在加载真实数据 (Real)...")
    dataset = EMGDataset(cfg.data_root, seq_len=cfg.seq_len)
    if len(dataset) == 0: return

    # 抽取足够多的数据用于 TSTR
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

    # 2. 镜像生成 (Mirror Generation)
    print("⏳ 正在生成对应的合成数据 (Synthetic)...")
    model = SSSD_Model().to(cfg.device)
    path = os.path.join(cfg.save_model_path, "sssd_model.pth")
    if not os.path.exists(path):
        print(f"❌ 未找到权重: {path}");
        return
    model.load_state_dict(torch.load(path, map_location=cfg.device))
    model.eval()

    sampler = Sampler(model)

    # 批量生成
    img = torch.randn_like(real_X)
    timesteps = cfg.timesteps

    for i in tqdm(reversed(range(0, timesteps)), desc='Denoising', total=timesteps):
        t = torch.full((real_X.shape[0],), i, device=cfg.device, dtype=torch.long)
        # CFG Scale = 4.0 保证可控性
        img = sampler.p_sample_cfg(img, t, i, real_y_g, real_y_p, guidance_scale=4.0)

    fake_X = img.cpu().numpy()
    real_X_np = real_X.cpu().numpy()
    real_y_g_np = real_y_g.cpu().numpy()

    print("✅ 数据准备完成！开始计算指标...")

    # --- B. 核心指标 1: TSTR (有效性) ---
    print("\n📊 [Metric 1] TSTR (Train Synthetic, Test Real)...")
    acc, preds = train_eval_model(fake_X, real_y_g_np, real_X_np, real_y_g_np, epochs=40)
    print(f"🏆 Easy Mode TSTR Accuracy: {acc:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(real_y_g_np, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['G0', 'G1', 'G2'], yticklabels=['G0', 'G1', 'G2'])
    plt.title(f"TSTR Confusion Matrix (Acc={acc:.2f})")
    plt.xlabel("Predicted (Model trained on Syn)");
    plt.ylabel("True (Real)")
    plt.savefig("eval_easy_tstr.png")
    print("   -> 混淆矩阵已保存: eval_easy_tstr.png")

    # --- C. 核心指标 2: t-SNE (分布重叠) ---
    print("\n🎨 [Metric 2] 绘制 t-SNE 分布图...")
    # 只取前 600 个点画图 (每类约200个)
    vis_n = 600
    X_vis = np.concatenate([real_X_np[:vis_n], fake_X[:vis_n]])
    # 展平
    X_vis_flat = X_vis.reshape(len(X_vis), -1)

    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
    X_emb = tsne.fit_transform(X_vis_flat)

    plt.figure(figsize=(10, 6))
    # 绘制真实数据 (圆点)
    plt.scatter(X_emb[:vis_n, 0], X_emb[:vis_n, 1], c='red', alpha=0.4, label='Real (0,1,2)')
    # 绘制生成数据 (叉号)
    plt.scatter(X_emb[vis_n:, 0], X_emb[vis_n:, 1], c='blue', marker='x', alpha=0.6, label='Synthetic (0,1,2)')
    plt.legend()
    plt.title(f"t-SNE: Real vs Synthetic (Easy Mode)")
    plt.savefig("eval_easy_tsne.png")
    print("   -> t-SNE 图已保存: eval_easy_tsne.png")

    # --- D. 核心指标 3: 波形直观对比 (Waveform Comparison) ---
    print("\n🌊 [Metric 3] 绘制波形对比图 (Waveform Grid)...")
    # 我们为 0, 1, 2 每个手势画一张对比图
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, sharey=True)
    fig.suptitle('Waveform Comparison: Real (Left) vs Synthetic (Right)', fontsize=16)

    target_gestures = [0, 1, 2]

    for row, g_id in enumerate(target_gestures):
        # 找到该手势的索引
        idx_g = np.where(real_y_g_np == g_id)[0]
        if len(idx_g) > 0:
            # 随机选一个样本
            sample_idx = np.random.choice(idx_g)

            # 画真实 (Real) - 只画第1通道
            axes[row, 0].plot(real_X_np[sample_idx, :, 0], color='red', alpha=0.8)
            axes[row, 0].set_ylabel(f'Gesture {g_id}')
            axes[row, 0].grid(True, alpha=0.3)
            if row == 0: axes[row, 0].set_title("Real Data")

            # 画生成 (Synthetic) - 对应位置的样本 (因为我们是镜像生成的，标签一样)
            axes[row, 1].plot(fake_X[sample_idx, :, 0], color='blue', alpha=0.8)
            axes[row, 1].grid(True, alpha=0.3)
            if row == 0: axes[row, 1].set_title("Synthetic Data")

    plt.tight_layout()
    plt.savefig("eval_easy_waveforms.png")
    print("   -> 波形对比图已保存: eval_easy_waveforms.png")

    print("\n✅ 所有评估完成！")


if __name__ == "__main__":
    evaluate()