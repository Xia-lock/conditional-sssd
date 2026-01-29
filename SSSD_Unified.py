import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.fft
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob
import math
from tqdm import tqdm
import platform
import matplotlib.pyplot as plt  # [修复] 补上引用


# ==============================================================================
# 1. 配置中心
# ==============================================================================
class Config:
    IS_LOCAL = platform.system() == 'Windows'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_name = "SSSD_GlobalNorm_v1"

    if IS_LOCAL:
        data_root = "./Global_Processed_Data"
        save_model_path = "./checkpoints_sssd"
        save_data_path = "./samples_sssd"
        batch_size = 4;
        max_steps = 100;
        num_workers = 0
    else:
        # [修改] 指向新的全局归一化数据
        data_root = "/root/autodl-tmp/Conditional-SSSD/Global_Processed_Data"
        save_model_path = "/root/autodl-tmp/Conditional-SSSD/checkpoints"
        save_data_path = "/root/autodl-tmp/Conditional-SSSD/samples"
        batch_size = 16
        max_steps = 30000
        num_workers = 4

    feature_dim = 4
    seq_len = 2048  # 保持长序列
    num_gestures = 7
    num_postures = 10

    d_model = 256
    n_layers = 8
    dropout = 0.1

    timesteps = 1000
    beta_start = 0.0001
    beta_end = 0.02
    lr = 1e-4
    p_uncond = 0.2

    w_env = 50.0  # 包络损失
    w_spec = 1.0  # 频谱损失


cfg = Config()
os.makedirs(cfg.save_model_path, exist_ok=True)
os.makedirs(cfg.save_data_path, exist_ok=True)


# ==============================================================================
# 2. 数据加载器
# ==============================================================================
class EMGDataset(Dataset):
    def __init__(self, root_dir, seq_len=2048):
        self.seq_len = seq_len
        self.files = []
        search_pattern = os.path.join(root_dir, "*.npy")
        all_files = glob.glob(search_pattern)

        # Easy Mode (0,1,2)
        TARGETS = [0, 1, 2]
        for f in all_files:
            try:
                name = os.path.basename(f)
                g_str = [s for s in name.split('_') if s.startswith('Gest')][0]
                g_idx = int(g_str.replace('Gest', '')) - 1
                if g_idx in TARGETS: self.files.append(f)
            except:
                pass
        print(f"✅ 加载 {len(self.files)} 个样本 (Global Norm, Easy Mode).")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        try:
            path = self.files[idx]
            filename = os.path.basename(path)
            parts = filename.split('_')
            p_idx = int([s for s in parts if s.startswith('Pos')][0].replace('Pos', '')) - 1
            g_idx = int([s for s in parts if s.startswith('Gest')][0].replace('Gest', '')) - 1

            data = np.load(path)
            if data.shape[0] > self.seq_len:
                start = np.random.randint(0, data.shape[0] - self.seq_len)
                data = data[start:start + self.seq_len]
            else:
                pad = np.zeros((self.seq_len - data.shape[0], data.shape[1]))
                data = np.concatenate([data, pad], axis=0)
            return torch.tensor(data, dtype=torch.float32), g_idx, p_idx
        except:
            return torch.zeros((self.seq_len, cfg.feature_dim)), 0, 0


# ==============================================================================
# 3. 模型定义 (保持 FiLM + S4)
# ==============================================================================
class FiLM(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.scale = nn.Linear(d_model, d_model)
        self.shift = nn.Linear(d_model, d_model)

    def forward(self, x, cond):
        return x * (1 + self.scale(cond)) + self.shift(cond)


class S4Layer(nn.Module):
    def __init__(self, d_model, l_max):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(d_model, l_max // 2 + 1, dtype=torch.cfloat))
        self.output_linear = nn.Linear(d_model, d_model)
        self.activation = nn.GELU();
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, u):
        u_f = torch.fft.rfft(u.permute(0, 2, 1), n=u.size(1))
        y_f = u_f * self.kernel
        y = torch.fft.irfft(y_f, n=u.size(1))[:, :, :u.size(1)].permute(0, 2, 1)
        return self.layer_norm(u + self.output_linear(self.activation(y)))


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__();
        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=time.device) * -emb)
        emb = time[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class SSSD_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(cfg.feature_dim, cfg.d_model)
        self.time_mlp = nn.Sequential(TimeEmbedding(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU())
        self.gesture_emb = nn.Embedding(cfg.num_gestures + 1, cfg.d_model)
        self.posture_emb = nn.Embedding(cfg.num_postures + 1, cfg.d_model)
        self.layers = nn.ModuleList([S4Layer(cfg.d_model, cfg.seq_len) for _ in range(cfg.n_layers)])
        self.films = nn.ModuleList([FiLM(cfg.d_model) for _ in range(cfg.n_layers)])
        self.final_proj = nn.Linear(cfg.d_model, cfg.feature_dim)

    def forward(self, x, t, y_g, y_p):
        x = self.input_proj(x)
        cond = self.time_mlp(t).unsqueeze(1) + self.gesture_emb(y_g).unsqueeze(1) + self.posture_emb(y_p).unsqueeze(1)
        h = x
        for layer, film in zip(self.layers, self.films):
            h = film(h, cond);
            h = layer(h)
        return self.final_proj(h)


# ==============================================================================
# 4. 训练逻辑 (修复作用域问题)
# ==============================================================================

# [核心修复] 移到类外面，变成全局函数
def compute_envelope_loss(real, recon):
    real_abs = torch.abs(real)
    recon_abs = torch.abs(recon)
    real_env = F.avg_pool1d(real_abs.permute(0, 2, 1), kernel_size=50, stride=25)
    recon_env = F.avg_pool1d(recon_abs.permute(0, 2, 1), kernel_size=50, stride=25)
    return F.mse_loss(recon_env, real_env)


# [核心修复] 移到类外面，变成全局函数
def compute_spectral_loss(real, syn):
    real_fft = torch.fft.rfft(real, dim=1)
    syn_fft = torch.fft.rfft(syn, dim=1)
    return torch.mean((torch.abs(real_fft) - torch.abs(syn_fft)) ** 2)


class DiffusionTrainer:
    def __init__(self, model):
        self.model = model
        self.timesteps = cfg.timesteps
        self.device = cfg.device
        self.betas = torch.linspace(cfg.beta_start, cfg.beta_end, self.timesteps).to(cfg.device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x_start, t, noise=None):
        if noise is None: noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod[t])[:, None, None]
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1. - self.alphas_cumprod[t])[:, None, None]
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, x_start, t, y_g, y_p):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)

        mask = torch.rand(y_g.shape[0]).to(cfg.device) < cfg.p_uncond
        y_g_in = y_g.clone();
        y_p_in = y_p.clone()
        y_g_in[mask] = cfg.num_gestures;
        y_p_in[mask] = cfg.num_postures

        predicted_noise = self.model(x_noisy, t, y_g_in, y_p_in)
        loss_noise = F.mse_loss(predicted_noise, noise)

        sqrt_recip = torch.sqrt(1. / self.alphas_cumprod[t])[:, None, None]
        sqrt_recipm1 = torch.sqrt(1. / self.alphas_cumprod[t] - 1)[:, None, None]
        x_recon = sqrt_recip * x_noisy - sqrt_recipm1 * predicted_noise

        # 现在可以直接调用了
        loss_env = compute_envelope_loss(x_start, x_recon)
        loss_spec = compute_spectral_loss(x_start, x_recon)

        return loss_noise + cfg.w_env * loss_env + cfg.w_spec * loss_spec


def train():
    dataset = EMGDataset(cfg.data_root, seq_len=cfg.seq_len)
    if len(dataset) == 0: return
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)

    model = SSSD_Model().to(cfg.device)
    diffusion = DiffusionTrainer(model)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    print(f"\n🔥 启动训练 (Global Norm, Easy Mode)...")
    model.train()
    loader_iter = iter(dataloader)
    loss_history = []

    for step in tqdm(range(cfg.max_steps)):
        try:
            x, g, p = next(loader_iter)
        except:
            loader_iter = iter(dataloader); x, g, p = next(loader_iter)

        x = x.to(cfg.device);
        g = g.to(cfg.device);
        p = p.to(cfg.device)
        t = torch.randint(0, cfg.timesteps, (x.shape[0],), device=cfg.device).long()

        loss = diffusion.p_losses(x, t, g, p)
        loss_history.append(loss.item())
        optimizer.zero_grad();
        loss.backward();
        optimizer.step()

        if step % 500 == 0: print(f"Step {step} | Loss: {loss.item():.6f}")

    torch.save(model.state_dict(), os.path.join(cfg.save_model_path, "sssd_model.pth"))

    # 绘制 Loss
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, alpha=0.5)
    plt.title("Training Loss")
    plt.savefig(os.path.join(cfg.save_data_path, "loss.png"))
    print("✅ 训练完成！")


if __name__ == "__main__":
    train()