import torch
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from SSSD_Unified import Config, SSSD_Model

cfg = Config()


class Sampler:
    def __init__(self, model):
        self.model = model
        self.timesteps = cfg.timesteps
        self.device = cfg.device
        self.betas = torch.linspace(cfg.beta_start, cfg.beta_end, self.timesteps).to(self.device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

    @torch.no_grad()
    def p_sample_cfg(self, x, t, t_index, y_g, y_p, guidance_scale=3.0):
        y_g_null = torch.full_like(y_g, cfg.num_gestures)
        y_p_null = torch.full_like(y_p, cfg.num_postures)

        noise_cond = self.model(x, t, y_g, y_p)
        noise_uncond = self.model(x, t, y_g_null, y_p_null)
        predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        model_mean = self.sqrt_recip_alphas[t_index] * (
                x - self.betas[t_index] * predicted_noise / torch.sqrt(1. - self.alphas_cumprod[t_index])
        )

        if t_index == 0:
            return model_mean
        else:
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(self.posterior_variance[t_index]) * noise

    @torch.no_grad()
    def sample(self, num_samples, gesture_label, posture_label, guidance_scale=4.0):
        print(f"🎨 生成: G{gesture_label}-P{posture_label}")
        img = torch.randn((num_samples, cfg.seq_len, cfg.feature_dim), device=self.device)
        y_g = torch.full((num_samples,), gesture_label, dtype=torch.long).to(self.device)
        y_p = torch.full((num_samples,), posture_label, dtype=torch.long).to(self.device)

        for i in tqdm(reversed(range(0, self.timesteps)), desc='Denoising', total=self.timesteps):
            t = torch.full((num_samples,), i, device=self.device, dtype=torch.long)
            img = self.p_sample_cfg(img, t, i, y_g, y_p, guidance_scale)
        return img.cpu().numpy()


def main():
    model = SSSD_Model().to(cfg.device)
    path = os.path.join(cfg.save_model_path, "sssd_model.pth")
    if not os.path.exists(path): return
    model.load_state_dict(torch.load(path, map_location=cfg.device))
    model.eval()

    sampler = Sampler(model)

    # [核心修改] 只测试手势 0, 1, 2
    for g_id in [0, 1, 2]:
        fake_data = sampler.sample(100, g_id, 0, guidance_scale=6.0)
        np.save(os.path.join(cfg.save_data_path, f"SSSD_Easy_G{g_id}.npy"), fake_data)

    print("✅ Easy Mode 生成测试完成！")


if __name__ == "__main__":
    main()