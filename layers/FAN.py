"""
Frequency Adaptive Normalization (FAN) for non-stationary time series forecasting.

参考论文:
    Weiwei Ye, Songgaojun Deng, Qiaosha Zou, Ning Gui,
    "Frequency Adaptive Normalization For Non-stationary Time Series Forecasting",
    NeurIPS 2024.  官方实现: https://github.com/wayne155/FAN

机制（忠实移植官方实现）：
    1) 对每个样本做 rfft，取振幅最大的 top-K 个频率分量；
    2) 用这 K 个频率 irfft 重构出“非平稳分量” x_non，残差 x_res = x - x_non 更平稳；
    3) 一个小 MLP 同时输入 x_non 与原始 x，预测“未来时刻的非平稳分量”；
    4) 输出时把 backbone 预测的残差与预测的非平稳分量相加。

本文件只依赖 PyTorch，保持自包含，便于作为 SEMPO 的归一化层接入（替换 RevIN）。
"""
import torch
import torch.nn as nn


def main_freq_part(x, k, rfft=True):
    """把 x 分解为 (平稳残差 x_res, 非平稳分量 x_non)。

    Args:
        x: [B, T, N]
        k: top-K 频率分量个数
    Returns:
        x_res: [B, T, N]   x - x_non
        x_non: [B, T, N]   top-K 频率重构出的非平稳分量
    """
    if rfft:
        xf = torch.fft.rfft(x, dim=1)
    else:
        xf = torch.fft.fft(x, dim=1)

    k_values = torch.topk(xf.abs(), k, dim=1)
    indices = k_values.indices

    mask = torch.zeros_like(xf)
    mask.scatter_(1, indices, 1)
    xf_filtered = xf * mask

    if rfft:
        x_non = torch.fft.irfft(xf_filtered, dim=1, n=x.size(1)).real.float()
    else:
        x_non = torch.fft.ifft(xf_filtered, dim=1).real.float()

    x_res = x - x_non
    return x_res, x_non


class MLPfreq(nn.Module):
    """预测未来非平稳分量的小 MLP（结构与官方一致）。"""

    def __init__(self, seq_len, pred_len, enc_in):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = enc_in

        self.model_freq = nn.Sequential(
            nn.Linear(self.seq_len, 64),
            nn.ReLU(),
        )
        self.model_all = nn.Sequential(
            nn.Linear(64 + seq_len, 128),
            nn.ReLU(),
            nn.Linear(128, pred_len),
        )

    def forward(self, main_freq, x):
        # main_freq: [B, N, T],  x: [B, N, T]
        inp = torch.concat([self.model_freq(main_freq), x], dim=-1)
        return self.model_all(inp)  # [B, N, pred_len]


class FAN(nn.Module):
    """FAN 归一化层。

    normalize 去除非平稳分量，denormalize 加回（预测/重建分别处理）。
    """

    def __init__(self, seq_len, pred_len, enc_in, freq_topk=20, rfft=True):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.freq_topk = freq_topk
        self.rfft = rfft

        self.model_freq = MLPfreq(seq_len=seq_len, pred_len=pred_len, enc_in=enc_in)

        # 记录最近一次 normalize/forward 的中间量，供 denormalize / loss 使用
        self.x_non = None                   # 输入的非平稳分量 [B, seq_len, N]
        self.pred_main_freq_signal = None   # 预测的未来非平稳分量 [B, pred_len, N]
        self.pred_residual = None           # backbone 预测的平稳残差 [B, O, N]（由模型 forward 时写入）

    def normalize(self, x):
        """x: [B, T, N] -> x_res: [B, T, N]（更平稳的残差）。"""
        bs, length, dim = x.shape
        x_res, x_non = main_freq_part(x, self.freq_topk, self.rfft)
        self.x_non = x_non
        self.pred_main_freq_signal = self.model_freq(
            x_non.transpose(1, 2), x.transpose(1, 2)
        ).transpose(1, 2)  # [B, pred_len, N]
        return x_res.reshape(bs, length, dim)

    def denormalize(self, x_res):
        """预测输出加回“预测的未来非平稳分量”。x_res: [B, O, N] -> [B, O, N]."""
        return x_res + self.pred_main_freq_signal[:, :x_res.size(1), :]

    def denormalize_recon(self, x_res):
        """重建输出加回“输入的非平稳分量”。x_res: [B, T, N] -> [B, T, N]."""
        return x_res + self.x_non

    def loss(self, true):
        """FAN 非平稳分量监督 loss（论文 Eq.5 的 L_nonstat）。

        true: [B, O, N] 真实预测目标。
        返回 mse(pred_nonstat, true_nonstat) + mse(pred_residual, true_residual)。
        """
        residual, pred_main = main_freq_part(true, self.freq_topk, self.rfft)
        lf = nn.functional.mse_loss
        return (lf(self.pred_main_freq_signal[:, :true.size(1), :], pred_main)
                + lf(residual, self.pred_residual))
