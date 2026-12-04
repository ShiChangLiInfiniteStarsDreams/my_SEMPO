import re, os
import torch
from torch import nn
import torch.nn.functional as F
from layers.FAN import main_freq_part, MLPfreq
from layers.SEMPO_EncDec import TSTEncoder, TowerEncoder, MixtrueExpertsLayer, PredictionHead, PretrainHead
from layers.pos_encoding import positional_encoding


class Model(nn.Module):
    """
    SEMPO + FAN —— 「一个 horizon 一个 FAN（MLP）」版本（最忠实对齐原论文）。

    原论文做法：每个预测长度 H 单独一个 FAN，MLP 输出长度 = H = 主干预测长度，天然 1:1 对齐。
    SEMPO 有 4 个主要预测窗口（96/192/336/720，外加退化头 1），所以这里：
      - 归一化（FFT 输入）只做 1 次，所有 horizon 共享；
      - 每个 horizon 一个独立的 MLP（seq_len → 自己的 h），各自预测自己的非平稳分量；
      - 每个头用自己的 MLP 输出做反归一化，监督长度 = 该头预测长度，完全对齐。

    FAN 只在 tuning 阶段生效（is_pretraining == 0）；下游退回 pred_len（fan_loss）。

    Output dimension:
         [bs x target_dim x nvars] for prediction
         [bs x num_patch x n_vars x patch_len] for pretrain
    """
    def __init__(self, configs):

        super().__init__()

        assert configs.head_type in ['pretrain', 'prediction'], 'head type should be either pretrain or prediction'
        n_heads:int = 16
        head_dropout:float = 0.2
        individual:bool = False
        d_ff:int = 256
        norm:str = 'RMSNorm'
        attn_dropout:float = 0.
        dropout1:float = 0.
        dropout2:float = 0.2
        act:str = "silu"
        res_attention:bool = True
        pre_norm:bool = True
        store_attn:bool = False
        pe:str = 'zeros'
        learn_pe:bool = True
        self.freq_num:int = 4
        self.n_vars = configs.c_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.label_len = configs.label_len
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.d_model = configs.d_model
        self.head_type = configs.head_type
        self.e_layers = configs.e_layers
        self.d_layers = configs.d_layers
        self.domain_len = configs.domain_len
        self.horizon_lengths = configs.horizon_lengths

        # FAN 只在 tuning 阶段生效（替换 RevIN）
        self.apply_fan = (getattr(configs, 'is_pretraining', 0) == 0)
        self.fan_topk = getattr(configs, 'fan_topk', 20)
        # 辅助 loss 权重（默认 1.0，可调）
        self.fan_lambda = getattr(configs, 'fan_lambda', 1.0)

        # 每个 horizon 一个 MLP（共享归一化，避免重复 FFT）
        self.fan_mlps = nn.ModuleList([
            MLPfreq(seq_len=self.seq_len, pred_len=h, enc_in=self.n_vars)
            for h in self.horizon_lengths
        ])
        # 中间量
        self.x_non = None                  # 共享的输入非平稳 [B, seq_len, N]
        self.pred_nonstats = {}            # 每个 horizon 的预测非平稳 {h: [B, h, N]}
        self.pred_residuals = {}           # 每个 horizon 的残差 {h: [B, h, N]}

        # Projection
        self.projection_x = nn.Linear(self.seq_len, self.seq_len)

        # Patching
        self.patch_num = (max(self.seq_len, self.patch_len) - self.patch_len) // self.stride + 1
        tgt_len = self.patch_len  + self.stride * (self.patch_num - 1)
        self.s_begin = self.seq_len - tgt_len

        # Positional encoding
        self.W_pos = positional_encoding(pe, learn_pe, self.patch_num * self.n_vars, self.d_model)

        # Residual dropout
        self.dropout1 = nn.Dropout(dropout1)

        # Input encoding
        self.patch_embed = nn.Linear(self.patch_len, self.d_model)

        # Encoder
        self.encoder = TSTEncoder(self.d_model, n_heads=n_heads, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                  dropout=dropout1, pre_norm=pre_norm, activation=act, res_attention=res_attention,
                                  n_layers=self.e_layers, store_attn=store_attn)
        self.decoder = TowerEncoder(self.d_model, n_heads=n_heads, d_ff=d_ff, norm=norm, attn_dropout=attn_dropout,
                                dropout=dropout1, pre_norm=pre_norm, activation=act, res_attention=res_attention,
                                n_layers=self.d_layers, store_attn=store_attn)
        self.head = PretrainHead(self.d_model, self.patch_len, head_dropout)


        self.freq_len = self.seq_len // 2 + 1
        self.theta = nn.Parameter(torch.rand(1))
        self.tau_main = nn.Parameter(torch.rand(self.freq_num) * (self.seq_len // 2 + 1))
        self.mu_main = nn.Parameter(torch.bernoulli(torch.full((self.freq_num, self.freq_len), 0.5)))
        self.tau_res = nn.Parameter(torch.rand(self.freq_num) * (self.seq_len // 2 + 1))
        self.mu_res = nn.Parameter(torch.bernoulli(torch.full((self.freq_num, self.freq_len), 0.5)))

        # load weight：复用 SwiGLU 版预训练主干
        if configs.data == 'UTSD':
            setting = re.sub(r'_FAN_PerHorizon_', '_SEMPO_CL_SwiGLU_', configs.setting)
            ckpt_path = os.path.join(configs.checkpoints, setting, 'checkpoint.pth')
            print('loading pretrained encoder-decoder from {}'.format(ckpt_path))
            state_dict = torch.load(ckpt_path)

            modules_to_load = {
                "module.W_pos": self.W_pos,
                "module.theta": self.theta,
                "module.tau_main": self.tau_main,
                "module.mu_main": self.mu_main,
                "module.tau_res": self.tau_res,
                "module.mu_res": self.mu_res,
                "module.patch_embed": self.patch_embed,
                "module.encoder": self.encoder,
                "module.decoder": self.decoder,
                "module.head": self.head,
            }
            for prefix, target in modules_to_load.items():
                if isinstance(target, torch.nn.Module):
                    module_state_dict = {
                        k.replace(f"{prefix}.", ""): v for k, v in state_dict.items() if k.startswith(prefix)
                    }
                    target.load_state_dict(module_state_dict, strict=True)
                else:
                    target.data.copy_(state_dict[prefix])

        # Frozen
        for param in [self.W_pos, self.theta, self.tau_main, self.mu_main, self.tau_res, self.mu_res]:
            param.requires_grad = False
        for module in [self.patch_embed, self.encoder, self.decoder, self.head]:
            for param in module.parameters():
                param.requires_grad = False

        # Prefix
        self.domain_EnMoE = MixtrueExpertsLayer(prefix_projection=True, num_virtual_tokens=self.domain_len,
                            token_dim=self.d_model, encoder_hidden_size=self.d_model, n_layers=self.e_layers)
        self.domain_DeMoE = MixtrueExpertsLayer(prefix_projection=True, num_virtual_tokens=self.domain_len,
                            token_dim=self.d_model, encoder_hidden_size=self.d_model, n_layers=self.d_layers)
        self.domain_tokens = torch.arange(self.domain_len).long()
        self.dropout2 = nn.Dropout(dropout2)

        # Head
        pretrain_head_list = []
        for horizon_length in self.horizon_lengths:
            pretrain_head_list.append(PredictionHead(individual, self.n_vars, self.d_model, self.patch_num, horizon_length, head_dropout))
        self.pretrain_heads = nn.ModuleList(pretrain_head_list)


    def mixture_of_experts(self, x, bs, encode=True):
        if encode:
            past_key_values = self.domain_EnMoE(x, self.domain_tokens.to(x.device))
            past_key_values = past_key_values.view(self.e_layers, 2, bs * self.freq_num, -1, self.d_model)
        else:
            x = x.reshape(bs, -1, self.d_model)
            past_key_values = self.domain_DeMoE(x, self.domain_tokens.to(x.device))
            past_key_values = past_key_values.view(self.d_layers, 2, bs, -1, self.d_model)
        past_key_values = self.dropout2(past_key_values)
        return past_key_values

    def adaptive_energy_mask(self, z):
        bs, _, _ = z.shape
        energy = torch.abs(z).pow(2).sum(dim=-1)
        flat_energy = energy.view(bs, -1)
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]
        median_energy = median_energy.view(bs, 1)
        normalized_energy = energy / (median_energy + 1e-6)
        energy_mask = ((normalized_energy > self.theta).float() - self.theta).detach() + self.theta
        energy_mask = energy_mask.unsqueeze(-1)
        return energy_mask

    def adaptive_frequency_mask(self, z, tau, mu):
        freq_num, bs, freq_len, patch_num = z.shape
        freq_indices = torch.arange(freq_len, device=z.device).unsqueeze(0).unsqueeze(2).expand(bs, -1, patch_num)
        tau = tau.view(freq_num, 1, 1, 1).expand(-1, bs, freq_len, patch_num)
        mu = mu.view(freq_num, 1, freq_len, 1).expand(-1, bs, -1, patch_num)
        freq_mask = torch.where(
            mu == 1,
            (freq_indices < tau).float(),
            (freq_indices >= tau).float()
        )
        return freq_mask

    def decomposed_frequency_learning(self, x):
        bs, seq_len, n_vars = x.shape
        z = torch.fft.rfft(x, dim=1, norm='ortho')
        energy_mask = self.adaptive_energy_mask(z)
        z_main = z * energy_mask
        z_res = z - z_main
        z_res = z_res.unsqueeze(0).expand(self.freq_num, -1, -1, -1)
        z_main = z_main.unsqueeze(0).expand(self.freq_num, -1, -1, -1)
        main_freq_mask = self.adaptive_frequency_mask(z_main, self.tau_main, self.mu_main)
        res_freq_mask = self.adaptive_frequency_mask(z_res, self.tau_res, self.mu_res)
        z = z_main * main_freq_mask + z_res * res_freq_mask
        x = torch.fft.irfft(z, n=seq_len, dim=2, norm='ortho')
        return x

    def fan_loss(self, true):
        """下游单 horizon（pred_len）辅助 loss。true: [B, pred_len, N]。"""
        if not self.apply_fan:
            return torch.zeros((), device=true.device)
        pred_res = self.pred_residuals.get(self.pred_len)
        pred_non = self.pred_nonstats.get(self.pred_len)
        if pred_res is None or pred_non is None:
            return torch.zeros((), device=true.device)
        res, non = main_freq_part(true, self.fan_topk, True)
        return self.fan_lambda * (F.mse_loss(pred_non, non) + F.mse_loss(res, pred_res))

    def fan_loss_multi(self, true_list):
        """stage 2（head_type='pretrain'）：每个 horizon 用自己的 MLP，各自监督。

        每个 horizon 独立：MLP_h 输出 h 步，与 h 头预测长度、h target 分解长度完全对齐。
        """
        if not self.apply_fan:
            return torch.zeros((), device=true_list[0].device)
        total = torch.zeros((), device=true_list[0].device)
        for j, h in enumerate(self.horizon_lengths):
            if h == 1:          # h=1 窗口 FFT 只有 DC（non=x, res=0），退化，跳过
                continue
            true_h = true_list[j][:, -h:, :]           # [B, h, N]
            res_h, non_h = main_freq_part(true_h, self.fan_topk, True)
            total = total + (F.mse_loss(self.pred_nonstats[h], non_h)
                             + F.mse_loss(res_h, self.pred_residuals[h]))
        return self.fan_lambda * total


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # FAN 归一化（替换 RevIN，仅 tuning 阶段生效）
        if self.apply_fan:
            x_res, x_non = main_freq_part(x_enc, self.fan_topk, True)   # 共享归一化：1 次 FFT
            self.x_non = x_non
            # 每个 horizon 的 MLP 预测自己的非平稳
            self.pred_nonstats = {}
            for h, mlp in zip(self.horizon_lengths, self.fan_mlps):
                self.pred_nonstats[h] = mlp(
                    x_non.transpose(1, 2), x_enc.transpose(1, 2)
                ).transpose(1, 2)                                       # [B, h, N]
            x = x_res
        else:
            x = x_enc

        # projection
        x = self.projection_x(x.permute(0, 2, 1)).permute(0, 2, 1)

        # decomposed frequency learning
        x = self.decomposed_frequency_learning(x)

        # do patching
        x = x[:, :, self.s_begin:, :]
        x = x.unfold(dimension=2, size=self.patch_len, step=self.stride)
        freq_num, bs, patch_num, n_vars, patch_len = x.shape
        x = x.reshape(-1, patch_num, n_vars, patch_len)

        # patch embedding
        x = self.patch_embed(x)

        # pos embedding
        x = x.transpose(1, 2)
        u = torch.reshape(x, (-1, n_vars * patch_num, self.d_model))
        u = self.dropout1(u + self.W_pos)

        # domain prefix, concat in K and V
        u_d = self.mixture_of_experts(u, bs=bs, encode=True)

        # encoder
        x = self.encoder(u, u_d)
        x = x.reshape(-1, n_vars, patch_num, self.d_model)
        x = x.permute(0, 1, 3, 2)

        # multi-scale frequency aggregation
        x = x.view(-1, bs, n_vars, self.d_model, patch_num).mean(dim=0)

        # domain prefix, concat in K and V
        x_d = self.mixture_of_experts(x, bs=bs, encode=False)

        # decoder
        x = self.decoder(x, x_d)

        # 预测头：每个头用自己的 MLP 的非平稳做反归一化
        if self.apply_fan:
            y = []
            self.pred_residuals = {}
            for h, head in zip(self.horizon_lengths, self.pretrain_heads):
                head_out = head(x)                       # [B, h, N]
                self.pred_residuals[h] = head_out
                y.append(head_out + self.pred_nonstats[h])   # [B, h, N] + [B, h, N]，长度天然对齐
        else:
            y = [head(x) for head in self.pretrain_heads]

        # 重建头：加回「输入的非平稳分量」
        x = self.head(x)
        x = x.reshape(bs, patch_num * patch_len, n_vars)
        if self.apply_fan:
            x = x + self.x_non

        return y,  x
