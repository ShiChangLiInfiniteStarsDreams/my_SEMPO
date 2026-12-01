from torch import nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    """
    SwiGLU FFN: down( SiLU(W_gate x) * (W_up x) )
    w_in 同时算 gate 和 up，等价于两个 Linear(d_model, d_ff) 拼接
    """
    def __init__(self, d_model, d_ff, bias=True, dropout=0.):
        super().__init__()
        self.w_in = nn.Linear(d_model, 2 * d_ff, bias=bias)
        self.w_out = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, up = self.w_in(x).chunk(2, dim=-1)   # 各 [.., d_ff]
        return self.dropout(self.w_out(F.silu(gate) * up))