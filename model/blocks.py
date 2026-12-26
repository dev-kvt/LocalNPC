import torch
import torch.nn as nn
from model.attention import CausalSelfAttention, KVCache


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.float()
        rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm_x * rms).type_as(x) * self.weight


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # expand to 4x d_model , apply non-linearity , project back down
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        # residual connection around attention layer
        attention_output, present_key_value = self.attn(
            self.norm1(x), past_key_value=past_key_value, use_cache=use_cache
        )
        x = x + attention_output
        # residual connection around MLP layer
        x = x + self.mlp(self.norm2(x))
        return x, present_key_value