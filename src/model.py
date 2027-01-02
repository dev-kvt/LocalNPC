import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.attention import KVCache
from src.blocks import RMSNorm, TransformerBlock

class GPT(nn.Module):
    def __init__(self , cfg):
        super().__init__()
        self.cfg = cfg

        #look up tables : token identity + token position 
        self.token_embedding = nn.Embedding(cfg.vocab_size , cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.context_len , cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)


        # stack of n identical transformer blocks
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)  # final RMSNorm before output logits


        # project d_model back to vocab_size to score every possible next token 
        self.lm_head = nn.Linear(cfg.d_model , cfg.vocab_size , bias = False)

        #weight tying : share parameters between input embeddings and output embeddings
        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)
        std_scaled = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=std_scaled)
            torch.nn.init.normal_(block.mlp.net[2].weight, mean=0.0, std=std_scaled)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def resize_token_embeddings(self, new_vocab_size: int) -> None:
        """Expand (or keep) token embedding + tied lm_head while preserving existing weights."""
        old_vocab_size, d_model = self.token_embedding.weight.shape
        if new_vocab_size == old_vocab_size:
            return
        if new_vocab_size < old_vocab_size:
            raise ValueError(
                f"Cannot shrink vocab from {old_vocab_size} to {new_vocab_size}"
            )
        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        new_emb = nn.Embedding(new_vocab_size, d_model, device=device, dtype=dtype)
        new_head = nn.Linear(d_model, new_vocab_size, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            new_emb.weight[:old_vocab_size].copy_(self.token_embedding.weight)
            mean_vec = self.token_embedding.weight.mean(dim=0, keepdim=True)
            noise = torch.randn((new_vocab_size - old_vocab_size, d_model), device=device, dtype=dtype) * 0.01
            new_emb.weight[old_vocab_size:].copy_(mean_vec + noise)
        new_head.weight = new_emb.weight
        self.token_embedding = new_emb
        self.lm_head = new_head
        self.cfg.vocab_size = new_vocab_size

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: tuple[KVCache, ...] | None = None,
        use_cache: bool = False,
    ):
        B, T = idx.shape

        past_length = 0
        if past_key_values is not None:
            if len(past_key_values) != self.cfg.n_layers:
                raise ValueError(
                    f"Expected {self.cfg.n_layers} cached layers, "
                    f"got {len(past_key_values)}"
                )
            past_length = past_key_values[0][0].size(-2)

        assert past_length + T <= self.cfg.context_len, (
            f"Cannot forward sequence of length {past_length + T}, "
            f"model only supports {self.cfg.context_len} context length"
        )

        # 1. Token and position embeddings -> (B, T, d_model)
        pos = torch.arange(past_length, past_length + T, device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(pos))

        # 2. Pass through transformer blocks
        presents: list[KVCache] = []
        for layer, block in enumerate(self.blocks):
            past_key_value = (
                past_key_values[layer] if past_key_values is not None else None
            )
            x, present_key_value = block(
                x, past_key_value=past_key_value, use_cache=use_cache
            )
            if present_key_value is not None:
                presents.append(present_key_value)

        # 3. Final norm + language modeling head -> (B, T, vocab_size)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        # 4. Compute next-token cross entropy loss if targets are provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(B * T, self.cfg.vocab_size),
                targets.view(B * T),
                ignore_index=-100,
            )
        if use_cache:
            return logits, loss, tuple(presents)
        return logits, loss