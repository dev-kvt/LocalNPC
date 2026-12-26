from dataclasses import dataclass

@dataclass
class GPTconfig:
    vocab_size: int = 1024  # number of unique tokens set by the tokenizer
    context_len: int = 256  # Max sequence length T the model can see at once
    d_model: int = 384
    n_heads: int = 6  # number of parallel attention heads
    n_layers: int = 6  # number of stacked transformer blocks
    dropout: float = 0.1  # regularization to prevent overfitting
    norm_eps: float = 1e-6  # epsilon for RMSNorm numerical stability



    @property 
    def head_dim(x) -> int:
        assert x.d_model % x.n_heads == 0 , "d_model must be divisible by n_heads"
        return x.d_model // x.n_heads


