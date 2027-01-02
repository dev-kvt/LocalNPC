import torch


class TextDataset:
    def __init__(
        self,
        token_ids: list[int],
        context_len: int,
        labels: list[int] | None = None,
    ):
        if context_len <= 0:
            raise ValueError("context_len must be positive")
        if len(token_ids) <= context_len:
            raise ValueError(
                f"Need at least {context_len + 1} tokens for context_len={context_len}; "
                f"received {len(token_ids)}"
            )
        if labels is not None and len(labels) != len(token_ids):
            raise ValueError(
                f"labels length ({len(labels)}) must match token_ids length ({len(token_ids)})"
            )

        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.labels = (
            torch.tensor(labels, dtype=torch.long) if labels is not None else self.data
        )
        self.context_len = context_len

    def get_batch(self, batch_size: int, device: str):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        # The upper bound is exclusive; this includes the final valid start index.
        max_start = len(self.data) - self.context_len
        indices = torch.randint(0, max_start, (batch_size,))

        x = torch.stack([self.data[i : i + self.context_len] for i in indices])
        y = torch.stack(
            [self.labels[i + 1 : i + self.context_len + 1] for i in indices]
        )

        return x.to(device), y.to(device)

