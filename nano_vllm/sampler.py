"""Token sampling strategies for text generation."""

import torch


class Sampler:
    """Token sampler for text generation.

    Currently implements greedy decoding (argmax).
    Future: temperature, top-k, top-p sampling.
    """

    def __init__(self):
        pass

    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample next token from logits.

        Args:
            logits: Model output logits [batch_size, seq_len, vocab_size]

        Returns:
            next_token_ids: [batch_size] tensor of sampled token IDs
        """
        # Get logits for the last position only
        last_logits = logits[:, -1, :]  # [batch_size, vocab_size]

        # Greedy decoding: take the token with highest probability
        next_tokens = torch.argmax(last_logits, dim=-1)  # [batch_size]

        return next_tokens
