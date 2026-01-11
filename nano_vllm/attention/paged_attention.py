"""PagedAttention implementation in pure PyTorch.

This is an educational implementation that demonstrates the core concepts
of PagedAttention without requiring custom CUDA kernels.
"""

import math
from typing import List, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from nano_vllm.core.block import BlockTable


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: List["BlockTable"],
    context_lens: List[int],
    block_size: int,
    num_kv_heads: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute attention with paged KV cache.

    This function gathers K and V from non-contiguous blocks based on
    each sequence's block table, then computes standard scaled dot-product
    attention.

    Args:
        query: Query tensor [batch_size, num_heads, seq_len, head_dim]
        key_cache: Global key cache [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: Global value cache [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: List of BlockTable, one per sequence in batch
        context_lens: List of context lengths (total tokens including new ones)
        block_size: Tokens per block
        num_kv_heads: Number of KV heads (for GQA)
        scale: Attention scale factor (default: 1/sqrt(head_dim))

    Returns:
        Attention output [batch_size, num_heads, seq_len, head_dim]
    """
    batch_size, num_heads, seq_len, head_dim = query.shape
    device = query.device
    dtype = query.dtype

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Number of query heads per KV head (for GQA)
    num_kv_groups = num_heads // num_kv_heads

    # Find max context length for padding
    max_context_len = max(context_lens)

    # Gather K and V from blocks for each sequence
    # Output shape: [batch_size, num_kv_heads, max_context_len, head_dim]
    gathered_keys = torch.zeros(
        (batch_size, num_kv_heads, max_context_len, head_dim),
        device=device,
        dtype=dtype,
    )
    gathered_values = torch.zeros(
        (batch_size, num_kv_heads, max_context_len, head_dim),
        device=device,
        dtype=dtype,
    )

    # Gather from blocks for each sequence
    for batch_idx in range(batch_size):
        block_table = block_tables[batch_idx]
        context_len = context_lens[batch_idx]

        # Gather token by token from blocks
        for pos in range(context_len):
            logical_block = pos // block_size
            slot_in_block = pos % block_size
            physical_block = block_table.block_ids[logical_block]

            # Copy from cache: [num_kv_heads, head_dim]
            gathered_keys[batch_idx, :, pos, :] = key_cache[
                physical_block, slot_in_block, :, :
            ]
            gathered_values[batch_idx, :, pos, :] = value_cache[
                physical_block, slot_in_block, :, :
            ]

    # Expand KV heads for GQA if needed
    # [batch, num_kv_heads, ctx_len, head_dim] -> [batch, num_heads, ctx_len, head_dim]
    if num_kv_groups > 1:
        gathered_keys = gathered_keys.repeat_interleave(num_kv_groups, dim=1)
        gathered_values = gathered_values.repeat_interleave(num_kv_groups, dim=1)

    # Compute attention scores: Q @ K^T
    # query: [batch, num_heads, seq_len, head_dim]
    # gathered_keys: [batch, num_heads, max_ctx_len, head_dim]
    attn_weights = torch.matmul(query, gathered_keys.transpose(-2, -1)) * scale
    # attn_weights: [batch, num_heads, seq_len, max_ctx_len]

    # Create attention mask for padding and causality
    attn_mask = torch.zeros(
        (batch_size, 1, seq_len, max_context_len),
        device=device,
        dtype=dtype,
    )

    for batch_idx in range(batch_size):
        context_len = context_lens[batch_idx]
        # Mask out padding positions (positions >= context_len)
        if context_len < max_context_len:
            attn_mask[batch_idx, :, :, context_len:] = float("-inf")

    attn_weights = attn_weights + attn_mask

    # Softmax
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(dtype)

    # Apply attention to values
    # attn_weights: [batch, num_heads, seq_len, max_ctx_len]
    # gathered_values: [batch, num_heads, max_ctx_len, head_dim]
    output = torch.matmul(attn_weights, gathered_values)
    # output: [batch, num_heads, seq_len, head_dim]

    return output


def write_to_paged_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: "BlockTable",
    start_pos: int,
) -> None:
    """Write new K and V to the paged cache.

    Args:
        key: New key states [1, num_kv_heads, seq_len, head_dim]
        value: New value states [1, num_kv_heads, seq_len, head_dim]
        key_cache: Global key cache [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: Global value cache [num_blocks, block_size, num_kv_heads, head_dim]
        block_table: BlockTable for this sequence
        start_pos: Starting position in the sequence for these tokens
    """
    seq_len = key.shape[2]
    block_size = block_table.block_size

    for i in range(seq_len):
        pos = start_pos + i
        logical_block = pos // block_size
        slot_in_block = pos % block_size
        physical_block = block_table.block_ids[logical_block]

        # Write to cache
        # key[0, :, i, :] -> key_cache[physical_block, slot_in_block, :, :]
        key_cache[physical_block, slot_in_block, :, :] = key[0, :, i, :]
        value_cache[physical_block, slot_in_block, :, :] = value[0, :, i, :]
