"""Sequence abstraction for tracking generation requests."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from nano_vllm.cache import KVCache
    from nano_vllm.core.block import BlockTable


class SequenceStatus(Enum):
    """Status of a sequence in the generation pipeline."""

    WAITING = "waiting"  # In queue, not yet started (no KV cache)
    RUNNING = "running"  # Currently being processed (has KV cache)
    FINISHED = "finished"  # Generation complete


@dataclass
class Sequence:
    """Represents a single generation request.

    Tracks the prompt tokens, generated output tokens, and generation state.
    Each sequence owns its own KV cache for efficient attention computation.
    """

    seq_id: int
    prompt_token_ids: List[int]
    max_tokens: int  # Maximum tokens to generate

    # Generated tokens (grows during generation)
    output_token_ids: List[int] = field(default_factory=list)

    # Current status
    status: SequenceStatus = SequenceStatus.WAITING

    # KV cache for this sequence (Phase 2, legacy - initialized when status becomes RUNNING)
    kv_cache: Optional["KVCache"] = None

    # Block table for PagedAttention (Phase 3 - maps logical to physical blocks)
    block_table: Optional["BlockTable"] = None

    def get_len(self) -> int:
        """Total length of the sequence (prompt + generated tokens)."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_prompt_len(self) -> int:
        """Length of the prompt."""
        return len(self.prompt_token_ids)

    def get_output_len(self) -> int:
        """Number of tokens generated so far."""
        return len(self.output_token_ids)

    def get_token_ids(self) -> List[int]:
        """All token IDs (prompt + output)."""
        return self.prompt_token_ids + self.output_token_ids

    def get_last_token_id(self) -> int:
        """Get the last token ID for the next decode step.

        During prefill: returns last prompt token (but we process all)
        During decode: returns last generated token
        """
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    def append_token(self, token_id: int) -> None:
        """Append a generated token to the output."""
        self.output_token_ids.append(token_id)

    def is_finished(self, eos_token_id: int) -> bool:
        """Check if generation should stop.

        Stops if:
        - Generated EOS token
        - Reached max_tokens limit
        """
        if self.get_output_len() >= self.max_tokens:
            return True
        if self.output_token_ids and self.output_token_ids[-1] == eos_token_id:
            return True
        return False

    def is_prefill(self) -> bool:
        """Check if this sequence needs prefill (hasn't generated any tokens yet)."""
        return len(self.output_token_ids) == 0

    def get_num_blocks_needed(self, block_size: int) -> int:
        """Calculate how many blocks are needed for current sequence length.

        Args:
            block_size: Tokens per block

        Returns:
            Number of blocks needed (ceiling division)
        """
        return (self.get_len() + block_size - 1) // block_size

    def get_num_new_blocks_needed(self, block_size: int) -> int:
        """Calculate how many NEW blocks need to be allocated.

        This is the difference between blocks needed and blocks already allocated.

        Args:
            block_size: Tokens per block

        Returns:
            Number of additional blocks needed (0 if none)
        """
        blocks_needed = self.get_num_blocks_needed(block_size)
        blocks_allocated = self.block_table.num_blocks() if self.block_table else 0
        return max(0, blocks_needed - blocks_allocated)

    def __repr__(self) -> str:
        return (
            f"Sequence(id={self.seq_id}, "
            f"prompt_len={self.get_prompt_len()}, "
            f"output_len={self.get_output_len()}, "
            f"status={self.status.value})"
        )
