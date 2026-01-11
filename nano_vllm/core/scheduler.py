"""FCFS (First Come First Serve) scheduler for continuous batching.

Supports both legacy per-sequence KV caches (Phase 2) and
block-based PagedAttention (Phase 3).
"""

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from nano_vllm.core.sequence import Sequence, SequenceStatus
from nano_vllm.core.block import BLOCK_SIZE, compute_num_blocks

if TYPE_CHECKING:
    from nano_vllm.core.block_manager import BlockManager


@dataclass
class SchedulerOutputs:
    """Output of a scheduling decision."""

    # Sequences that need prefill (new sequences, process all prompt tokens)
    prefill_sequences: List[Sequence] = field(default_factory=list)

    # Sequences that need decode (continuing sequences, process 1 token)
    decode_sequences: List[Sequence] = field(default_factory=list)

    @property
    def num_prefill(self) -> int:
        return len(self.prefill_sequences)

    @property
    def num_decode(self) -> int:
        return len(self.decode_sequences)

    @property
    def total_sequences(self) -> int:
        return self.num_prefill + self.num_decode

    def is_empty(self) -> bool:
        return self.total_sequences == 0


class Scheduler:
    """FCFS scheduler for continuous batching.

    Manages sequences through their lifecycle:
    - WAITING: In queue, not yet started
    - RUNNING: Currently being processed
    - FINISHED: Generation complete

    Each iteration, the scheduler decides which sequences to process.

    With PagedAttention (Phase 3), the scheduler also coordinates with
    BlockManager to ensure blocks are available before admitting sequences.
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        block_manager: Optional["BlockManager"] = None,
        block_size: int = BLOCK_SIZE,
    ):
        """Initialize the scheduler.

        Args:
            max_batch_size: Maximum number of sequences to process in one batch
            block_manager: Optional BlockManager for PagedAttention
            block_size: Tokens per block (only used with block_manager)
        """
        self.max_batch_size = max_batch_size
        self.block_manager = block_manager
        self.block_size = block_size

        # Sequence queues
        self.waiting: List[Sequence] = []  # FCFS queue
        self.running: List[Sequence] = []
        self.finished: List[Sequence] = []

        # Sequence ID counter
        self._next_seq_id = 0

    def add_request(
        self,
        prompt_token_ids: List[int],
        max_tokens: int,
    ) -> Sequence:
        """Add a new request to the waiting queue.

        Args:
            prompt_token_ids: Tokenized prompt
            max_tokens: Maximum tokens to generate

        Returns:
            The created Sequence object
        """
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            status=SequenceStatus.WAITING,
        )
        self._next_seq_id += 1
        self.waiting.append(seq)
        return seq

    def schedule(self) -> SchedulerOutputs:
        """Decide which sequences to process this iteration.

        FCFS policy:
        1. Keep all running sequences (they need decode)
        2. Check if running sequences need new blocks (for decode)
        3. Fill remaining slots from waiting queue (if blocks available)

        Returns:
            SchedulerOutputs with prefill and decode sequences
        """
        outputs = SchedulerOutputs()

        # All running sequences continue (they need decode)
        for seq in self.running:
            outputs.decode_sequences.append(seq)

        # Calculate remaining batch capacity
        remaining_slots = self.max_batch_size - len(outputs.decode_sequences)

        # Add waiting sequences (they need prefill)
        # With block_manager, also check block availability
        num_added = 0
        while num_added < remaining_slots and self.waiting:
            seq = self.waiting[0]

            # Check block availability if using PagedAttention
            if self.block_manager is not None:
                blocks_needed = compute_num_blocks(seq.get_prompt_len(), self.block_size)
                if not self.block_manager.can_allocate(blocks_needed):
                    # Not enough blocks, stop admitting new sequences
                    break

            # Admit the sequence
            self.waiting.pop(0)  # FCFS: take from front
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            outputs.prefill_sequences.append(seq)
            num_added += 1

        return outputs

    def update_sequences(self, eos_token_id: int) -> List[Sequence]:
        """Update sequence statuses after a generation step.

        Moves finished sequences from running to finished.

        Args:
            eos_token_id: Token ID that signals end of generation

        Returns:
            List of newly finished sequences
        """
        newly_finished = []

        # Check each running sequence
        still_running = []
        for seq in self.running:
            if seq.is_finished(eos_token_id):
                seq.status = SequenceStatus.FINISHED
                self.finished.append(seq)
                newly_finished.append(seq)
            else:
                still_running.append(seq)

        self.running = still_running
        return newly_finished

    def has_pending_requests(self) -> bool:
        """Check if there are any requests still being processed."""
        return len(self.waiting) > 0 or len(self.running) > 0

    def get_num_waiting(self) -> int:
        return len(self.waiting)

    def get_num_running(self) -> int:
        return len(self.running)

    def get_num_finished(self) -> int:
        return len(self.finished)

    def __repr__(self) -> str:
        return (
            f"Scheduler(waiting={self.get_num_waiting()}, "
            f"running={self.get_num_running()}, "
            f"finished={self.get_num_finished()})"
        )
