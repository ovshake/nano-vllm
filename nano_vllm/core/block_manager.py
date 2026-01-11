"""Block manager for PagedAttention.

Manages allocation and deallocation of KV cache blocks,
similar to how an OS manages physical memory pages.
"""

from typing import List, Optional

from nano_vllm.core.block import Block, BlockTable, BLOCK_SIZE, compute_num_blocks


class BlockManager:
    """Manages allocation and deallocation of KV cache blocks.

    Maintains a pool of physical blocks and tracks which are free/used.
    Uses a simple free list (stack) for O(1) allocation/deallocation.

    Attributes:
        num_blocks: Total number of blocks in the pool
        block_size: Tokens per block
        free_blocks: Stack of free block IDs (LIFO for cache locality)
    """

    def __init__(self, num_blocks: int, block_size: int = BLOCK_SIZE):
        """Initialize the block manager.

        Args:
            num_blocks: Total number of blocks to manage
            block_size: Number of tokens per block
        """
        self.num_blocks = num_blocks
        self.block_size = block_size

        # Initialize all blocks as free (use list as stack)
        # Higher IDs at bottom, lower IDs allocated first
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))

        # Track block metadata (for future ref counting)
        self.blocks: List[Block] = [
            Block(block_id=i, block_size=block_size) for i in range(num_blocks)
        ]

    def allocate_block(self) -> int:
        """Allocate a free block and return its ID.

        Returns:
            Block ID of the allocated block

        Raises:
            RuntimeError: If no free blocks available
        """
        if not self.free_blocks:
            raise RuntimeError("Out of KV cache blocks! Cannot allocate more.")

        block_id = self.free_blocks.pop()
        self.blocks[block_id].ref_count = 1
        return block_id

    def free_block(self, block_id: int) -> None:
        """Return a block to the free pool.

        Args:
            block_id: ID of block to free
        """
        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError(f"Invalid block ID: {block_id}")

        self.blocks[block_id].ref_count = 0
        self.free_blocks.append(block_id)

    def allocate_blocks_for_sequence(self, num_blocks: int) -> BlockTable:
        """Allocate multiple blocks for a new sequence.

        Args:
            num_blocks: Number of blocks to allocate

        Returns:
            BlockTable with allocated block IDs

        Raises:
            RuntimeError: If not enough free blocks
        """
        if not self.can_allocate(num_blocks):
            raise RuntimeError(
                f"Cannot allocate {num_blocks} blocks. "
                f"Only {self.get_num_free_blocks()} available."
            )

        block_table = BlockTable(block_size=self.block_size)
        for _ in range(num_blocks):
            block_id = self.allocate_block()
            block_table.append_block(block_id)

        return block_table

    def free_sequence_blocks(self, block_table: BlockTable) -> None:
        """Free all blocks used by a sequence.

        Args:
            block_table: BlockTable containing block IDs to free
        """
        for block_id in block_table.block_ids:
            self.free_block(block_id)
        block_table.block_ids.clear()

    def can_allocate(self, num_blocks: int) -> bool:
        """Check if we have enough free blocks.

        Args:
            num_blocks: Number of blocks needed

        Returns:
            True if allocation would succeed
        """
        return len(self.free_blocks) >= num_blocks

    def can_allocate_for_seq_len(self, seq_len: int) -> bool:
        """Check if we can allocate blocks for a sequence of given length.

        Args:
            seq_len: Number of tokens in the sequence

        Returns:
            True if we have enough blocks
        """
        num_blocks = compute_num_blocks(seq_len, self.block_size)
        return self.can_allocate(num_blocks)

    def get_num_free_blocks(self) -> int:
        """Number of available blocks."""
        return len(self.free_blocks)

    def get_num_used_blocks(self) -> int:
        """Number of blocks currently in use."""
        return self.num_blocks - len(self.free_blocks)

    def get_utilization(self) -> float:
        """Block utilization as a fraction (0.0 to 1.0)."""
        if self.num_blocks == 0:
            return 0.0
        return self.get_num_used_blocks() / self.num_blocks

    def __repr__(self) -> str:
        return (
            f"BlockManager(total={self.num_blocks}, "
            f"free={self.get_num_free_blocks()}, "
            f"used={self.get_num_used_blocks()})"
        )
