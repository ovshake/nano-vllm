"""ASCII art generators for educational visualizations.

This module provides ASCII-based visualizations for understanding
LLM inference, including attention heatmaps, memory usage bars,
probability distributions, and architectural diagrams.
"""

from typing import List, Optional, Tuple
import math


# Unicode block characters for different intensities
BLOCKS = [" ", "░", "▒", "▓", "█"]
BLOCKS_THIN = ["░", "▒", "▓", "█"]


def _intensity_to_block(value: float, max_val: float = 1.0) -> str:
    """Convert a value [0, max_val] to a block character."""
    if max_val == 0:
        return BLOCKS[0]
    normalized = min(1.0, max(0.0, value / max_val))
    idx = int(normalized * (len(BLOCKS) - 1))
    return BLOCKS[idx]


def attention_heatmap_ascii(
    weights: List[List[float]],
    row_labels: List[str],
    col_labels: List[str],
    max_label_width: int = 8,
    title: Optional[str] = None,
) -> str:
    """Generate ASCII heatmap of attention weights.

    Args:
        weights: 2D list of attention weights [query_len, key_len]
        row_labels: Labels for rows (query tokens)
        col_labels: Labels for columns (key tokens)
        max_label_width: Maximum width for token labels
        title: Optional title for the heatmap

    Returns:
        ASCII art string representing the attention heatmap
    """
    lines = []

    # Truncate labels
    row_labels = [l[:max_label_width].ljust(max_label_width) for l in row_labels]
    col_labels = [l[:3] for l in col_labels]  # Column headers are shorter

    # Title
    if title:
        lines.append(title)
        lines.append("─" * (max_label_width + 2 + len(col_labels) * 4))

    # Header row (column labels)
    header = " " * (max_label_width + 2)
    for label in col_labels:
        header += f" {label} "
    lines.append(header)

    # Data rows
    for i, row_label in enumerate(row_labels):
        row_str = f"{row_label}  "
        for j, col_label in enumerate(col_labels):
            if i < len(weights) and j < len(weights[i]):
                val = weights[i][j]
                block = _intensity_to_block(val)
                row_str += f" {block}{block}{block}"
            else:
                row_str += "    "
        lines.append(row_str)

    return "\n".join(lines)


def memory_bar(
    used: int,
    total: int,
    width: int = 40,
    label: str = "",
    show_percentage: bool = True,
) -> str:
    """Generate memory usage bar.

    Args:
        used: Used memory/blocks
        total: Total memory/blocks
        width: Bar width in characters
        label: Optional label prefix
        show_percentage: Show percentage at end

    Returns:
        ASCII bar string
    """
    if total == 0:
        pct = 0.0
    else:
        pct = used / total

    filled = int(pct * width)
    empty = width - filled

    bar = "█" * filled + "░" * empty

    result = f"{label}{bar}"
    if show_percentage:
        result += f" {pct * 100:.0f}%"

    return result


def probability_bars(
    probs: List[float],
    labels: List[str],
    max_width: int = 30,
    top_k: int = 5,
) -> str:
    """Generate probability distribution bars.

    Args:
        probs: List of probabilities
        labels: List of labels
        max_width: Maximum bar width
        top_k: Number of top items to show

    Returns:
        ASCII bars showing probability distribution
    """
    # Sort by probability
    items = sorted(zip(probs, labels), reverse=True)[:top_k]

    lines = []
    max_label_len = max(len(l) for _, l in items) if items else 0

    for prob, label in items:
        bar_len = int(prob * max_width)
        bar = "█" * bar_len
        padded_label = label.ljust(max_label_len)
        lines.append(f"│ {padded_label} │ {prob * 100:5.1f}%  {bar}")

    # Create table border
    border_len = max_label_len + 2
    header = f"┌{'─' * border_len}┬{'─' * 10}┐"
    footer = f"└{'─' * border_len}┴{'─' * 10}┘"

    return header + "\n" + "\n".join(lines) + "\n" + footer


def token_sequence_box(
    tokens: List[str],
    highlight_idx: Optional[int] = None,
    prefix: str = "",
) -> str:
    """Display tokens in a box with optional highlighting.

    Args:
        tokens: List of token strings
        highlight_idx: Index of token to highlight with cursor
        prefix: Optional prefix text

    Returns:
        Boxed token sequence
    """
    if not tokens:
        return "╭──────────────────────────────────────────╮\n│ (empty)                                  │\n╰──────────────────────────────────────────╯"

    # Build token string with brackets
    token_strs = []
    for i, tok in enumerate(tokens):
        if highlight_idx is not None and i == highlight_idx:
            token_strs.append(f"[{tok}]")
        else:
            token_strs.append(tok)

    content = " ".join(token_strs)
    if highlight_idx is not None and highlight_idx == len(tokens):
        content += "█"  # Cursor at end

    # Box it
    width = max(40, len(content) + 4)
    lines = [
        f"╭{'─' * (width - 2)}╮",
        f"│ {prefix}{content.ljust(width - len(prefix) - 4)} │",
        f"╰{'─' * (width - 2)}╯",
    ]

    return "\n".join(lines)


def tensor_shape_box(
    name: str,
    shape: Tuple[int, ...],
    description: str = "",
) -> str:
    """Display a tensor with its shape.

    Args:
        name: Tensor name
        shape: Tensor shape tuple
        description: Optional description

    Returns:
        Formatted tensor info
    """
    shape_str = f"[{', '.join(str(d) for d in shape)}]"
    result = f"{name}: {shape_str}"
    if description:
        result += f"  ({description})"
    return result


def model_architecture_diagram() -> str:
    """Return the full model architecture ASCII diagram."""
    return """┌─────────────────────────────────────────────────────────────────┐
│                    LLaMA Architecture                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: "The capital of France is"                              │
│         │                                                       │
│         ▼                                                       │
│  ┌─────────────────┐                                            │
│  │   Tokenizer     │  "The" → 450, "capital" → 7483, ...        │
│  └────────┬────────┘                                            │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │   Embedding     │  450 → [0.12, -0.34, 0.87, ...]  (4096-d)  │
│  │   (Lookup)      │                                            │
│  └────────┬────────┘                                            │
│           ▼                                                     │
│  ╔═════════════════╗                                            │
│  ║  Decoder Layer  ║ ×32                                        │
│  ║  ┌───────────┐  ║                                            │
│  ║  │ RMSNorm   │  ║                                            │
│  ║  └─────┬─────┘  ║                                            │
│  ║        ▼        ║                                            │
│  ║  ┌───────────┐  ║                                            │
│  ║  │ Attention │◄─╬──── KV Cache (stores past K,V)             │
│  ║  └─────┬─────┘  ║                                            │
│  ║        │+       ║  ◄── Residual connection                   │
│  ║        ▼        ║                                            │
│  ║  ┌───────────┐  ║                                            │
│  ║  │ RMSNorm   │  ║                                            │
│  ║  └─────┬─────┘  ║                                            │
│  ║        ▼        ║                                            │
│  ║  ┌───────────┐  ║                                            │
│  ║  │    FFN    │  ║  (SwiGLU: up_proj, gate, down_proj)        │
│  ║  └─────┬─────┘  ║                                            │
│  ║        │+       ║  ◄── Residual connection                   │
│  ╚════════╪════════╝                                            │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │   Final Norm    │                                            │
│  └────────┬────────┘                                            │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │    LM Head      │  Project to vocabulary (32000 tokens)      │
│  └────────┬────────┘                                            │
│           ▼                                                     │
│  ┌─────────────────┐                                            │
│  │    Softmax      │  → Probability distribution                │
│  └────────┬────────┘                                            │
│           ▼                                                     │
│      "Paris" (87%)                                              │
└─────────────────────────────────────────────────────────────────┘"""


def attention_mechanism_diagram() -> str:
    """Return the attention mechanism ASCII diagram."""
    return """┌─────────────────────────────────────────────────────────────────┐
│                  Self-Attention Explained                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: [The] [capital] [of] [France] [is]                      │
│                                                                 │
│  Step 1: Create Q, K, V for each token                          │
│  ─────────────────────────────────────                          │
│         ┌───┐     ┌───┐     ┌───┐                               │
│  The ──►│ Q │     │ K │     │ V │                               │
│         └───┘     └───┘     └───┘                               │
│         ┌───┐     ┌───┐     ┌───┐                               │
│  cap ──►│ Q │     │ K │     │ V │     Q = "What am I looking for?"
│         └───┘     └───┘     └───┘     K = "What do I contain?"  │
│         ┌───┐     ┌───┐     ┌───┐     V = "What info do I give?"│
│  of  ──►│ Q │     │ K │     │ V │                               │
│         └───┘     └───┘     └───┘                               │
│          ...       ...       ...                                │
│                                                                 │
│  Step 2: Compute attention scores (Q @ K^T)                     │
│  ──────────────────────────────────────────                     │
│                                                                 │
│            Keys:  The  cap   of  Fra   is                       │
│  Queries:      ┌────────────────────────────┐                   │
│     The        │ 0.8  0.1  0.0  0.0  0.0    │  Can only see     │
│     capital    │ 0.3  0.6  0.0  0.0  0.0    │  itself & past    │
│     of         │ 0.1  0.4  0.4  0.0  0.0    │  (causal mask!)   │
│     France     │ 0.0  0.5  0.1  0.3  0.0    │                   │
│     is         │ 0.0  0.2  0.0  0.7  0.1    │                   │
│                └────────────────────────────┘                   │
│                  ▲                                              │
│                  │ Higher = pays more attention                 │
│                                                                 │
│  Step 3: Weighted sum of Values                                 │
│  ─────────────────────────────                                  │
│     output["is"] = 0.2×V[cap] + 0.7×V[Fra] + 0.1×V[is]          │
│                                                                 │
│     "is" pays most attention to "France" - makes sense!         │
│     This helps it predict "Paris" next.                         │
└─────────────────────────────────────────────────────────────────┘"""


def kv_cache_diagram() -> str:
    """Return the KV cache explanation diagram."""
    return """┌─────────────────────────────────────────────────────────────────┐
│                     KV Cache: Why We Cache                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  WITHOUT CACHE (Quadratic complexity):                          │
│  ──────────────────────────────────────                         │
│  Step 1: Process [The]                    → Compute K,V for 1   │
│  Step 2: Process [The][capital]           → Compute K,V for 2   │
│  Step 3: Process [The][capital][of]       → Compute K,V for 3   │
│  Step 4: Process [The][capital][of][France] → Compute K,V for 4 │
│                                                                 │
│  Total K,V computations: 1+2+3+4 = 10 (O(n²) for n tokens!)     │
│                                                                 │
│  WITH CACHE (Linear complexity):                                │
│  ────────────────────────────────                               │
│                                                                 │
│  Prefill: Compute K,V for all prompt tokens at once             │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ Layer 1 Cache    │ K₁ │ K₂ │ K₃ │ K₄ │ K₅ │    │    │ │    │
│  │                  │ V₁ │ V₂ │ V₃ │ V₄ │ V₅ │    │    │ │    │
│  ├──────────────────┴────┴────┴────┴────┴────┴────┴────┴─┤    │
│  │ Layer 2 Cache    │ K₁ │ K₂ │ K₃ │ K₄ │ K₅ │    │    │ │    │
│  │                  │ V₁ │ V₂ │ V₃ │ V₄ │ V₅ │    │    │ │    │
│  ├──────────────────┴────┴────┴────┴────┴────┴────┴────┴─┤    │
│  │ ...              │    │    │    │    │    │    │    │ │    │
│  └───────────────────────────────────────────────────────────┘  │
│                                   ▲                             │
│                                   └── Empty slots for decode    │
│                                                                 │
│  Decode: Only compute K,V for the NEW token                     │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ Layer 1 Cache    │ K₁ │ K₂ │ K₃ │ K₄ │ K₅ │ K₆ │    │ │    │
│  │                  │ V₁ │ V₂ │ V₃ │ V₄ │ V₅ │ V₆ │    │ │    │
│  └───────────────────────────────────────────────────────────┘  │
│                                            ▲                    │
│                                            └── New token added! │
│                                                                 │
│  Total K,V computations: 5 + 1 + 1 + 1 = 8 (O(n) linear!)       │
│                                                                 │
│  Memory: 5 tokens × 32 layers × 2 (K,V) × 4096 dims × 2 bytes   │
│        = 2.6 MB for just 5 tokens!                              │
└─────────────────────────────────────────────────────────────────┘"""


def paged_attention_diagram() -> str:
    """Return the PagedAttention explanation diagram."""
    return """┌─────────────────────────────────────────────────────────────────┐
│                    PagedAttention Explained                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  PROBLEM: Sequences have variable lengths                       │
│  ─────────────────────────────────────────                      │
│                                                                 │
│  Seq A: "Hello"           (1 token)                             │
│  Seq B: "The quick brown fox jumps over the lazy dog" (9 tokens)│
│                                                                 │
│  Traditional: Pre-allocate max_length for each → WASTE!         │
│  ┌────────────────────────────────────────────────────┐         │
│  │ Seq A: █░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  (1/32 used) │        │
│  │ Seq B: █████████░░░░░░░░░░░░░░░░░░░░░░░░  (9/32 used) │        │
│  └────────────────────────────────────────────────────┘         │
│                                                                 │
│  SOLUTION: PagedAttention (like OS virtual memory)              │
│  ─────────────────────────────────────────────────              │
│                                                                 │
│  Block Pool (GPU memory):                                       │
│  ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐           │
│  │ B0 │ B1 │ B2 │ B3 │ B4 │ B5 │ B6 │ B7 │ B8 │ B9 │           │
│  │████│████│░░░░│████│████│░░░░│████│░░░░│░░░░│░░░░│           │
│  └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘           │
│    ▲    ▲         ▲    ▲         ▲                              │
│    │    │         │    │         │                              │
│    └────┼─────────┘    │         │                              │
│   Seq A │              │         │                              │
│  (1 block)             └─────────┘                              │
│                         Seq B                                   │
│                      (3 blocks)                                 │
│                                                                 │
│  Block Table (mapping):                                         │
│  ┌───────────┬───────────────────────┐                          │
│  │ Seq A     │ [0, 1]                │  Logical → Physical      │
│  │ Seq B     │ [3, 4, 6]             │                          │
│  └───────────┴───────────────────────┘                          │
│                                                                 │
│  Benefits:                                                      │
│  • No wasted memory (blocks allocated on-demand)                │
│  • Sequences can grow dynamically                               │
│  • Prefix sharing (same prefix = share blocks!)                 │
└─────────────────────────────────────────────────────────────────┘"""


def token_generation_animation(
    prompt_tokens: List[str],
    generated_tokens: List[str],
    current_idx: int,
    top_predictions: List[Tuple[str, float]],
) -> str:
    """Create token generation animation frame.

    Args:
        prompt_tokens: Original prompt tokens
        generated_tokens: Tokens generated so far
        current_idx: Index of current generation step
        top_predictions: List of (token, probability) for top predictions

    Returns:
        ASCII animation frame
    """
    lines = []

    # Current sequence
    all_tokens = prompt_tokens + generated_tokens
    token_str = " ".join(all_tokens) + "█"
    lines.append("╭" + "─" * 60 + "╮")
    lines.append(f"│  {token_str.ljust(56)} │")
    lines.append("╰" + "─" * 60 + "╯")

    # Prediction indicator
    lines.append("      ▼ Predict next token...")

    # Top predictions
    lines.append("┌" + "─" * 50 + "┐")
    for token, prob in top_predictions[:5]:
        bar_len = int(prob * 35)
        bar = "█" * bar_len
        lines.append(f"│ {token.ljust(10)} {bar.ljust(35)} {prob * 100:5.1f}% │")
    lines.append("└" + "─" * 50 + "┘")

    return "\n".join(lines)


def layer_progress_bar(
    current_layer: int,
    total_layers: int,
    width: int = 40,
) -> str:
    """Show layer-by-layer progress.

    Args:
        current_layer: Current layer being processed (0-indexed)
        total_layers: Total number of layers
        width: Bar width

    Returns:
        Progress bar string
    """
    pct = (current_layer + 1) / total_layers
    filled = int(pct * width)
    empty = width - filled

    bar = "█" * filled + "░" * empty
    return f"Layer: {bar} {current_layer + 1}/{total_layers}"


def format_tensor_operation(
    op_name: str,
    input_shapes: List[Tuple[str, Tuple[int, ...]]],
    output_shape: Tuple[str, Tuple[int, ...]],
    formula: str = "",
) -> str:
    """Format a tensor operation with shapes.

    Args:
        op_name: Name of the operation
        input_shapes: List of (name, shape) tuples for inputs
        output_shape: (name, shape) tuple for output
        formula: Optional mathematical formula

    Returns:
        Formatted operation string
    """
    lines = [f"  {op_name}:"]

    # Inputs
    for name, shape in input_shapes:
        shape_str = f"[{', '.join(str(d) for d in shape)}]"
        lines.append(f"    {name}: {shape_str}")

    # Arrow
    lines.append("       ↓")

    # Output
    out_name, out_shape = output_shape
    out_shape_str = f"[{', '.join(str(d) for d in out_shape)}]"
    lines.append(f"    {out_name}: {out_shape_str}")

    # Formula
    if formula:
        lines.append(f"    Formula: {formula}")

    return "\n".join(lines)


def box_text(text: str, title: str = "", width: int = 60) -> str:
    """Create a box around text.

    Args:
        text: Text to box (can be multiline)
        title: Optional title for the box
        width: Box width

    Returns:
        Boxed text
    """
    lines = text.split("\n")
    content_width = width - 4

    result = []

    # Top border with optional title
    if title:
        title_part = f" {title} "
        remaining = width - 2 - len(title_part)
        left = remaining // 2
        right = remaining - left
        result.append("┌" + "─" * left + title_part + "─" * right + "┐")
    else:
        result.append("┌" + "─" * (width - 2) + "┐")

    # Content
    for line in lines:
        # Handle lines longer than width by wrapping
        while len(line) > content_width:
            result.append(f"│ {line[:content_width]} │")
            line = line[content_width:]
        result.append(f"│ {line.ljust(content_width)} │")

    # Bottom border
    result.append("└" + "─" * (width - 2) + "┘")

    return "\n".join(result)


def act_header(act_num: int, title: str) -> str:
    """Create an act header for narrator mode.

    Args:
        act_num: Act number
        title: Act title

    Returns:
        Formatted act header
    """
    return f"""
🎬 ACT {act_num}: {title}
┌{'─' * 61}┐
│ {title.ljust(59)} │
└{'─' * 61}┘"""


def insight_box(text: str, emoji: str = "💡") -> str:
    """Create an insight/tip box.

    Args:
        text: Insight text
        emoji: Emoji to use

    Returns:
        Formatted insight box
    """
    lines = text.split("\n")
    max_len = max(len(line) for line in lines)
    width = max(max_len + 4, 40)

    result = [f"\n  {emoji} ", ""]
    for line in lines:
        result.append(f"     {line}")

    return "\n".join(result)


def format_memory_stats(
    kv_cache_mb: float,
    total_blocks: int,
    used_blocks: int,
    block_size: int,
    num_tokens: int,
) -> str:
    """Format memory statistics.

    Args:
        kv_cache_mb: KV cache memory in MB
        total_blocks: Total number of blocks
        used_blocks: Number of used blocks
        block_size: Tokens per block
        num_tokens: Total tokens stored

    Returns:
        Formatted memory stats
    """
    free_blocks = total_blocks - used_blocks
    pct_used = (used_blocks / total_blocks * 100) if total_blocks > 0 else 0

    return f"""┌─ Memory ──────────┐
│ KV Cache: {kv_cache_mb:.1f}MB  │
│ {memory_bar(used_blocks, total_blocks, width=15, label="", show_percentage=True)} │
│ Blocks: {used_blocks}/{total_blocks}   │
│ Tokens: {num_tokens}       │
└───────────────────┘"""
