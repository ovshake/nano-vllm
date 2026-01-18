"""X-Ray mode - Mathematical and tensor operation visualizations.

Shows the actual mathematics and tensor operations happening during
inference, helping users understand the computational flow.
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import sys


@dataclass
class XRayConfig:
    """Configuration for X-Ray visualizations."""

    show_tensor_shapes: bool = True  # Show tensor dimensions
    show_matrix_operations: bool = True  # Show matrix multiplication details
    show_numerical_examples: bool = True  # Show actual numbers
    show_memory_layout: bool = True  # Show memory calculations
    precision: int = 3  # Decimal places for numbers
    max_display_elements: int = 5  # Max elements to show from tensors


class XRayVisualizer:
    """Visualizes tensor operations and mathematics during inference.

    The X-Ray mode shows the "inside" of the model - tensor shapes,
    matrix operations, and actual numerical values.

    Usage:
        xray = XRayVisualizer()
        xray.show_projection(name, input_shape, weight_shape, output_shape)
        xray.show_attention_math(Q, K, V, scores, output)
        ...
    """

    def __init__(self, config: Optional[XRayConfig] = None):
        """Initialize the X-Ray visualizer.

        Args:
            config: Configuration options
        """
        self.config = config or XRayConfig()
        self._model_config: Optional[Dict[str, Any]] = None

    def _print(self, text: str, end: str = "\n"):
        """Print text to stdout."""
        print(text, end=end, flush=True)

    def _header(self, title: str):
        """Print a header box."""
        self._print(f"\n╔{'═' * 62}╗")
        self._print(f"║  X-RAY: {title.ljust(52)} ║")
        self._print(f"╚{'═' * 62}╝")

    def _shape_str(self, shape: Tuple[int, ...]) -> str:
        """Format a shape tuple as a string."""
        return f"[{', '.join(str(d) for d in shape)}]"

    def _format_tensor_preview(
        self,
        values: List[float],
        max_show: int = 5,
    ) -> str:
        """Format a preview of tensor values."""
        if len(values) <= max_show:
            formatted = ", ".join(f"{v:.{self.config.precision}f}" for v in values)
        else:
            first = ", ".join(f"{v:.{self.config.precision}f}" for v in values[:max_show//2])
            last = ", ".join(f"{v:.{self.config.precision}f}" for v in values[-(max_show//2):])
            formatted = f"{first}, ..., {last}"
        return f"[{formatted}]"

    def set_model_config(self, config: Dict[str, Any]):
        """Set model configuration for context.

        Args:
            config: Model configuration dict
        """
        self._model_config = config

    # =========================================================================
    # TOKENIZATION / EMBEDDING
    # =========================================================================

    def show_tokenization(
        self,
        text: str,
        token_ids: List[int],
        token_strs: List[str],
    ):
        """Show tokenization details.

        Args:
            text: Original text
            token_ids: Token IDs
            token_strs: Token strings
        """
        self._header("Tokenization")
        self._print(f"\nInput text: \"{text}\"")
        self._print(f"Characters: {len(text)}")
        self._print(f"\n→ Tokenizer (BPE)\n")

        for i, (tid, tstr) in enumerate(zip(token_ids, token_strs)):
            self._print(f"  Token {i}: \"{tstr}\" → ID {tid}")

        self._print(f"\nOutput: {self._shape_str((len(token_ids),))} tensor of token IDs")

    def show_embedding_lookup(
        self,
        token_ids: List[int],
        vocab_size: int,
        embedding_dim: int,
        sample_embedding: Optional[List[float]] = None,
    ):
        """Show embedding lookup operation.

        Args:
            token_ids: Token IDs being looked up
            vocab_size: Vocabulary size
            embedding_dim: Embedding dimension
            sample_embedding: Optional sample embedding values
        """
        self._header("Embedding Lookup")

        batch_size = 1
        seq_len = len(token_ids)

        self._print(f"\nEmbedding Table:")
        self._print(f"  Shape: {self._shape_str((vocab_size, embedding_dim))}")
        self._print(f"  (Each of {vocab_size} tokens has a {embedding_dim}-d vector)")

        self._print(f"\nLookup Operation:")
        self._print(f"  Input token IDs: {token_ids}")
        self._print(f"  → Index into embedding table")
        self._print(f"  → Gather rows: {token_ids[0]}, {token_ids[1] if len(token_ids) > 1 else '...'}, ...")

        self._print(f"\nOutput:")
        self._print(f"  Shape: {self._shape_str((batch_size, seq_len, embedding_dim))}")
        self._print(f"  (batch={batch_size}, seq_len={seq_len}, hidden={embedding_dim})")

        if sample_embedding and self.config.show_numerical_examples:
            self._print(f"\nSample embedding (token {token_ids[0]}):")
            self._print(f"  {self._format_tensor_preview(sample_embedding)}")

    # =========================================================================
    # ATTENTION
    # =========================================================================

    def show_qkv_projection(
        self,
        layer_idx: int,
        input_shape: Tuple[int, ...],
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        """Show Q, K, V projection operations.

        Args:
            layer_idx: Layer index
            input_shape: Input hidden states shape
            hidden_size: Hidden dimension
            num_heads: Number of attention heads
            num_kv_heads: Number of KV heads
            head_dim: Head dimension
        """
        self._header(f"Layer {layer_idx + 1} - Q/K/V Projections")

        batch, seq_len, hidden = input_shape

        self._print(f"\nStep 1: Project to Q, K, V")
        self._print(f"─" * 40)

        self._print(f"\n  hidden_states: {self._shape_str(input_shape)}")
        self._print(f"       (batch={batch}, seq={seq_len}, hidden={hidden})")
        self._print(f"\n       ↓ Linear projections (learned weights)")

        q_shape = (batch, num_heads, seq_len, head_dim)
        k_shape = (batch, num_kv_heads, seq_len, head_dim)
        v_shape = (batch, num_kv_heads, seq_len, head_dim)

        self._print(f"\n  Q: {self._shape_str(q_shape)}  ({num_heads} heads, each {head_dim} dims)")
        self._print(f"  K: {self._shape_str(k_shape)}   ({num_kv_heads} KV heads for GQA)")
        self._print(f"  V: {self._shape_str(v_shape)}")

        if num_heads != num_kv_heads:
            ratio = num_heads // num_kv_heads
            self._print(f"\n  💡 GQA: {num_heads} Q heads share {num_kv_heads} KV heads ({ratio}:1)")
            self._print(f"     Memory saving: {ratio}x less KV cache!")

    def show_attention_scores(
        self,
        layer_idx: int,
        q_shape: Tuple[int, ...],
        k_shape: Tuple[int, ...],
        head_dim: int,
        sample_scores: Optional[List[List[float]]] = None,
    ):
        """Show attention score computation.

        Args:
            layer_idx: Layer index
            q_shape: Query shape
            k_shape: Key shape
            head_dim: Head dimension
            sample_scores: Optional sample attention scores
        """
        self._header(f"Layer {layer_idx + 1} - Attention Scores")

        batch, num_heads, q_len, _ = q_shape
        _, _, k_len, _ = k_shape
        scale = head_dim ** 0.5

        self._print(f"\nStep 2: Compute Attention Scores")
        self._print(f"─" * 40)

        self._print(f"\n  scores = Q @ K^T / √{head_dim}")
        self._print(f"\n  {self._shape_str(q_shape)} @ {self._shape_str((batch, num_heads, head_dim, k_len))} → {self._shape_str((batch, num_heads, q_len, k_len))}")
        self._print(f"       Q           K^T           scores")

        self._print(f"\n  Why √{head_dim}? Prevents scores from getting too large before softmax.")

        if sample_scores and self.config.show_numerical_examples:
            self._print(f"\n  Sample scores (head 0):")
            for i, row in enumerate(sample_scores[:3]):
                row_str = "  ".join(f"{v:5.2f}" for v in row[:5])
                suffix = " ..." if len(row) > 5 else ""
                self._print(f"    Row {i}: [{row_str}{suffix}]")
            if len(sample_scores) > 3:
                self._print(f"    ...")

    def show_softmax(
        self,
        seq_len: int,
        sample_before: Optional[List[List[float]]] = None,
        sample_after: Optional[List[List[float]]] = None,
    ):
        """Show softmax with causal mask.

        Args:
            seq_len: Sequence length
            sample_before: Sample scores before softmax
            sample_after: Sample scores after softmax
        """
        self._print(f"\nStep 3: Softmax (normalize to probabilities)")
        self._print(f"─" * 40)

        self._print(f"\n  Apply causal mask: positions can only see past + self")
        self._print(f"  Then softmax each row (sums to 1.0)")

        if sample_before and sample_after and self.config.show_numerical_examples:
            self._print(f"\n  Before softmax:    After softmax (with causal mask):")

            for i in range(min(3, len(sample_before))):
                before = "  ".join(f"{v:5.2f}" for v in sample_before[i][:5])
                after = "  ".join(f"{v:5.2f}" for v in sample_after[i][:5])
                mask_indicator = "← row sums = 1" if i == 0 else ""
                self._print(f"  [{before}]   [{after}]  {mask_indicator}")

    def show_attention_output(
        self,
        scores_shape: Tuple[int, ...],
        v_shape: Tuple[int, ...],
        output_shape: Tuple[int, ...],
    ):
        """Show attention output computation.

        Args:
            scores_shape: Attention weights shape
            v_shape: Value shape
            output_shape: Output shape
        """
        self._print(f"\nStep 4: Weighted sum of Values")
        self._print(f"─" * 40)

        self._print(f"\n  output = softmax(scores) @ V")
        self._print(f"\n  {self._shape_str(scores_shape)} @ {self._shape_str(v_shape)} → {self._shape_str(output_shape)}")
        self._print(f"   weights       V              output")

    # =========================================================================
    # ROTARY EMBEDDING (RoPE)
    # =========================================================================

    def show_rope(
        self,
        head_dim: int,
        max_positions: int,
        base: float = 10000.0,
    ):
        """Show Rotary Position Embedding.

        Args:
            head_dim: Head dimension
            max_positions: Maximum position embeddings
            base: RoPE base frequency
        """
        self._header("Rotary Position Embedding (RoPE)")

        self._print(f"\nRoPE encodes position by rotating Q and K vectors")
        self._print(f"\nConfiguration:")
        self._print(f"  Head dim: {head_dim}")
        self._print(f"  Base frequency: {base}")

        self._print(f"\nRotation formula:")
        self._print(f"  q_rotated = q * cos(θ) + rotate_half(q) * sin(θ)")
        self._print(f"\n  where θ depends on position and dimension")

        self._print(f"\nKey insight:")
        self._print(f"  q_rotated · k_rotated depends on (pos_q - pos_k)")
        self._print(f"  → Relative position naturally emerges!")

    # =========================================================================
    # FFN / MLP
    # =========================================================================

    def show_ffn(
        self,
        layer_idx: int,
        input_shape: Tuple[int, ...],
        hidden_size: int,
        intermediate_size: int,
    ):
        """Show FFN (SwiGLU) computation.

        Args:
            layer_idx: Layer index
            input_shape: Input shape
            hidden_size: Hidden dimension
            intermediate_size: Intermediate dimension
        """
        self._header(f"Layer {layer_idx + 1} - Feed-Forward Network (SwiGLU)")

        batch, seq_len, hidden = input_shape

        self._print(f"\nSwiGLU: output = down(SiLU(gate(x)) * up(x))")
        self._print(f"\nProjections:")
        self._print(f"  gate_proj: [{hidden_size}] → [{intermediate_size}]")
        self._print(f"  up_proj:   [{hidden_size}] → [{intermediate_size}]")
        self._print(f"  down_proj: [{intermediate_size}] → [{hidden_size}]")

        self._print(f"\nComputation flow:")
        self._print(f"  1. gate = gate_proj(x)     → {self._shape_str((batch, seq_len, intermediate_size))}")
        self._print(f"  2. gate = SiLU(gate)       → element-wise activation")
        self._print(f"  3. up = up_proj(x)         → {self._shape_str((batch, seq_len, intermediate_size))}")
        self._print(f"  4. hidden = gate * up      → element-wise multiply")
        self._print(f"  5. output = down_proj(hidden) → {self._shape_str(input_shape)}")

        self._print(f"\n  💡 SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))")

    # =========================================================================
    # KV CACHE
    # =========================================================================

    def show_kv_cache_structure(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        current_seq_len: int,
        dtype_bytes: int = 2,
    ):
        """Show KV cache structure and memory usage.

        Args:
            num_layers: Number of layers
            num_kv_heads: Number of KV heads
            head_dim: Head dimension
            max_seq_len: Maximum sequence length
            current_seq_len: Current cached sequence length
            dtype_bytes: Bytes per element (2 for fp16)
        """
        self._header("KV Cache Structure")

        self._print(f"\nCache shape per layer:")
        self._print(f"  Keys:   [{num_kv_heads}, {max_seq_len}, {head_dim}]")
        self._print(f"  Values: [{num_kv_heads}, {max_seq_len}, {head_dim}]")

        self._print(f"\nTotal structure:")
        self._print(f"  [{num_layers} layers, 2 (K/V), {num_kv_heads} heads, {max_seq_len} positions, {head_dim} dim]")

        # Memory calculation
        elements = num_layers * 2 * num_kv_heads * max_seq_len * head_dim
        bytes_total = elements * dtype_bytes
        mb_total = bytes_total / (1024 * 1024)

        current_elements = num_layers * 2 * num_kv_heads * current_seq_len * head_dim
        current_bytes = current_elements * dtype_bytes
        current_mb = current_bytes / (1024 * 1024)

        self._print(f"\nMemory:")
        self._print(f"  Max capacity: {mb_total:.2f} MB ({max_seq_len} tokens)")
        self._print(f"  Current used: {current_mb:.2f} MB ({current_seq_len} tokens)")
        self._print(f"  Utilization:  {current_seq_len / max_seq_len * 100:.1f}%")

        self._print(f"\nCalculation:")
        self._print(f"  {num_layers} layers × 2 × {num_kv_heads} heads × {current_seq_len} tokens × {head_dim} dim × {dtype_bytes} bytes")
        self._print(f"  = {current_bytes:,} bytes = {current_mb:.2f} MB")

    # =========================================================================
    # LM HEAD / OUTPUT
    # =========================================================================

    def show_lm_head(
        self,
        input_shape: Tuple[int, ...],
        vocab_size: int,
        sample_logits: Optional[List[float]] = None,
        sample_probs: Optional[List[float]] = None,
        top_tokens: Optional[List[Tuple[str, float]]] = None,
    ):
        """Show LM head projection and sampling.

        Args:
            input_shape: Input shape
            vocab_size: Vocabulary size
            sample_logits: Sample logit values
            sample_probs: Sample probability values
            top_tokens: Top tokens with probabilities
        """
        self._header("LM Head - Predicting Next Token")

        batch, seq_len, hidden = input_shape

        self._print(f"\nProject to vocabulary:")
        self._print(f"  Input:  {self._shape_str(input_shape)}")
        self._print(f"  Weight: {self._shape_str((hidden, vocab_size))}")
        self._print(f"  Output: {self._shape_str((batch, seq_len, vocab_size))}")

        self._print(f"\nTake last position logits:")
        self._print(f"  logits: {self._shape_str((batch, vocab_size))}")
        self._print(f"  ({vocab_size} scores, one per possible token)")

        self._print(f"\nSoftmax → probabilities:")
        self._print(f"  probs = softmax(logits)")

        if top_tokens and self.config.show_numerical_examples:
            self._print(f"\nTop predictions:")
            for token, prob in top_tokens[:5]:
                bar_len = int(prob * 30)
                bar = "█" * bar_len
                self._print(f"  {token.ljust(12)} {prob * 100:5.1f}%  {bar}")


class SilentXRay(XRayVisualizer):
    """A no-op X-Ray visualizer that doesn't print anything."""

    def _print(self, text: str, end: str = "\n"):
        pass

    def show_tokenization(self, *args, **kwargs):
        pass

    def show_embedding_lookup(self, *args, **kwargs):
        pass

    def show_qkv_projection(self, *args, **kwargs):
        pass

    def show_attention_scores(self, *args, **kwargs):
        pass

    def show_softmax(self, *args, **kwargs):
        pass

    def show_attention_output(self, *args, **kwargs):
        pass

    def show_rope(self, *args, **kwargs):
        pass

    def show_ffn(self, *args, **kwargs):
        pass

    def show_kv_cache_structure(self, *args, **kwargs):
        pass

    def show_lm_head(self, *args, **kwargs):
        pass
