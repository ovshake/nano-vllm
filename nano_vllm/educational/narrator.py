"""Narrator mode - Real-time plain-English commentary during inference.

The narrator provides educational explanations as each step of inference
happens, making it feel like watching surgery with an expert explaining
each step.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import sys

from nano_vllm.educational.visualizers import (
    attention_heatmap_ascii,
    probability_bars,
    token_sequence_box,
    memory_bar,
    act_header,
    insight_box,
    box_text,
    model_architecture_diagram,
    attention_mechanism_diagram,
    kv_cache_diagram,
)
from nano_vllm.educational.explanations import get_explanation


@dataclass
class NarratorConfig:
    """Configuration for narrator output."""

    show_architecture: bool = True  # Show model architecture at start
    show_attention_patterns: bool = True  # Show attention heatmaps
    show_token_probabilities: bool = True  # Show top-k predictions
    show_memory_stats: bool = True  # Show KV cache memory usage
    show_insights: bool = True  # Show "WHY" insights
    verbosity: int = 2  # 0=minimal, 1=normal, 2=detailed
    color: bool = True  # Use ANSI colors (if terminal supports)
    delay_between_acts: float = 0.0  # Optional delay for dramatic effect


class InferenceNarrator:
    """Provides real-time educational commentary during inference.

    The narrator is called by the engine at key points during inference
    to explain what's happening in plain English.

    Usage:
        narrator = InferenceNarrator()
        narrator.on_start(model_config, prompt)
        narrator.on_tokenization(text, token_ids, token_strs)
        narrator.on_prefill_start(num_tokens, num_layers)
        ...
    """

    def __init__(self, config: Optional[NarratorConfig] = None):
        """Initialize the narrator.

        Args:
            config: Narrator configuration options
        """
        self.config = config or NarratorConfig()
        self.act_number = 0
        self.current_prompt = ""
        self.model_config: Optional[Dict[str, Any]] = None
        self._generated_tokens: List[str] = []
        self._prompt_tokens: List[str] = []

    def _print(self, text: str, end: str = "\n"):
        """Print text to stdout."""
        print(text, end=end, flush=True)

    def _section(self, title: str):
        """Print a section divider."""
        self._print(f"\n{'─' * 65}")
        self._print(f"  {title}")
        self._print(f"{'─' * 65}")

    def _act(self, title: str) -> str:
        """Create an act header."""
        self.act_number += 1
        return act_header(self.act_number, title)

    def _insight(self, text: str):
        """Print an insight box if enabled."""
        if self.config.show_insights:
            self._print(insight_box(text))

    # =========================================================================
    # LIFECYCLE EVENTS
    # =========================================================================

    def on_start(
        self,
        model_name: str,
        model_config: Dict[str, Any],
        prompt: str,
    ):
        """Called at the start of inference.

        Args:
            model_name: Name of the model
            model_config: Model configuration dict
            prompt: The input prompt
        """
        self.model_config = model_config
        self.current_prompt = prompt
        self.act_number = 0
        self._generated_tokens = []

        # Welcome message
        self._print("\n" + "═" * 65)
        self._print("  🎓 INFERENCE ANATOMY - Educational Mode")
        self._print("  Understanding what happens inside an LLM")
        self._print("═" * 65)

        self._print(f"\n📖 Prompt: \"{prompt}\"")
        self._print(f"🤖 Model: {model_name}")

        # Model stats
        num_layers = model_config.get("num_hidden_layers", "?")
        hidden_size = model_config.get("hidden_size", "?")
        num_heads = model_config.get("num_attention_heads", "?")
        num_kv_heads = model_config.get("num_kv_heads", "?")
        vocab_size = model_config.get("vocab_size", "?")

        self._print(f"\n📊 Model Architecture:")
        self._print(f"   • {num_layers} transformer layers")
        self._print(f"   • {hidden_size}-dimensional embeddings")
        self._print(f"   • {num_heads} attention heads ({num_kv_heads} KV heads)")
        self._print(f"   • {vocab_size} token vocabulary")

        if self.config.show_architecture and self.config.verbosity >= 2:
            self._print("\n" + model_architecture_diagram())

    def on_tokenization(
        self,
        text: str,
        token_ids: List[int],
        token_strs: List[str],
    ):
        """Called after tokenization.

        Args:
            text: Original text
            token_ids: Token IDs
            token_strs: Token strings
        """
        self._prompt_tokens = token_strs

        self._print(self._act("TOKENIZATION"))

        self._print(f"Converting your prompt into numbers the model understands...")
        self._print(f"\n  \"{text}\"")
        self._print(f"       ↓ Tokenizer (BPE algorithm)")

        # Show token breakdown
        token_display = " ".join(f"[{t}]" for t in token_strs)
        id_display = str(token_ids)
        self._print(f"  {token_display} → {id_display}")

        self._print(f"\n  📊 {len(token_ids)} tokens")

        self._insight(get_explanation("tokenization", "why"))

    def on_embedding_lookup(
        self,
        num_tokens: int,
        embedding_dim: int,
    ):
        """Called after embedding lookup.

        Args:
            num_tokens: Number of tokens
            embedding_dim: Embedding dimension
        """
        if self.config.verbosity >= 2:
            self._section("EMBEDDING LOOKUP")
            self._print(f"  Looking up learned vector for each token...")
            self._print(f"  {num_tokens} tokens × {embedding_dim} dimensions")
            self._print(f"  = [{num_tokens}, {embedding_dim}] tensor")
            self._insight(get_explanation("embedding", "why"))

    def on_prefill_start(
        self,
        num_tokens: int,
        num_layers: int,
    ):
        """Called at the start of prefill phase.

        Args:
            num_tokens: Number of prompt tokens
            num_layers: Number of model layers
        """
        self._print(self._act("PREFILL PHASE (The 'Reading' Phase)"))

        self._print(f"The model reads your entire prompt at once...")
        self._print(f"\n  📊 Processing {num_tokens} tokens through {num_layers} layers")
        self._print(f"  ✓ Parallel computation (all tokens at once)")
        self._print(f"  ✓ Building the KV cache")

        self._insight(get_explanation("prefill", "why"))

    def on_layer_start(
        self,
        layer_idx: int,
        total_layers: int,
    ):
        """Called at the start of each layer.

        Args:
            layer_idx: Current layer index (0-based)
            total_layers: Total number of layers
        """
        if self.config.verbosity >= 2:
            progress = "█" * (layer_idx + 1) + "░" * (total_layers - layer_idx - 1)
            self._print(f"  Layer {layer_idx + 1}/{total_layers}: [{progress}]", end="\r")

    def on_attention_computed(
        self,
        layer_idx: int,
        attention_weights: Optional[List[List[float]]] = None,
        tokens: Optional[List[str]] = None,
    ):
        """Called after attention is computed.

        Args:
            layer_idx: Current layer index
            attention_weights: Optional attention weights [query_len, key_len]
            tokens: Optional token strings for labels
        """
        if (
            self.config.show_attention_patterns
            and attention_weights is not None
            and tokens is not None
            and self.config.verbosity >= 2
            and layer_idx == 0  # Only show first layer to avoid spam
        ):
            self._print(f"\n  🧠 Layer {layer_idx + 1}: Attention Pattern (who looks at whom)")
            self._print(attention_heatmap_ascii(
                attention_weights,
                row_labels=tokens,
                col_labels=tokens,
            ))
            self._insight("Each row shows what that token attends to.\n"
                         "Causal mask: tokens can only see past, not future.")

    def on_kv_cache_update(
        self,
        layer_idx: int,
        num_tokens: int,
        memory_bytes: int,
    ):
        """Called after KV cache is updated.

        Args:
            layer_idx: Current layer index
            num_tokens: Total tokens in cache
            memory_bytes: Total memory used
        """
        if self.config.show_memory_stats and self.config.verbosity >= 2:
            if layer_idx == 0:  # Only show once per forward pass
                memory_mb = memory_bytes / (1024 * 1024)
                self._print(f"\n  💾 KV Cache: {num_tokens} tokens, {memory_mb:.2f}MB")

    def on_prefill_complete(
        self,
        num_tokens: int,
        total_memory_mb: float,
    ):
        """Called after prefill is complete.

        Args:
            num_tokens: Number of tokens processed
            total_memory_mb: Total KV cache memory
        """
        self._print(f"\n  ✅ Prefill complete!")
        self._print(f"     • {num_tokens} tokens processed")
        self._print(f"     • KV cache: {total_memory_mb:.1f}MB")
        self._insight(get_explanation("kv_cache", "why"))

    def on_decode_start(self):
        """Called at the start of decode phase."""
        self._print(self._act("DECODE PHASE (Token-by-Token Generation)"))
        self._print("Now generating one token at a time...")
        self._insight(get_explanation("decode", "why"))

    def on_decode_step(
        self,
        step: int,
        input_token: str,
        top_predictions: List[tuple],  # [(token_str, probability), ...]
        sampled_token: str,
        sampled_prob: float,
    ):
        """Called after each decode step.

        Args:
            step: Decode step number (1-indexed)
            input_token: The input token for this step
            top_predictions: Top-k predictions with probabilities
            sampled_token: The token that was sampled
            sampled_prob: Probability of sampled token
        """
        self._generated_tokens.append(sampled_token)

        self._print(f"\n  Step {step}: Predicting token #{len(self._prompt_tokens) + step}")
        self._print(f"  ├── Input: Previous tokens (via KV cache) + \"{input_token}\"")

        if self.config.show_token_probabilities:
            self._print(f"  ├── Output: Probability distribution over vocabulary")
            self._print(f"  │")

            # Show top predictions
            probs = [p for _, p in top_predictions]
            labels = [t for t, _ in top_predictions]
            self._print(f"  │   Top 5 predictions:")
            self._print(probability_bars(probs, labels, max_width=25, top_k=5))

        self._print(f"  │")
        self._print(f"  └── 🎲 Sampled: \"{sampled_token}\" ({sampled_prob*100:.1f}%)")

        # Show current generated text
        all_tokens = self._prompt_tokens + self._generated_tokens
        self._print(f"\n  Current output: {' '.join(all_tokens)}")

    def on_generation_complete(
        self,
        prompt: str,
        generated_text: str,
        num_generated_tokens: int,
        total_time_ms: float,
    ):
        """Called when generation is complete.

        Args:
            prompt: Original prompt
            generated_text: Full generated text
            num_generated_tokens: Number of tokens generated
            total_time_ms: Total generation time in milliseconds
        """
        self._print(self._act("GENERATION COMPLETE"))

        self._print(f"\n📝 Final Output:")
        self._print(box_text(generated_text, title="Generated Text", width=65))

        tokens_per_sec = num_generated_tokens / (total_time_ms / 1000) if total_time_ms > 0 else 0
        self._print(f"\n📊 Statistics:")
        self._print(f"   • Generated {num_generated_tokens} tokens")
        self._print(f"   • Time: {total_time_ms:.1f}ms")
        self._print(f"   • Speed: {tokens_per_sec:.1f} tokens/sec")

        self._print("\n" + "═" * 65)
        self._print("  🎓 End of Inference Anatomy")
        self._print("═" * 65 + "\n")

    # =========================================================================
    # SUPPLEMENTARY EXPLANATIONS
    # =========================================================================

    def explain_attention(self):
        """Show detailed attention explanation."""
        self._print("\n" + attention_mechanism_diagram())
        self._insight(get_explanation("attention", "why"))

    def explain_kv_cache(self):
        """Show detailed KV cache explanation."""
        self._print("\n" + kv_cache_diagram())
        self._insight(get_explanation("kv_cache", "detailed"))

    def explain_sampling(self):
        """Explain the sampling process."""
        self._section("SAMPLING STRATEGIES")
        self._print(get_explanation("sampling", "detailed"))


class SilentNarrator(InferenceNarrator):
    """A no-op narrator that doesn't print anything.

    Used when educational mode is disabled but the engine still
    calls narrator methods.
    """

    def _print(self, text: str, end: str = "\n"):
        pass

    def on_start(self, *args, **kwargs):
        pass

    def on_tokenization(self, *args, **kwargs):
        pass

    def on_embedding_lookup(self, *args, **kwargs):
        pass

    def on_prefill_start(self, *args, **kwargs):
        pass

    def on_layer_start(self, *args, **kwargs):
        pass

    def on_attention_computed(self, *args, **kwargs):
        pass

    def on_kv_cache_update(self, *args, **kwargs):
        pass

    def on_prefill_complete(self, *args, **kwargs):
        pass

    def on_decode_start(self, *args, **kwargs):
        pass

    def on_decode_step(self, *args, **kwargs):
        pass

    def on_generation_complete(self, *args, **kwargs):
        pass
