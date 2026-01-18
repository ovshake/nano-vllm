"""Educational engine wrapper with inference visualization hooks.

This module provides an educational wrapper around the LLMEngine that
calls narrator/xray/dashboard hooks during inference.
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from nano_vllm.engine import LLMEngine, GenerationOutput
from nano_vllm.core.sequence import Sequence
from nano_vllm.educational.narrator import InferenceNarrator, SilentNarrator, NarratorConfig
from nano_vllm.educational.xray import XRayVisualizer, SilentXRay, XRayConfig
from nano_vllm.educational.dashboard import InferenceDashboard, SilentDashboard


@dataclass
class EducationalConfig:
    """Configuration for educational modes."""

    narrate: bool = False  # Enable narrator mode
    xray: bool = False  # Enable X-Ray mode
    dashboard: bool = False  # Enable dashboard mode
    narrator_config: Optional[NarratorConfig] = None
    xray_config: Optional[XRayConfig] = None


class EducationalEngine:
    """Wrapper around LLMEngine that provides educational visualizations.

    This wrapper intercepts inference calls and provides hooks for:
    - Narrator: Plain-English explanations
    - X-Ray: Tensor/math visualizations
    - Dashboard: Live terminal UI

    Usage:
        config = EducationalConfig(narrate=True)
        engine = EducationalEngine(
            model_path="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            educational_config=config,
        )
        output = engine.generate("Hello world", max_tokens=50)
    """

    def __init__(
        self,
        model_path: str,
        educational_config: Optional[EducationalConfig] = None,
        **engine_kwargs,
    ):
        """Initialize the educational engine.

        Args:
            model_path: HuggingFace model ID or local path
            educational_config: Educational mode configuration
            **engine_kwargs: Additional arguments for LLMEngine
        """
        self.edu_config = educational_config or EducationalConfig()
        self.model_path = model_path

        # Initialize the base engine
        self.engine = LLMEngine(model_path, **engine_kwargs)

        # Initialize educational components
        if self.edu_config.narrate:
            narrator_config = self.edu_config.narrator_config or NarratorConfig()
            self.narrator = InferenceNarrator(narrator_config)
        else:
            self.narrator = SilentNarrator()

        if self.edu_config.xray:
            xray_config = self.edu_config.xray_config or XRayConfig()
            self.xray = XRayVisualizer(xray_config)
        else:
            self.xray = SilentXRay()

        if self.edu_config.dashboard:
            self.dashboard = InferenceDashboard()
        else:
            self.dashboard = SilentDashboard()

        # Track generation state
        self._current_prompt: str = ""
        self._prompt_tokens: List[str] = []
        self._prompt_token_ids: List[int] = []
        self._generated_tokens: List[str] = []
        self._decode_step: int = 0
        self._start_time: float = 0.0
        self._max_tokens: int = 0

    def _get_model_config_dict(self) -> Dict[str, Any]:
        """Get model config as a dictionary."""
        config = self.engine.config
        return {
            "num_hidden_layers": config.num_hidden_layers,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "num_attention_heads": config.num_attention_heads,
            "num_kv_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "intermediate_size": config.intermediate_size,
        }

    def _tokens_to_strings(self, token_ids: List[int]) -> List[str]:
        """Convert token IDs to their string representations."""
        return [self.engine.tokenizer.decode([tid]) for tid in token_ids]

    def _get_top_predictions(
        self,
        logits: torch.Tensor,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Get top-k predictions from logits.

        Args:
            logits: Model output logits [batch, seq, vocab]
            top_k: Number of top predictions to return

        Returns:
            List of (token_str, probability) tuples
        """
        # Get last position logits
        last_logits = logits[0, -1, :]  # [vocab_size]

        # Convert to probabilities
        probs = F.softmax(last_logits, dim=-1)

        # Get top-k
        top_probs, top_indices = torch.topk(probs, top_k)

        # Convert to token strings
        results = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            token_str = self.engine.tokenizer.decode([idx])
            results.append((token_str, prob))

        return results

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
    ) -> str:
        """Generate text with educational visualizations.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text
        """
        self._current_prompt = prompt
        self._max_tokens = max_tokens
        self._generated_tokens = []
        self._decode_step = 0
        self._start_time = time.time()

        # Start dashboard
        self.dashboard.start()

        try:
            # Set up dashboard with model info
            stats = self.engine.get_stats()
            self.dashboard.set_model_info(
                model_name=self.model_path,
                device=self.engine.device,
                dtype=str(self.engine.dtype).replace("torch.", ""),
                num_layers=stats["model_layers"],
                hidden_size=stats["hidden_size"],
                vocab_size=stats["vocab_size"],
                num_blocks=stats.get("total_blocks", 0),
                kv_cache_max_mb=stats.get("kv_cache_memory_mb", 0),
            )

            # Notify narrator of start
            self.narrator.on_start(
                model_name=self.model_path,
                model_config=self._get_model_config_dict(),
                prompt=prompt,
            )

            # Tokenize
            self._prompt_token_ids = self.engine.tokenizer.encode(prompt)
            self._prompt_tokens = self._tokens_to_strings(self._prompt_token_ids)

            # Narrator: tokenization
            self.narrator.on_tokenization(
                text=prompt,
                token_ids=self._prompt_token_ids,
                token_strs=self._prompt_tokens,
            )

            # X-Ray: tokenization
            self.xray.show_tokenization(
                text=prompt,
                token_ids=self._prompt_token_ids,
                token_strs=self._prompt_tokens,
            )

            # Dashboard: update tokens
            self.dashboard.update_tokens(prompt_tokens=self._prompt_tokens)
            self.dashboard.set_phase("prefill")
            self.dashboard.update_progress(
                total_prefill_tokens=len(self._prompt_token_ids),
                max_decode_steps=max_tokens,
            )

            # Run generation with hooks
            output = self._generate_with_hooks(prompt, max_tokens)

            # Completion
            elapsed_ms = (time.time() - self._start_time) * 1000
            self.narrator.on_generation_complete(
                prompt=prompt,
                generated_text=output,
                num_generated_tokens=len(self._generated_tokens),
                total_time_ms=elapsed_ms,
            )

            self.dashboard.set_phase("complete")

            return output

        finally:
            self.dashboard.stop()

    def _generate_with_hooks(
        self,
        prompt: str,
        max_tokens: int,
    ) -> str:
        """Run generation with educational hooks.

        This method reimplements generation logic to add hooks
        at each phase.
        """
        # Add request
        self.engine.add_request(prompt, max_tokens)

        # Track if we've done prefill narration
        prefill_narrated = False

        # Run step by step
        while self.engine.scheduler.has_pending_requests():
            # Get scheduled sequences
            scheduler_outputs = self.engine.scheduler.schedule()

            if scheduler_outputs.is_empty():
                continue

            # Handle prefill
            for seq in scheduler_outputs.prefill_sequences:
                if not prefill_narrated:
                    self.narrator.on_prefill_start(
                        num_tokens=len(self._prompt_token_ids),
                        num_layers=self.engine.config.num_hidden_layers,
                    )

                    # X-Ray: embedding lookup
                    self.xray.show_embedding_lookup(
                        token_ids=self._prompt_token_ids,
                        vocab_size=self.engine.config.vocab_size,
                        embedding_dim=self.engine.config.hidden_size,
                    )

                    prefill_narrated = True

                # Run prefill
                self._run_prefill_with_hooks(seq)

                # Prefill complete
                kv_memory = self.engine.get_stats().get("kv_cache_memory_mb", 0)
                self.narrator.on_prefill_complete(
                    num_tokens=len(self._prompt_token_ids),
                    total_memory_mb=kv_memory,
                )

                self.dashboard.update_progress(
                    prefill_tokens=len(self._prompt_token_ids),
                )

            # Handle decode
            if scheduler_outputs.decode_sequences:
                if self._decode_step == 0:
                    self.narrator.on_decode_start()
                    self.dashboard.set_phase("decode")

                self._run_decode_with_hooks(scheduler_outputs.decode_sequences)

            # Check for completion
            newly_finished = self.engine.scheduler.update_sequences(
                self.engine.tokenizer.eos_token_id
            )

            for seq in newly_finished:
                # Free blocks
                if self.engine.use_paged_attention and seq.block_table is not None:
                    self.engine.block_manager.free_sequence_blocks(seq.block_table)
                    seq.block_table = None

        # Get output
        outputs = [self.engine._create_output(seq)
                   for seq in self.engine.scheduler.finished]
        self.engine.scheduler.finished.clear()

        return outputs[0].generated_text if outputs else ""

    def _run_prefill_with_hooks(self, seq: Sequence):
        """Run prefill phase with educational hooks."""
        # Update dashboard for each layer (simulated since we don't have per-layer hooks in the model)
        num_layers = self.engine.config.num_hidden_layers

        # For narrator: simulate layer progress
        for layer_idx in range(num_layers):
            self.narrator.on_layer_start(layer_idx, num_layers)
            self.dashboard.update_progress(current_layer=layer_idx)

        # X-Ray: show QKV projection for first layer
        self.xray.show_qkv_projection(
            layer_idx=0,
            input_shape=(1, len(self._prompt_token_ids), self.engine.config.hidden_size),
            hidden_size=self.engine.config.hidden_size,
            num_heads=self.engine.config.num_attention_heads,
            num_kv_heads=self.engine.config.num_key_value_heads,
            head_dim=self.engine.config.head_dim,
        )

        # Actually run prefill
        self.engine._run_prefill(seq)

        # Record first generated token
        if seq.output_token_ids:
            token_id = seq.output_token_ids[-1]
            token_str = self.engine.tokenizer.decode([token_id])
            self._generated_tokens.append(token_str)

    def _run_decode_with_hooks(self, sequences: List[Sequence]):
        """Run decode phase with educational hooks."""
        self._decode_step += 1

        # Get the input token for narration
        seq = sequences[0]
        input_token_id = seq.get_last_token_id()
        input_token_str = self.engine.tokenizer.decode([input_token_id])

        # Get logits by running forward pass manually to capture predictions
        if self.engine.use_paged_attention:
            # Prepare inputs
            input_ids = torch.tensor(
                [[s.get_last_token_id()] for s in sequences],
                dtype=torch.long,
                device=self.engine.device,
            )

            # Maybe allocate new blocks
            for s in sequences:
                new_blocks_needed = s.get_num_new_blocks_needed(self.engine.block_size)
                if new_blocks_needed > 0:
                    for _ in range(new_blocks_needed):
                        block_id = self.engine.block_manager.allocate_block()
                        s.block_table.append_block(block_id)

            block_tables = [s.block_table for s in sequences]
            start_positions = [s.get_len() - 1 for s in sequences]
            context_lens = [s.get_len() for s in sequences]

            # Forward pass
            logits = self.engine.model(
                input_ids,
                block_kv_cache=self.engine.block_kv_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                start_positions=start_positions,
            )
        else:
            # Legacy path
            input_ids = torch.tensor(
                [[s.get_last_token_id()] for s in sequences],
                dtype=torch.long,
                device=self.engine.device,
            )
            kv_caches = [s.kv_cache for s in sequences]
            logits = self.engine.model(input_ids, kv_caches=kv_caches)

        # Get top predictions for educational display
        top_predictions = self._get_top_predictions(logits, top_k=5)

        # Sample
        next_tokens = self.engine.sampler.sample(logits)

        # Update sequences
        for i, s in enumerate(sequences):
            s.append_token(next_tokens[i].item())

        # Get sampled token info
        sampled_token_id = next_tokens[0].item()
        sampled_token_str = self.engine.tokenizer.decode([sampled_token_id])
        sampled_prob = top_predictions[0][1] if top_predictions else 0.0

        # Track generated tokens
        self._generated_tokens.append(sampled_token_str)

        # Narrator: decode step
        self.narrator.on_decode_step(
            step=self._decode_step,
            input_token=input_token_str,
            top_predictions=top_predictions,
            sampled_token=sampled_token_str,
            sampled_prob=sampled_prob,
        )

        # X-Ray: show LM head (first decode step only)
        if self._decode_step == 1:
            self.xray.show_lm_head(
                input_shape=(1, 1, self.engine.config.hidden_size),
                vocab_size=self.engine.config.vocab_size,
                top_tokens=top_predictions,
            )

        # Dashboard: update
        self.dashboard.update_progress(decode_step=self._decode_step)
        self.dashboard.update_tokens(
            generated_tokens=self._generated_tokens,
            top_predictions=top_predictions,
        )

        # Update memory stats
        stats = self.engine.get_stats()
        self.dashboard.update_memory(
            kv_cache_mb=stats.get("kv_cache_memory_mb", 0),
            used_blocks=stats.get("used_blocks", 0),
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        return self.engine.get_stats()


def create_educational_engine(
    model_path: str,
    narrate: bool = False,
    xray: bool = False,
    dashboard: bool = False,
    **engine_kwargs,
) -> EducationalEngine:
    """Factory function to create an educational engine.

    Args:
        model_path: HuggingFace model ID or local path
        narrate: Enable narrator mode
        xray: Enable X-Ray mode
        dashboard: Enable dashboard mode
        **engine_kwargs: Additional arguments for LLMEngine

    Returns:
        Configured EducationalEngine
    """
    config = EducationalConfig(
        narrate=narrate,
        xray=xray,
        dashboard=dashboard,
    )
    return EducationalEngine(
        model_path=model_path,
        educational_config=config,
        **engine_kwargs,
    )
