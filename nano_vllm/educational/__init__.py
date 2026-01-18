"""Educational module for nano-vllm inference visualization.

This module provides four educational modes to help users understand
what happens inside an LLM during inference:

1. Narrator Mode (--narrate): Real-time plain-English commentary
2. X-Ray Mode (--xray): Mathematical/tensor visualizations
3. Dashboard Mode (--dashboard): Rich terminal UI with live updates
4. Tutorial Mode (--tutorial): Interactive step-by-step learning

Usage:
    python -m nano_vllm.cli --model TinyLlama --prompt "Hello" --narrate
    python -m nano_vllm.cli --model TinyLlama --prompt "Hello" --xray
    python -m nano_vllm.cli --model TinyLlama --prompt "Hello" --dashboard
    python -m nano_vllm.cli --tutorial
"""

from nano_vllm.educational.visualizers import (
    attention_heatmap_ascii,
    memory_bar,
    probability_bars,
    token_sequence_box,
    model_architecture_diagram,
    attention_mechanism_diagram,
    kv_cache_diagram,
    paged_attention_diagram,
    token_generation_animation,
)

from nano_vllm.educational.explanations import (
    get_explanation,
    TOKENIZATION_EXPLANATION,
    EMBEDDING_EXPLANATION,
    ATTENTION_EXPLANATION,
    KV_CACHE_EXPLANATION,
    PREFILL_EXPLANATION,
    DECODE_EXPLANATION,
    SAMPLING_EXPLANATION,
    PAGED_ATTENTION_EXPLANATION,
)

from nano_vllm.educational.narrator import InferenceNarrator
from nano_vllm.educational.xray import XRayVisualizer
from nano_vllm.educational.dashboard import InferenceDashboard
from nano_vllm.educational.tutorial import InteractiveTutorial
from nano_vllm.educational.educational_engine import (
    EducationalEngine,
    EducationalConfig,
    create_educational_engine,
)

__all__ = [
    # Visualizers
    "attention_heatmap_ascii",
    "memory_bar",
    "probability_bars",
    "token_sequence_box",
    "model_architecture_diagram",
    "attention_mechanism_diagram",
    "kv_cache_diagram",
    "paged_attention_diagram",
    "token_generation_animation",
    # Explanations
    "get_explanation",
    "TOKENIZATION_EXPLANATION",
    "EMBEDDING_EXPLANATION",
    "ATTENTION_EXPLANATION",
    "KV_CACHE_EXPLANATION",
    "PREFILL_EXPLANATION",
    "DECODE_EXPLANATION",
    "SAMPLING_EXPLANATION",
    "PAGED_ATTENTION_EXPLANATION",
    # Main classes
    "InferenceNarrator",
    "XRayVisualizer",
    "InferenceDashboard",
    "InteractiveTutorial",
    # Educational engine
    "EducationalEngine",
    "EducationalConfig",
    "create_educational_engine",
]
