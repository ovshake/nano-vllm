"""Educational text content for LLM inference explanations.

This module contains all the educational text used by the narrator,
tutorial, and other educational modes. The explanations are organized
by topic and can include both short summaries and detailed descriptions.
"""

from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class Explanation:
    """An educational explanation with multiple detail levels."""

    short: str  # One-line summary
    medium: str  # 2-3 sentence explanation
    detailed: str  # Full explanation with examples
    why: str  # Why this matters / intuition


# =============================================================================
# TOKENIZATION
# =============================================================================

TOKENIZATION_EXPLANATION = Explanation(
    short="Converting text to numbers the model understands.",
    medium="""LLMs can't read text directly - they process numbers. Tokenization
splits text into tokens (words or word-pieces) and converts each to a unique ID
from a vocabulary of ~32,000 tokens.""",
    detailed="""Tokenization is the first step in LLM inference. The model has a
fixed vocabulary of tokens (typically 32,000 for LLaMA models) that was learned
during training. Each token might be:
- A complete word: "the" → 450
- A word piece: "capital" might be "cap" + "ital"
- A single character or punctuation

The tokenizer uses Byte-Pair Encoding (BPE) algorithm:
1. Start with individual characters
2. Repeatedly merge most frequent pairs
3. Stop when vocabulary size is reached

This allows handling any text, even words never seen in training.""",
    why="""WHY TOKENS? Neural networks need numerical input. Token IDs let us
map infinite text possibilities to a fixed vocabulary. The model learns
embeddings (vector representations) for each token during training.""",
)


# =============================================================================
# EMBEDDING
# =============================================================================

EMBEDDING_EXPLANATION = Explanation(
    short="Looking up the learned vector representation for each token.",
    medium="""Each token ID is used to look up a learned embedding vector from a
table. These embeddings encode semantic meaning - similar words have similar
vectors. For LLaMA, each token becomes a 4096-dimensional vector.""",
    detailed="""The embedding layer is a simple lookup table:
- Shape: [vocab_size, hidden_size] e.g., [32000, 4096]
- Token ID 450 → Row 450 of the table → 4096 numbers

These embeddings are LEARNED during training:
- Semantically similar words cluster together
- Classic example: king - man + woman ≈ queen
- The model learns these relationships from massive text data

For a sequence of 5 tokens:
Input:  [450, 7483, 310, 3444, 338]  (5 token IDs)
Output: [5, 4096] tensor           (5 embedding vectors)""",
    why="""WHY EMBEDDINGS? Raw token IDs (just integers) contain no meaning.
Embeddings encode semantic relationships in a high-dimensional space where
the model can learn patterns. Similar meanings → similar vectors.""",
)


# =============================================================================
# ATTENTION
# =============================================================================

ATTENTION_EXPLANATION = Explanation(
    short="Allowing each token to look at and gather information from other tokens.",
    medium="""Self-attention lets each position 'attend' to all previous positions.
Each token creates Query (what it's looking for), Key (what it contains), and
Value (information to share). Attention scores determine how much each token
influences others.""",
    detailed="""Self-attention is the core mechanism of transformers:

Step 1: Create Q, K, V projections
- Query: "What am I looking for?"
- Key:   "What do I contain?"
- Value: "What information can I give?"

Step 2: Compute attention scores
- scores = Q @ K^T / sqrt(head_dim)
- Higher score = more attention
- Causal mask: can only see past, not future

Step 3: Apply softmax (normalize to probabilities)
- Each row sums to 1.0
- Masked positions get 0 probability

Step 4: Weighted sum of values
- output = softmax(scores) @ V
- Each position gets a weighted mix of all values

Multi-head attention:
- Split into multiple heads (e.g., 32 heads)
- Each head learns different attention patterns
- Concatenate and project back""",
    why="""WHY ATTENTION? It lets the model relate any two positions in the
sequence, regardless of distance. In "The capital of France is _", the model
can directly attend from "_" to "France" to predict "Paris", without the
information having to pass through all intermediate positions.""",
)


# =============================================================================
# KV CACHE
# =============================================================================

KV_CACHE_EXPLANATION = Explanation(
    short="Caching computed Key and Value vectors to avoid redundant computation.",
    medium="""During generation, we compute K and V for each new token. Without
caching, we'd recompute K,V for ALL tokens at every step (quadratic cost!).
KV cache stores past K,V, so we only compute for the new token (linear cost).""",
    detailed="""The KV Cache optimization:

WITHOUT CACHE (naive approach):
Step 1: Process [The]                     - Compute K,V for 1 token
Step 2: Process [The, capital]            - Compute K,V for 2 tokens
Step 3: Process [The, capital, of]        - Compute K,V for 3 tokens
...
Total: 1+2+3+...+n = O(n²) computations!

WITH CACHE:
Prefill: Process all prompt tokens at once
- Compute K,V for [The, capital, of, France, is]
- Store in cache

Decode: Only process NEW token
- Step 1: Compute K,V for [Paris] only, append to cache
- Step 2: Compute K,V for [.] only, append to cache
...
Total: n + 1 + 1 + ... = O(n) computations!

Memory usage for KV cache:
tokens × layers × 2 (K,V) × kv_heads × head_dim × dtype_size
5 tokens × 32 layers × 2 × 8 heads × 128 dim × 2 bytes = 2.6MB""",
    why="""WHY CACHE? Attention needs to see all previous tokens. Without
caching, we'd recompute the same K,V vectors over and over. The cache trades
memory for compute, enabling fast autoregressive generation.""",
)


# =============================================================================
# PREFILL
# =============================================================================

PREFILL_EXPLANATION = Explanation(
    short="Processing the entire prompt at once (parallel, compute-bound).",
    medium="""Prefill is the 'reading' phase where the model processes all prompt
tokens in parallel. This is compute-bound (lots of matrix multiplications) and
produces the initial KV cache entries.""",
    detailed="""The prefill phase:

1. All prompt tokens processed SIMULTANEOUSLY
   - [The, capital, of, France, is] → forward pass together
   - Takes advantage of GPU parallelism

2. Characteristics:
   - Compute-bound: Many FLOPs, high GPU utilization
   - Memory efficient: One forward pass for all tokens
   - Produces initial KV cache state

3. Output:
   - KV cache populated for all prompt tokens
   - Logits for last position → sample first generated token

Chunked Prefill (optimization):
- Very long prompts may overwhelm memory
- Process in chunks (e.g., 512 tokens at a time)
- Trade latency for memory efficiency""",
    why="""WHY PARALLEL PREFILL? GPUs excel at parallel computation. Processing
all prompt tokens together is much faster than one at a time. This is why
prompts are 'read' quickly, but generation is slower (one token at a time).""",
)


# =============================================================================
# DECODE
# =============================================================================

DECODE_EXPLANATION = Explanation(
    short="Generating tokens one at a time (sequential, memory-bound).",
    medium="""Decode is the 'writing' phase where tokens are generated one by one.
Each new token depends on all previous ones, so we can't parallelize. This is
memory-bound due to loading the large KV cache for each step.""",
    detailed="""The decode phase:

1. Generate ONE token per step:
   - Can't parallelize: token N+1 depends on token N
   - Each step: forward pass → sample → append to sequence

2. Characteristics:
   - Memory-bound: Need to load entire KV cache for each step
   - Low GPU utilization: Small batch (seq_len=1)
   - Bottleneck: Memory bandwidth, not compute

3. Each decode step:
   a. Input: Last generated token [seq_len=1]
   b. Look up embedding
   c. For each layer:
      - Compute Q, K, V for new token
      - Append K, V to cache
      - Attend to ALL cached K, V
      - Apply FFN
   d. Compute logits
   e. Sample next token

Batching helps:
- Process multiple sequences together
- Better GPU utilization
- Same memory bandwidth, more useful work""",
    why="""WHY ONE AT A TIME? Each token's probability depends on ALL previous
tokens. There's no way to know token #7 without generating token #6 first.
This sequential dependency is why generation is slower than prefill.""",
)


# =============================================================================
# SAMPLING
# =============================================================================

SAMPLING_EXPLANATION = Explanation(
    short="Choosing the next token from the probability distribution.",
    medium="""The model outputs logits (raw scores) for all 32,000 tokens. Softmax
converts these to probabilities. Sampling strategies like greedy (pick highest),
top-k, or temperature control the selection.""",
    detailed="""Token sampling process:

1. Model outputs logits: [batch, seq, vocab_size]
   - Raw scores for each possible next token
   - Not probabilities yet!

2. Convert to probabilities: softmax(logits / temperature)
   - Temperature < 1: More confident, less random
   - Temperature > 1: More random, more creative
   - Temperature = 1: Original distribution

3. Sampling strategies:

   GREEDY (deterministic):
   - Pick argmax(probabilities)
   - Always same output for same input
   - Good for factual tasks

   TOP-K:
   - Only consider top K tokens
   - Sample randomly from those K
   - More diverse outputs

   TOP-P (nucleus):
   - Include tokens until cumulative prob > P
   - Adapts to distribution shape
   - Popular for creative tasks

   TEMPERATURE:
   - Scales logits before softmax
   - Lower = sharper, higher = flatter

4. Example:
   logits: [5.2, 2.1, 1.8, 0.3, ...]
   probs:  [87%, 4%, 2%, 1%, ...]  ← after softmax
   greedy: Always pick "Paris" (87%)
   top-k=3: Random from {Paris, the, a}""",
    why="""WHY SAMPLE? The model produces a probability distribution, not a single
answer. Sampling lets us control the creativity/determinism tradeoff. Greedy
is predictable but boring; high temperature is creative but potentially incoherent.""",
)


# =============================================================================
# PAGED ATTENTION
# =============================================================================

PAGED_ATTENTION_EXPLANATION = Explanation(
    short="Managing KV cache memory like virtual memory pages.",
    medium="""Traditional KV cache pre-allocates max_length for each sequence,
wasting memory. PagedAttention divides KV cache into blocks, allocating them
on-demand as sequences grow. This enables efficient memory sharing.""",
    detailed="""PagedAttention (vLLM's innovation):

Problem: Variable-length sequences
- Seq A: 10 tokens, Seq B: 100 tokens, Seq C: 50 tokens
- Traditional: Allocate max_length (e.g., 2048) for each
- Waste: Most of that memory is empty!

Solution: Page-based allocation (like OS virtual memory)

1. Block Pool:
   - Divide GPU memory into fixed-size blocks
   - Each block holds K,V for N tokens (e.g., N=16)
   - [Block0][Block1][Block2]...[BlockM]

2. Block Tables:
   - Each sequence has a mapping: logical → physical blocks
   - Seq A: [3, 7]        (uses blocks 3 and 7)
   - Seq B: [1, 4, 5, 8]  (uses blocks 1, 4, 5, 8)

3. Benefits:
   - No wasted memory: Allocate exactly what's needed
   - Dynamic growth: Add blocks as sequence grows
   - Prefix sharing: Same prefix → share blocks!

4. Prefix caching:
   - "The capital of France" appears in many prompts
   - Cache its KV blocks, share across sequences
   - Hash: (token_ids) → block_ids

Memory savings: Up to 4x more sequences in same memory!""",
    why="""WHY PAGED? Without PagedAttention, serving many concurrent requests
wastes enormous memory on padding. PagedAttention enables high-throughput
serving by packing sequences efficiently and sharing common prefixes.""",
)


# =============================================================================
# RMS NORM
# =============================================================================

RMSNORM_EXPLANATION = Explanation(
    short="Normalizing layer inputs using root mean square (simpler than LayerNorm).",
    medium="""RMSNorm normalizes by dividing by the root mean square of elements,
without centering (no mean subtraction). It's simpler and faster than LayerNorm
while being equally effective for transformers.""",
    detailed="""RMSNorm (Root Mean Square Normalization):

LayerNorm: y = (x - mean) / std * gamma + beta
RMSNorm:   y = x / RMS(x) * gamma

where RMS(x) = sqrt(mean(x²) + epsilon)

Why simpler?
- No mean calculation (save one reduction)
- No beta parameter (just scale, no shift)
- ~10-15% faster than LayerNorm

Used before attention and FFN in each layer:
x → RMSNorm → Attention → + (residual)
x → RMSNorm → FFN → + (residual)

This is 'pre-norm' architecture (normalize before, not after).
Training is more stable with pre-norm.""",
    why="""WHY RMSNORM? Empirically works as well as LayerNorm for transformers
but is computationally cheaper. The key insight: centering (subtracting mean)
isn't necessary for the re-centering power of normalization.""",
)


# =============================================================================
# ROTARY POSITION EMBEDDING (RoPE)
# =============================================================================

ROPE_EXPLANATION = Explanation(
    short="Encoding position by rotating Q and K vectors.",
    medium="""RoPE encodes position information by applying a rotation to Q and K
vectors based on their position. This enables the model to learn relative
positions (how far apart two tokens are) rather than just absolute positions.""",
    detailed="""Rotary Position Embedding (RoPE):

Traditional: Add position embeddings to token embeddings
RoPE: Rotate Q and K vectors by position-dependent angles

The rotation:
- Split Q into pairs: (q1, q2), (q3, q4), ...
- Rotate each pair by angle θ_pos
- Same for K vectors

Key insight: q_rotated · k_rotated depends on (pos_q - pos_k)
- Relative position naturally emerges!
- No need to explicitly model absolute positions

Formula:
q_rotated = q * cos(θ) + rotate_half(q) * sin(θ)

Benefits:
- Handles any sequence length (extrapolates)
- Relative position attention
- Works with KV cache (rotate once, cache)

The θ values use different frequencies for each dimension pair,
similar to the original sinusoidal position encoding.""",
    why="""WHY ROPE? Transformers need position information (they're position-
invariant otherwise). RoPE elegantly encodes relative positions into the
attention computation itself, improving long-context understanding.""",
)


# =============================================================================
# GROUPED QUERY ATTENTION (GQA)
# =============================================================================

GQA_EXPLANATION = Explanation(
    short="Sharing KV heads across multiple query heads to save memory.",
    medium="""GQA uses fewer KV heads than query heads. For example, 32 Q heads
might share 8 KV heads (4:1 ratio). This dramatically reduces KV cache size
while maintaining most of the model quality.""",
    detailed="""Grouped Query Attention (GQA):

Standard MHA: Q heads = K heads = V heads (e.g., all 32)
GQA: Q heads = 32, K heads = V heads = 8 (4:1 ratio)

Memory savings:
- KV cache size: tokens × layers × 2 × kv_heads × head_dim × dtype
- GQA (8 heads): 4x smaller than MHA (32 heads)!

How it works:
- 32 Q heads grouped into 8 groups of 4
- Each group shares one K head and one V head
- Still compute full attention, just with repeated K/V

Code: repeat K,V to match Q heads
K_expanded = K.repeat_interleave(num_groups, dim=1)
# [batch, 8, seq, dim] → [batch, 32, seq, dim]

Quality vs efficiency tradeoff:
- MHA: Best quality, 4x memory
- MQA: Least quality, 1x memory
- GQA: Near-MHA quality, ~1.5x memory (sweet spot!)""",
    why="""WHY GQA? KV cache is the main memory bottleneck for long contexts.
GQA dramatically reduces cache size while keeping most of MHA's expressiveness.
This enables longer contexts or more concurrent requests.""",
)


# =============================================================================
# SWIGLU FFN
# =============================================================================

SWIGLU_EXPLANATION = Explanation(
    short="A gated feed-forward network using SiLU activation.",
    medium="""SwiGLU combines gating with SiLU (Swish) activation. Instead of
just up-project → activation → down-project, it uses:
gate(x) * SiLU(up(x)) → down. This learns what information to pass through.""",
    detailed="""SwiGLU Feed-Forward Network:

Standard FFN:
out = down(ReLU(up(x)))

SwiGLU:
out = down(SiLU(gate(x)) * up(x))

where SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))

Components:
- gate_proj: hidden → intermediate (11008 for LLaMA)
- up_proj: hidden → intermediate
- down_proj: intermediate → hidden

Why it works:
1. gate(x) learns "what to keep"
2. SiLU adds non-linearity
3. up(x) provides the actual content
4. Element-wise multiply = selective filtering
5. down projects back

Parameter count:
- Standard: 2 × hidden × intermediate
- SwiGLU: 3 × hidden × intermediate (1.5x more!)
- But same FLOPs (the multiply is cheap)

Empirically outperforms ReLU/GELU FFN.""",
    why="""WHY SWIGLU? The gating mechanism lets the network learn which
features to amplify and which to suppress. It's like having a learned
attention mechanism within the FFN, improving capacity without more FLOPs.""",
)


# =============================================================================
# FLASH ATTENTION
# =============================================================================

FLASH_ATTENTION_EXPLANATION = Explanation(
    short="Memory-efficient attention using tiling and recomputation.",
    medium="""FlashAttention computes attention without materializing the full
N×N attention matrix. It uses tiling to fit in GPU SRAM and recomputes
attention during backprop instead of storing it.""",
    detailed="""FlashAttention - IO-Aware Attention:

Problem: Standard attention is memory-bound
- Compute QK^T: [N, N] matrix (huge for long sequences!)
- Store for softmax: O(N²) memory
- GPU compute is fast, but memory access is slow

Solution: Never materialize the full matrix

1. Tiling:
   - Process Q, K, V in blocks that fit in SRAM
   - SRAM: ~20MB, very fast (19TB/s)
   - HBM: ~80GB, slower (2TB/s)

2. Online softmax:
   - Compute softmax incrementally
   - Keep running max and sum statistics
   - Update as we process each K,V block

3. Kernel fusion:
   - One kernel: load Q block, iterate K/V blocks, write output
   - Avoid HBM reads/writes for intermediate results

Memory: O(N) instead of O(N²)
Speed: 2-4x faster than standard attention

FlashAttention-2 improvements:
- Better parallelization across sequence length
- Reduced non-matmul FLOPs
- Even faster for long sequences""",
    why="""WHY FLASH? Memory bandwidth is the bottleneck. Standard attention
reads/writes O(N²) data. FlashAttention reads O(N) data by keeping computation
in fast SRAM. Enables longer sequences with less memory.""",
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

EXPLANATIONS: Dict[str, Explanation] = {
    "tokenization": TOKENIZATION_EXPLANATION,
    "embedding": EMBEDDING_EXPLANATION,
    "attention": ATTENTION_EXPLANATION,
    "kv_cache": KV_CACHE_EXPLANATION,
    "prefill": PREFILL_EXPLANATION,
    "decode": DECODE_EXPLANATION,
    "sampling": SAMPLING_EXPLANATION,
    "paged_attention": PAGED_ATTENTION_EXPLANATION,
    "rmsnorm": RMSNORM_EXPLANATION,
    "rope": ROPE_EXPLANATION,
    "gqa": GQA_EXPLANATION,
    "swiglu": SWIGLU_EXPLANATION,
    "flash_attention": FLASH_ATTENTION_EXPLANATION,
}


def get_explanation(topic: str, level: str = "medium") -> str:
    """Get an explanation for a topic at a given detail level.

    Args:
        topic: Topic name (e.g., "tokenization", "attention")
        level: Detail level ("short", "medium", "detailed", "why")

    Returns:
        Explanation text

    Raises:
        KeyError: If topic not found
        ValueError: If level not valid
    """
    if topic not in EXPLANATIONS:
        available = ", ".join(EXPLANATIONS.keys())
        raise KeyError(f"Topic '{topic}' not found. Available: {available}")

    explanation = EXPLANATIONS[topic]

    if level == "short":
        return explanation.short
    elif level == "medium":
        return explanation.medium
    elif level == "detailed":
        return explanation.detailed
    elif level == "why":
        return explanation.why
    else:
        raise ValueError(f"Invalid level '{level}'. Use: short, medium, detailed, why")


def get_all_topics() -> List[str]:
    """Get list of all available explanation topics."""
    return list(EXPLANATIONS.keys())


# Quick quiz questions for tutorial mode
QUIZ_QUESTIONS = {
    "tokenization": {
        "question": "Why do we need tokens?",
        "options": [
            "A) Computers can only process numbers",
            "B) It's faster than processing characters",
            "C) It reduces vocabulary size",
            "D) All of the above",
        ],
        "answer": "D",
        "explanation": "All these reasons apply! Neural networks need numerical input, "
        "tokens are more efficient than characters, and a fixed vocabulary size "
        "allows the model to handle any text.",
    },
    "attention": {
        "question": "Why is the attention mask 'causal' (triangular)?",
        "options": [
            "A) To save memory",
            "B) So tokens can only see past tokens, not future",
            "C) To make computation faster",
            "D) Because GPUs prefer triangular matrices",
        ],
        "answer": "B",
        "explanation": "Language models predict the next token, so they should only "
        "see past context. Looking at future tokens would be 'cheating'!",
    },
    "kv_cache": {
        "question": "What does the KV cache store?",
        "options": [
            "A) Model weights",
            "B) Token embeddings",
            "C) Key and Value vectors from previous tokens",
            "D) Attention scores",
        ],
        "answer": "C",
        "explanation": "The KV cache stores the Key and Value projections from all "
        "previous tokens. This avoids recomputing them at every generation step.",
    },
    "prefill_decode": {
        "question": "Why is decode slower than prefill (per token)?",
        "options": [
            "A) Prefill uses simpler math",
            "B) Decode loads the entire KV cache for each token",
            "C) Decode uses more GPU memory",
            "D) Prefill runs on CPU",
        ],
        "answer": "B",
        "explanation": "Decode must load the entire KV cache from GPU memory for each "
        "new token, making it memory-bound. Prefill processes all tokens in parallel, "
        "making better use of GPU compute.",
    },
}
