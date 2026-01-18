"""Interactive Tutorial mode - Step-by-step guided learning experience.

Provides an interactive tutorial that walks users through LLM inference
with pauses, explanations, and quizzes.
"""

from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
import sys

from nano_vllm.educational.visualizers import (
    model_architecture_diagram,
    attention_mechanism_diagram,
    kv_cache_diagram,
    paged_attention_diagram,
    box_text,
)
from nano_vllm.educational.explanations import (
    get_explanation,
    QUIZ_QUESTIONS,
    get_all_topics,
)


@dataclass
class TutorialChapter:
    """A chapter in the tutorial."""

    title: str
    content: str
    diagram: Optional[str] = None
    quiz: Optional[Dict[str, Any]] = None
    on_enter: Optional[Callable] = None  # Called when entering chapter


@dataclass
class TutorialState:
    """State of the tutorial progress."""

    current_chapter: int = 0
    total_chapters: int = 0
    quiz_correct: int = 0
    quiz_total: int = 0
    completed: bool = False


class InteractiveTutorial:
    """Interactive step-by-step tutorial for learning LLM inference.

    The tutorial walks users through each phase of inference with:
    - Clear explanations
    - ASCII diagrams
    - Interactive quizzes
    - Press Enter to continue navigation

    Usage:
        tutorial = InteractiveTutorial()
        tutorial.run()  # Runs the full tutorial interactively

    Or programmatically:
        tutorial = InteractiveTutorial()
        for chapter in tutorial.chapters:
            tutorial.show_chapter(chapter)
            # ... custom logic ...
    """

    def __init__(self, prompt: str = "The capital of France is"):
        """Initialize the tutorial.

        Args:
            prompt: Example prompt to use throughout the tutorial
        """
        self.prompt = prompt
        self.state = TutorialState()
        self.chapters = self._build_chapters()
        self.state.total_chapters = len(self.chapters)

    def _build_chapters(self) -> List[TutorialChapter]:
        """Build all tutorial chapters."""
        return [
            # Introduction
            TutorialChapter(
                title="Welcome to the LLM Inference Tutorial",
                content=f"""This interactive tutorial will walk you through exactly what happens
when a Large Language Model (LLM) generates text. We'll use this example:

Prompt: "{self.prompt}"

By the end, you'll understand:
• How text is converted to numbers (tokenization)
• How the model "reads" your prompt (prefill)
• How tokens are generated one by one (decode)
• Why KV caching matters for speed
• How attention helps the model understand context

Let's begin!""",
            ),

            # Model Architecture Overview
            TutorialChapter(
                title="Model Architecture Overview",
                content="""Before we dive into inference, let's look at the overall architecture
of a transformer-based LLM like LLaMA.

The model is a stack of "decoder layers", each containing:
1. Self-Attention: Lets tokens communicate with each other
2. Feed-Forward Network (FFN): Processes each token independently

The key insight: information flows bottom-to-top through layers,
with each layer refining the representation.""",
                diagram=model_architecture_diagram(),
            ),

            # Tokenization
            TutorialChapter(
                title="Chapter 1: Tokenization",
                content=f"""The first step is converting your text into numbers.

LLMs don't read text directly - they process sequences of integers called
"token IDs". Each token might be a word, part of a word, or punctuation.

Your prompt:
  "{self.prompt}"

Gets tokenized into something like:
  [The] [capital] [of] [France] [is] → [450, 7483, 310, 3444, 338]

The model has a vocabulary of ~32,000 tokens. Each unique token has a
unique ID, which is learned during training.""",
                quiz=QUIZ_QUESTIONS.get("tokenization"),
            ),

            # Embedding
            TutorialChapter(
                title="Chapter 2: Embedding Lookup",
                content="""Now each token ID needs to become a vector the model can process.

The embedding layer is a giant lookup table:
• Shape: [32000 tokens, 4096 dimensions]
• Token ID 450 ("The") → Row 450 → a 4096-dimensional vector

These embeddings are LEARNED during training:
• Semantically similar words have similar vectors
• Classic example: king - man + woman ≈ queen

After embedding:
  5 token IDs → [5, 4096] tensor (5 vectors, each 4096 dimensions)""",
            ),

            # Attention Mechanism
            TutorialChapter(
                title="Chapter 3: Self-Attention",
                content="""Self-attention is the core mechanism that lets tokens "talk" to each other.

For each token, we compute:
• Query (Q): "What am I looking for?"
• Key (K): "What do I contain?"
• Value (V): "What information can I share?"

Attention scores = Q @ K^T (how much each token attends to others)
Output = softmax(scores) @ V (weighted sum of values)

The CAUSAL mask ensures tokens can only see the past, not the future.
This is crucial for language modeling - we predict the NEXT token.""",
                diagram=attention_mechanism_diagram(),
                quiz=QUIZ_QUESTIONS.get("attention"),
            ),

            # Prefill Phase
            TutorialChapter(
                title="Chapter 4: Prefill Phase",
                content=f"""Now let's see how the model "reads" your prompt.

Prefill processes ALL prompt tokens at once (in parallel):
  [{self.prompt}] → Forward pass → KV cache populated

Why parallel?
• GPUs excel at parallel computation
• Processing 5 tokens together is almost as fast as 1 token
• This is why prompts are "read" quickly

After prefill:
• The KV cache contains Key and Value vectors for all prompt tokens
• We get logits for the last position → sample first generated token""",
            ),

            # KV Cache
            TutorialChapter(
                title="Chapter 5: KV Cache",
                content="""The KV Cache is crucial for fast generation.

WITHOUT cache (naive approach):
  Step 1: Process [The]               → compute K,V for 1 token
  Step 2: Process [The, capital]      → compute K,V for 2 tokens
  Step 3: Process [The, capital, of]  → compute K,V for 3 tokens
  ...
  Total: O(n²) computations!

WITH cache:
  Prefill: Compute K,V for all prompt tokens, store in cache
  Decode:  Only compute K,V for the NEW token, append to cache
  Total: O(n) computations!

The tradeoff: We use memory to store the cache, but save massive compute.""",
                diagram=kv_cache_diagram(),
                quiz=QUIZ_QUESTIONS.get("kv_cache"),
            ),

            # Decode Phase
            TutorialChapter(
                title="Chapter 6: Decode Phase",
                content="""Now we generate tokens one at a time.

Each decode step:
1. Input: Just the last generated token (seq_len=1)
2. Compute Q, K, V for this single token
3. Append K, V to the cache
4. Attend to ALL cached K, V (the entire history)
5. Pass through FFN
6. Compute logits → sample next token

Why one at a time?
• Token N+1 depends on token N
• There's no way to know what comes next without generating it first
• This sequential dependency is why generation is slower than prefill""",
                quiz=QUIZ_QUESTIONS.get("prefill_decode"),
            ),

            # Sampling
            TutorialChapter(
                title="Chapter 7: Sampling",
                content="""The model outputs "logits" - raw scores for each possible next token.

Converting to probabilities:
  logits = [5.2, 2.1, 1.8, 0.3, ...]  (32000 values)
  probs  = softmax(logits) = [87%, 4%, 2%, 1%, ...]

Sampling strategies:

GREEDY: Always pick the highest probability token
  → Deterministic, good for factual tasks

TOP-K: Sample randomly from the top K tokens
  → More diverse outputs

TEMPERATURE: Scale logits before softmax
  → Low temp = more confident, High temp = more random

For our example:
  "The capital of France is ___"
  → Top predictions: Paris (87%), the (4%), a (2%), ...
  → Greedy picks: "Paris" """,
            ),

            # PagedAttention (Optional Advanced)
            TutorialChapter(
                title="Chapter 8: PagedAttention (Advanced)",
                content="""PagedAttention is vLLM's innovation for efficient memory management.

Problem: Sequences have variable lengths
  Seq A: 10 tokens, Seq B: 100 tokens, Seq C: 50 tokens
  Traditional: Pre-allocate max_length for each → massive waste!

Solution: Page-based allocation (like OS virtual memory)
  • Divide GPU memory into fixed-size blocks
  • Allocate blocks on-demand as sequences grow
  • Block table maps logical → physical blocks

Benefits:
  • No wasted memory
  • Support more concurrent sequences
  • Share blocks for common prefixes (system prompts!)""",
                diagram=paged_attention_diagram(),
            ),

            # Putting It All Together
            TutorialChapter(
                title="Putting It All Together",
                content=f"""Let's trace through the full inference for our example:

1. TOKENIZE: "{self.prompt}" → [450, 7483, 310, 3444, 338]

2. EMBED: Look up 5 vectors → [5, 4096] tensor

3. PREFILL: Process all 5 tokens through 32 layers
   • Each layer: Attention → FFN
   • KV cache populated with 5 entries per layer

4. DECODE STEP 1:
   • Logits for position 5 → "Paris" (87%)
   • Sample "Paris", add to sequence

5. DECODE STEP 2:
   • Input: "Paris" (using cached K,V for context)
   • Logits → "." (72%)
   • Sample ".", add to sequence

6. Continue until max_tokens or EOS token...

Final output: "The capital of France is Paris."

Congratulations! You now understand LLM inference! 🎉""",
            ),

            # Summary and Next Steps
            TutorialChapter(
                title="Summary and Next Steps",
                content="""Key Takeaways:

1. TOKENIZATION: Text → numbers via learned vocabulary
2. EMBEDDING: Token IDs → dense vectors
3. ATTENTION: Tokens communicate via Q, K, V
4. KV CACHE: Trade memory for O(n) instead of O(n²) compute
5. PREFILL: Process prompt in parallel (fast)
6. DECODE: Generate tokens one by one (sequential)
7. SAMPLING: Convert logits → probabilities → token

Next Steps:
• Run inference with --narrate to see it live
• Use --xray for tensor-level details
• Explore the source code in nano_vllm/

Thank you for completing the tutorial!""",
            ),
        ]

    def _print(self, text: str, end: str = "\n"):
        """Print text to stdout."""
        print(text, end=end, flush=True)

    def _wait_for_enter(self, prompt: str = "[Press Enter to continue...]"):
        """Wait for user to press Enter."""
        try:
            input(f"\n{prompt}")
        except EOFError:
            pass

    def _ask_quiz(self, quiz: Dict[str, Any]) -> bool:
        """Ask a quiz question and check the answer.

        Args:
            quiz: Quiz question dict with question, options, answer, explanation

        Returns:
            True if answered correctly
        """
        self._print("\n🧠 POP QUIZ:")
        self._print(f"  {quiz['question']}")
        for option in quiz['options']:
            self._print(f"    {option}")

        self._print("")
        try:
            answer = input("Your answer (A/B/C/D): ").strip().upper()
        except EOFError:
            answer = ""

        correct = answer == quiz['answer']

        if correct:
            self._print("\n✅ Correct!")
        else:
            self._print(f"\n❌ Not quite. The answer is {quiz['answer']}.")

        self._print(f"\n📝 {quiz['explanation']}")

        self.state.quiz_total += 1
        if correct:
            self.state.quiz_correct += 1

        return correct

    def show_chapter(self, chapter: TutorialChapter) -> bool:
        """Show a single chapter.

        Args:
            chapter: The chapter to display

        Returns:
            True to continue, False to exit
        """
        # Clear some space
        self._print("\n" + "═" * 65)
        self._print(f"  🎓 {chapter.title}")
        self._print("═" * 65)

        # Content
        self._print("")
        for line in chapter.content.split("\n"):
            self._print(line)

        # Diagram
        if chapter.diagram:
            self._print("")
            self._print(chapter.diagram)

        # Quiz
        if chapter.quiz:
            self._wait_for_enter("[Press Enter for quiz...]")
            self._ask_quiz(chapter.quiz)

        return True

    def run(self):
        """Run the full interactive tutorial."""
        self._print("\n" + "═" * 65)
        self._print("  🎓 NANO-VLLM INTERACTIVE TUTORIAL")
        self._print("  Understanding LLM Inference from the Inside Out")
        self._print("═" * 65)

        self._print(f"\nThis tutorial has {self.state.total_chapters} chapters.")
        self._print("Navigate with Enter, or type 'q' to quit.\n")

        self._wait_for_enter("[Press Enter to begin...]")

        for i, chapter in enumerate(self.chapters):
            self.state.current_chapter = i

            # Show progress
            progress = f"Chapter {i + 1}/{self.state.total_chapters}"
            self._print(f"\n[{progress}]")

            self.show_chapter(chapter)

            if i < len(self.chapters) - 1:
                self._print("")
                try:
                    response = input("[Press Enter for next chapter, 'q' to quit] ")
                    if response.lower() == 'q':
                        break
                except EOFError:
                    break

        # Completion summary
        self.state.completed = True
        self._print("\n" + "═" * 65)
        self._print("  🎓 TUTORIAL COMPLETE!")
        self._print("═" * 65)

        if self.state.quiz_total > 0:
            pct = self.state.quiz_correct / self.state.quiz_total * 100
            self._print(f"\n📊 Quiz Score: {self.state.quiz_correct}/{self.state.quiz_total} ({pct:.0f}%)")

        self._print("\nTry these commands next:")
        self._print("  python -m nano_vllm.cli --prompt \"Hello\" --narrate")
        self._print("  python -m nano_vllm.cli --prompt \"Hello\" --xray")
        self._print("  python -m nano_vllm.cli --prompt \"Hello\" --dashboard")
        self._print("")

    def run_chapter(self, chapter_idx: int):
        """Run a specific chapter by index.

        Args:
            chapter_idx: 0-indexed chapter number
        """
        if 0 <= chapter_idx < len(self.chapters):
            self.show_chapter(self.chapters[chapter_idx])
        else:
            self._print(f"Chapter {chapter_idx} not found. Available: 0-{len(self.chapters) - 1}")

    def list_chapters(self):
        """Print a list of all chapters."""
        self._print("\n📚 Tutorial Chapters:")
        for i, chapter in enumerate(self.chapters):
            self._print(f"  {i + 1}. {chapter.title}")
        self._print("")

    def show_topic(self, topic: str, level: str = "detailed"):
        """Show explanation for a specific topic.

        Args:
            topic: Topic name (e.g., "attention", "kv_cache")
            level: Detail level (short, medium, detailed, why)
        """
        try:
            explanation = get_explanation(topic, level)
            self._print(f"\n📖 {topic.upper()}:")
            self._print("-" * 40)
            self._print(explanation)
            self._print("")
        except KeyError as e:
            self._print(f"Topic not found: {e}")
            self._print(f"Available topics: {', '.join(get_all_topics())}")


def run_tutorial():
    """Entry point for running the tutorial from command line."""
    tutorial = InteractiveTutorial()
    tutorial.run()


if __name__ == "__main__":
    run_tutorial()
