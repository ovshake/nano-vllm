"""Dashboard mode - Rich terminal UI for live inference visualization.

Provides a real-time dashboard showing inference progress, memory usage,
attention patterns, and generated tokens using the `rich` library.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
import time

# Try to import rich, provide fallback if not available
try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import Progress, BarColumn, TextColumn, SpinnerColumn
    from rich.table import Table
    from rich.text import Text
    from rich.layout import Layout
    from rich.columns import Columns

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    # Dummy classes for when rich is not available
    Console = None
    Live = None
    Panel = None
    Progress = None
    Table = None
    Text = None
    Layout = None
    Columns = None
    Group = None


@dataclass
class DashboardState:
    """Current state of the dashboard."""

    # Model info
    model_name: str = ""
    device: str = ""
    dtype: str = ""
    num_layers: int = 0
    hidden_size: int = 0
    vocab_size: int = 0

    # Progress
    phase: str = "idle"  # "loading", "prefill", "decode", "complete"
    current_layer: int = 0
    total_layers: int = 0
    prefill_tokens: int = 0
    total_prefill_tokens: int = 0
    decode_step: int = 0
    max_decode_steps: int = 0

    # Memory
    kv_cache_mb: float = 0.0
    kv_cache_max_mb: float = 0.0
    used_blocks: int = 0
    total_blocks: int = 0

    # Throughput
    prefill_tokens_per_sec: float = 0.0
    decode_tokens_per_sec: float = 0.0
    total_tokens_per_sec: float = 0.0

    # Tokens
    prompt_tokens: List[str] = field(default_factory=list)
    generated_tokens: List[str] = field(default_factory=list)
    top_predictions: List[Tuple[str, float]] = field(default_factory=list)

    # Attention (optional visualization)
    attention_weights: Optional[List[List[float]]] = None
    attention_tokens: Optional[List[str]] = None


class InferenceDashboard:
    """Real-time rich terminal dashboard for inference visualization.

    Displays a live-updating dashboard showing:
    - Model configuration
    - Phase progress (prefill/decode)
    - Layer-by-layer progress
    - Memory usage
    - Throughput metrics
    - Attention heatmaps (optional)
    - Token generation

    Usage:
        dashboard = InferenceDashboard()
        dashboard.start()
        # ... during inference ...
        dashboard.update_progress(phase="prefill", current_layer=5)
        dashboard.update_tokens(generated=["The", "capital"])
        # ...
        dashboard.stop()

    Note: Requires the `rich` library. If not available, falls back to
    simple print statements.
    """

    def __init__(self, refresh_rate: int = 4):
        """Initialize the dashboard.

        Args:
            refresh_rate: Refreshes per second for live display
        """
        self.refresh_rate = refresh_rate
        self.state = DashboardState()
        self._live: Optional[Live] = None
        self._console: Optional[Console] = None
        self._start_time: float = 0.0
        self._prefill_start_time: float = 0.0
        self._decode_start_time: float = 0.0

        if RICH_AVAILABLE:
            self._console = Console()
        else:
            print("Warning: 'rich' library not installed. Dashboard mode will use simple output.")
            print("Install with: pip install rich")

    def _is_rich_available(self) -> bool:
        """Check if rich library is available."""
        return RICH_AVAILABLE and self._console is not None

    # =========================================================================
    # LIFECYCLE
    # =========================================================================

    def start(self):
        """Start the live dashboard display."""
        self._start_time = time.time()

        if self._is_rich_available():
            self._live = Live(
                self._render(),
                console=self._console,
                refresh_per_second=self.refresh_rate,
                screen=False,
            )
            self._live.start()
        else:
            print("\n" + "=" * 60)
            print("  nano-vllm Inference Dashboard (Simple Mode)")
            print("=" * 60)

    def stop(self):
        """Stop the live dashboard display."""
        if self._live:
            self._live.stop()
            self._live = None

    def update(self):
        """Force a dashboard refresh."""
        if self._live:
            self._live.update(self._render())

    # =========================================================================
    # STATE UPDATES
    # =========================================================================

    def set_model_info(
        self,
        model_name: str,
        device: str,
        dtype: str,
        num_layers: int,
        hidden_size: int,
        vocab_size: int,
        num_blocks: int = 0,
        kv_cache_max_mb: float = 0.0,
    ):
        """Set model information.

        Args:
            model_name: Model name/path
            device: Device (cuda/cpu)
            dtype: Data type
            num_layers: Number of layers
            hidden_size: Hidden dimension
            vocab_size: Vocabulary size
            num_blocks: Total KV cache blocks
            kv_cache_max_mb: Maximum KV cache memory
        """
        self.state.model_name = model_name
        self.state.device = device
        self.state.dtype = dtype
        self.state.num_layers = num_layers
        self.state.total_layers = num_layers
        self.state.hidden_size = hidden_size
        self.state.vocab_size = vocab_size
        self.state.total_blocks = num_blocks
        self.state.kv_cache_max_mb = kv_cache_max_mb
        self.update()

    def set_phase(self, phase: str):
        """Set current inference phase.

        Args:
            phase: Phase name ("loading", "prefill", "decode", "complete")
        """
        self.state.phase = phase

        if phase == "prefill":
            self._prefill_start_time = time.time()
        elif phase == "decode":
            self._decode_start_time = time.time()

        self.update()

    def update_progress(
        self,
        current_layer: Optional[int] = None,
        prefill_tokens: Optional[int] = None,
        total_prefill_tokens: Optional[int] = None,
        decode_step: Optional[int] = None,
        max_decode_steps: Optional[int] = None,
    ):
        """Update progress indicators.

        Args:
            current_layer: Current layer being processed
            prefill_tokens: Prefilled tokens so far
            total_prefill_tokens: Total tokens to prefill
            decode_step: Current decode step
            max_decode_steps: Maximum decode steps
        """
        if current_layer is not None:
            self.state.current_layer = current_layer
        if prefill_tokens is not None:
            self.state.prefill_tokens = prefill_tokens
        if total_prefill_tokens is not None:
            self.state.total_prefill_tokens = total_prefill_tokens
        if decode_step is not None:
            self.state.decode_step = decode_step
        if max_decode_steps is not None:
            self.state.max_decode_steps = max_decode_steps

        # Calculate throughput
        self._update_throughput()
        self.update()

    def update_memory(
        self,
        kv_cache_mb: Optional[float] = None,
        used_blocks: Optional[int] = None,
    ):
        """Update memory statistics.

        Args:
            kv_cache_mb: Current KV cache memory usage
            used_blocks: Number of used blocks
        """
        if kv_cache_mb is not None:
            self.state.kv_cache_mb = kv_cache_mb
        if used_blocks is not None:
            self.state.used_blocks = used_blocks
        self.update()

    def update_tokens(
        self,
        prompt_tokens: Optional[List[str]] = None,
        generated_tokens: Optional[List[str]] = None,
        top_predictions: Optional[List[Tuple[str, float]]] = None,
    ):
        """Update token information.

        Args:
            prompt_tokens: Prompt token strings
            generated_tokens: Generated token strings
            top_predictions: Top predictions with probabilities
        """
        if prompt_tokens is not None:
            self.state.prompt_tokens = prompt_tokens
        if generated_tokens is not None:
            self.state.generated_tokens = generated_tokens
        if top_predictions is not None:
            self.state.top_predictions = top_predictions
        self.update()

    def update_attention(
        self,
        weights: List[List[float]],
        tokens: List[str],
    ):
        """Update attention visualization.

        Args:
            weights: Attention weights [query_len, key_len]
            tokens: Token strings for labels
        """
        self.state.attention_weights = weights
        self.state.attention_tokens = tokens
        self.update()

    def _update_throughput(self):
        """Calculate throughput metrics."""
        current_time = time.time()

        # Prefill throughput
        if self._prefill_start_time > 0 and self.state.prefill_tokens > 0:
            elapsed = current_time - self._prefill_start_time
            if elapsed > 0:
                self.state.prefill_tokens_per_sec = self.state.prefill_tokens / elapsed

        # Decode throughput
        if self._decode_start_time > 0 and self.state.decode_step > 0:
            elapsed = current_time - self._decode_start_time
            if elapsed > 0:
                self.state.decode_tokens_per_sec = self.state.decode_step / elapsed

        # Total throughput
        if self._start_time > 0:
            total_tokens = self.state.prefill_tokens + self.state.decode_step
            elapsed = current_time - self._start_time
            if elapsed > 0:
                self.state.total_tokens_per_sec = total_tokens / elapsed

    # =========================================================================
    # RENDERING (Rich library)
    # =========================================================================

    def _render(self) -> Panel:
        """Render the complete dashboard."""
        if not self._is_rich_available():
            return None

        # Build dashboard components
        components = []

        # Header
        components.append(self._render_header())

        # Progress section
        components.append(self._render_progress())

        # Stats row (memory + throughput)
        components.append(self._render_stats_row())

        # Tokens section
        if self.state.prompt_tokens or self.state.generated_tokens:
            components.append(self._render_tokens())

        # Predictions section
        if self.state.top_predictions:
            components.append(self._render_predictions())

        # Combine into main panel
        return Panel(
            Group(*components),
            title="[bold blue]nano-vllm Inference Dashboard[/bold blue]",
            border_style="blue",
        )

    def _render_header(self) -> Table:
        """Render model info header."""
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Key", style="dim")
        table.add_column("Value")

        # Truncate model name if too long
        model_name = self.state.model_name
        if len(model_name) > 40:
            model_name = "..." + model_name[-37:]

        table.add_row("Model:", model_name)
        table.add_row("Device:", f"{self.state.device}  Dtype: {self.state.dtype}")

        return table

    def _render_progress(self) -> Panel:
        """Render progress section."""
        table = Table(show_header=False, box=None, expand=True)
        table.add_column("Label", width=10)
        table.add_column("Bar", ratio=1)

        # Phase indicator
        phase_emoji = {
            "idle": "⏸️",
            "loading": "📥",
            "prefill": "📖",
            "decode": "✏️",
            "complete": "✅",
        }
        emoji = phase_emoji.get(self.state.phase, "")
        phase_text = Text(f"{emoji} {self.state.phase.upper()}", style="bold")

        # Prefill progress
        if self.state.total_prefill_tokens > 0:
            pct = self.state.prefill_tokens / self.state.total_prefill_tokens
            filled = int(pct * 40)
            bar = "█" * filled + "░" * (40 - filled)
            prefill_text = f"{bar} {pct * 100:.0f}%"
        else:
            prefill_text = "░" * 40 + " --"

        # Layer progress
        if self.state.total_layers > 0:
            pct = (self.state.current_layer + 1) / self.state.total_layers
            filled = int(pct * 40)
            bar = "█" * filled + "░" * (40 - filled)
            layer_text = f"{bar} {self.state.current_layer + 1}/{self.state.total_layers}"
        else:
            layer_text = "░" * 40 + " --"

        # Decode progress
        if self.state.max_decode_steps > 0:
            pct = self.state.decode_step / self.state.max_decode_steps
            filled = int(pct * 40)
            bar = "█" * filled + "░" * (40 - filled)
            decode_text = f"{bar} {self.state.decode_step}/{self.state.max_decode_steps}"
        else:
            decode_text = "░" * 40 + " --"

        table.add_row("Phase:", phase_text)
        table.add_row("Prefill:", prefill_text)
        table.add_row("Layer:", layer_text)
        table.add_row("Decode:", decode_text)

        return Panel(table, title="Progress", border_style="green")

    def _render_stats_row(self) -> Columns:
        """Render memory and throughput stats."""
        # Memory table
        mem_table = Table(show_header=False, box=None)
        mem_table.add_column("Label", width=12)
        mem_table.add_column("Value")

        mem_table.add_row("KV Cache:", f"{self.state.kv_cache_mb:.1f}MB")

        if self.state.total_blocks > 0:
            pct = self.state.used_blocks / self.state.total_blocks
            filled = int(pct * 10)
            bar = "█" * filled + "░" * (10 - filled)
            mem_table.add_row("", f"{bar} {pct * 100:.0f}%")
            mem_table.add_row("Blocks:", f"{self.state.used_blocks}/{self.state.total_blocks}")

        # Throughput table
        tput_table = Table(show_header=False, box=None)
        tput_table.add_column("Label", width=12)
        tput_table.add_column("Value")

        tput_table.add_row("Prefill:", f"{self.state.prefill_tokens_per_sec:.0f} tok/s")
        tput_table.add_row("Decode:", f"{self.state.decode_tokens_per_sec:.1f} tok/s")
        tput_table.add_row("Total:", f"{self.state.total_tokens_per_sec:.0f} tok/s")

        return Columns([
            Panel(mem_table, title="Memory", border_style="yellow"),
            Panel(tput_table, title="Throughput", border_style="cyan"),
        ])

    def _render_tokens(self) -> Panel:
        """Render generated tokens."""
        prompt = " ".join(self.state.prompt_tokens)
        generated = " ".join(self.state.generated_tokens)

        # Highlight generated tokens
        text = Text()
        text.append(prompt, style="dim")
        if generated:
            text.append(" ")
            text.append(generated, style="bold green")
        text.append("█", style="blink")

        return Panel(text, title="Generated Text", border_style="magenta")

    def _render_predictions(self) -> Panel:
        """Render top predictions."""
        table = Table(show_header=True, box=None)
        table.add_column("Token", width=12)
        table.add_column("Prob", width=8)
        table.add_column("Bar", ratio=1)

        for token, prob in self.state.top_predictions[:5]:
            bar_len = int(prob * 30)
            bar = "█" * bar_len
            table.add_row(token, f"{prob * 100:.1f}%", bar)

        return Panel(table, title="Top Predictions", border_style="blue")

    # =========================================================================
    # FALLBACK (No Rich)
    # =========================================================================

    def print_simple_status(self, message: str):
        """Print simple status message when rich is not available.

        Args:
            message: Status message to print
        """
        if not self._is_rich_available():
            print(f"  {message}")


class SilentDashboard(InferenceDashboard):
    """A no-op dashboard that doesn't display anything.

    Used when dashboard mode is disabled.
    """

    def start(self):
        pass

    def stop(self):
        pass

    def update(self):
        pass

    def set_model_info(self, *args, **kwargs):
        pass

    def set_phase(self, *args, **kwargs):
        pass

    def update_progress(self, *args, **kwargs):
        pass

    def update_memory(self, *args, **kwargs):
        pass

    def update_tokens(self, *args, **kwargs):
        pass

    def update_attention(self, *args, **kwargs):
        pass

    def print_simple_status(self, *args, **kwargs):
        pass
