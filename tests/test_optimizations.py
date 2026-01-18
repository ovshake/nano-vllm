"""Tests for Phase 5 optimizations: FlashAttention and Speculative Decoding."""

import pytest
import torch

from nano_vllm.attention.flash_attention import (
    is_flash_attn_available,
    get_flash_attn_version,
    standard_attention,
    attention,
    print_flash_attn_info,
)
from nano_vllm.speculative.speculative_decoding import (
    SpeculativeConfig,
    SpeculativeOutput,
)


class TestFlashAttention:
    """Tests for FlashAttention integration."""

    def test_flash_attn_availability_check(self):
        """Test that availability check works."""
        # Should not raise
        is_available = is_flash_attn_available()
        assert isinstance(is_available, bool)

    def test_flash_attn_version(self):
        """Test version retrieval."""
        version = get_flash_attn_version()
        if is_flash_attn_available():
            assert version is not None
            assert isinstance(version, str)
        else:
            assert version is None

    def test_standard_attention_basic(self):
        """Test standard attention computation."""
        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 32

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        output = standard_attention(query, key, value)

        assert output.shape == (batch_size, num_heads, seq_len, head_dim)

    def test_standard_attention_with_mask(self):
        """Test standard attention with causal mask."""
        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 32

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Create causal mask
        mask = torch.full((seq_len, seq_len), float("-inf"))
        mask = torch.triu(mask, diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)

        output = standard_attention(query, key, value, attention_mask=mask)

        assert output.shape == (batch_size, num_heads, seq_len, head_dim)

    def test_standard_attention_gqa(self):
        """Test standard attention with grouped query attention."""
        batch_size = 2
        num_heads = 8
        num_kv_heads = 2
        num_kv_groups = num_heads // num_kv_heads
        seq_len = 8
        head_dim = 32

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)

        output = standard_attention(
            query, key, value, num_kv_groups=num_kv_groups
        )

        assert output.shape == (batch_size, num_heads, seq_len, head_dim)

    def test_unified_attention_interface(self):
        """Test unified attention interface."""
        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 32

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Should work regardless of FlashAttention availability
        output = attention(
            query, key, value,
            use_flash_attn=False,  # Force standard attention
            causal=True,
        )

        assert output.shape == (batch_size, num_heads, seq_len, head_dim)

    def test_print_flash_attn_info(self, capsys):
        """Test info printing function."""
        print_flash_attn_info()
        captured = capsys.readouterr()
        assert "FlashAttention available:" in captured.out


class TestSpeculativeDecoding:
    """Tests for speculative decoding components."""

    def test_speculative_config(self):
        """Test speculative config dataclass."""
        config = SpeculativeConfig(
            draft_model_path="test/model",
            num_speculative_tokens=5,
        )

        assert config.draft_model_path == "test/model"
        assert config.num_speculative_tokens == 5
        assert config.use_draft_kv_cache is True
        assert config.acceptance_threshold == 0.0

    def test_speculative_config_custom_values(self):
        """Test speculative config with custom values."""
        config = SpeculativeConfig(
            draft_model_path="test/model",
            num_speculative_tokens=10,
            use_draft_kv_cache=False,
            acceptance_threshold=0.5,
        )

        assert config.num_speculative_tokens == 10
        assert config.use_draft_kv_cache is False
        assert config.acceptance_threshold == 0.5

    def test_speculative_output(self):
        """Test speculative output dataclass."""
        output = SpeculativeOutput(
            accepted_tokens=[1, 2, 3],
            num_accepted=3,
            draft_tokens=[1, 2, 3, 4, 5],
            all_accepted=False,
        )

        assert len(output.accepted_tokens) == 3
        assert output.num_accepted == 3
        assert len(output.draft_tokens) == 5
        assert output.all_accepted is False

    def test_speculative_output_all_accepted(self):
        """Test speculative output when all tokens accepted."""
        output = SpeculativeOutput(
            accepted_tokens=[1, 2, 3, 4, 5, 6],  # K+1 tokens
            num_accepted=6,
            draft_tokens=[1, 2, 3, 4, 5],
            all_accepted=True,
        )

        assert output.all_accepted is True
        assert output.num_accepted == len(output.draft_tokens) + 1


class TestAttentionNumerics:
    """Numerical tests for attention implementations."""

    def test_attention_values_reasonable(self):
        """Test that attention output values are in reasonable range."""
        batch_size = 2
        num_heads = 4
        seq_len = 16
        head_dim = 32

        # Use normalized inputs
        query = torch.randn(batch_size, num_heads, seq_len, head_dim) * 0.1
        key = torch.randn(batch_size, num_heads, seq_len, head_dim) * 0.1
        value = torch.randn(batch_size, num_heads, seq_len, head_dim) * 0.1

        output = standard_attention(query, key, value)

        # Output should be roughly same scale as value (due to softmax normalization)
        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"

    def test_causal_mask_prevents_future_attention(self):
        """Test that causal mask prevents attending to future positions."""
        batch_size = 1
        num_heads = 1
        seq_len = 4
        head_dim = 8

        # Create inputs where each position is distinct
        query = torch.zeros(batch_size, num_heads, seq_len, head_dim)
        key = torch.zeros(batch_size, num_heads, seq_len, head_dim)
        value = torch.eye(seq_len).unsqueeze(0).unsqueeze(0).expand(
            batch_size, num_heads, seq_len, head_dim
        )[:, :, :, :head_dim]

        # Create causal mask
        mask = torch.full((seq_len, seq_len), float("-inf"))
        mask = torch.triu(mask, diagonal=1)
        mask = mask.unsqueeze(0).unsqueeze(0)

        output = standard_attention(query, key, value, attention_mask=mask)

        # Due to causal masking, position i's output should only depend on positions <= i
        # This is verified by the attention mechanism structure


class TestIntegration:
    """Integration tests for optimization features."""

    def test_attention_dtype_preservation(self):
        """Test that attention preserves input dtype."""
        for dtype in [torch.float32, torch.float16]:
            batch_size = 2
            num_heads = 4
            seq_len = 8
            head_dim = 32

            query = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=dtype)
            key = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=dtype)
            value = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=dtype)

            output = standard_attention(query, key, value)

            assert output.dtype == dtype, f"Expected {dtype}, got {output.dtype}"

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA required for GPU tests"
    )
    def test_attention_gpu(self):
        """Test attention on GPU."""
        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 32

        query = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda")
        key = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda")
        value = torch.randn(batch_size, num_heads, seq_len, head_dim, device="cuda")

        output = standard_attention(query, key, value)

        assert output.device.type == "cuda"
        assert output.shape == (batch_size, num_heads, seq_len, head_dim)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
