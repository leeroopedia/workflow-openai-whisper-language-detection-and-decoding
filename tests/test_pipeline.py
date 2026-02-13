"""
Unit tests for the language detection and decoding pipeline.

These tests validate the pipeline components using mock objects to avoid
requiring a real Whisper model or audio files during testing.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.preprocessing import pad_or_trim_audio, compute_mel_spectrogram
from src.decoding.decoder import DecodingConfig, configure_decoding, format_decoding_result
from src.detection.language import format_language_probs


class TestAudioPreprocessing:
    """Tests for audio loading and preprocessing."""

    def test_pad_short_audio(self):
        """Short audio should be zero-padded to 480000 samples."""
        short_audio = np.zeros(160000, dtype=np.float32)  # 10 seconds
        result = pad_or_trim_audio(short_audio, length=480000)
        assert len(result) == 480000
        assert np.sum(result[160000:]) == 0.0  # padded region is zeros

    def test_trim_long_audio(self):
        """Long audio should be trimmed to 480000 samples."""
        long_audio = np.random.randn(960000).astype(np.float32)  # 60 seconds
        result = pad_or_trim_audio(long_audio, length=480000)
        assert len(result) == 480000
        np.testing.assert_array_equal(result, long_audio[:480000])

    def test_exact_length_unchanged(self):
        """Audio already at target length should be unchanged."""
        exact_audio = np.random.randn(480000).astype(np.float32)
        result = pad_or_trim_audio(exact_audio, length=480000)
        assert len(result) == 480000
        np.testing.assert_array_equal(result, exact_audio)

    def test_pad_or_trim_tensor(self):
        """Should work with PyTorch tensors."""
        tensor = torch.randn(160000)
        result = pad_or_trim_audio(tensor, length=480000)
        assert result.shape[0] == 480000

    @patch("src.audio.preprocessing.whisper")
    def test_compute_mel_spectrogram_shape(self, mock_whisper):
        """Mel spectrogram should have shape (n_mels, n_frames)."""
        mock_whisper.log_mel_spectrogram.return_value = torch.randn(80, 3000)
        audio = np.zeros(480000, dtype=np.float32)
        result = compute_mel_spectrogram(audio, n_mels=80)
        assert result.shape == (80, 3000)


class TestDecodingConfig:
    """Tests for decoding configuration."""

    def test_default_config(self):
        """Default config should have sensible defaults."""
        config = DecodingConfig()
        assert config.task == "transcribe"
        assert config.language is None
        assert config.temperature == 0.0
        assert config.fp16 is True

    def test_custom_config(self):
        """Custom config values should be preserved."""
        config = DecodingConfig(
            task="translate",
            language="fr",
            temperature=0.5,
            beam_size=5,
        )
        assert config.task == "translate"
        assert config.language == "fr"
        assert config.temperature == 0.5
        assert config.beam_size == 5

    def test_configure_decoding_returns_options(self):
        """configure_decoding should return a DecodingOptions instance."""
        from whisper import DecodingOptions

        config = DecodingConfig(task="transcribe", language="en")
        options = configure_decoding(config)
        assert isinstance(options, DecodingOptions)
        assert options.task == "transcribe"
        assert options.language == "en"


class TestLanguageDetection:
    """Tests for language detection utilities."""

    def test_format_language_probs(self):
        """format_language_probs should produce a readable string."""
        probs = {"en": 0.85, "fr": 0.10, "de": 0.03, "es": 0.01, "it": 0.005}
        result = format_language_probs(probs, top_k=3)
        assert "en" in result
        assert "fr" in result
        assert "de" in result
        # Should be sorted by probability
        lines = result.strip().split("\n")
        assert len(lines) == 3

    def test_format_language_probs_top_k(self):
        """Should respect top_k parameter."""
        probs = {f"lang{i}": 1.0 / 10 for i in range(10)}
        result = format_language_probs(probs, top_k=5)
        lines = result.strip().split("\n")
        assert len(lines) == 5


class TestDecodingResultFormatting:
    """Tests for decoding result display formatting."""

    def test_format_decoding_result(self):
        """format_decoding_result should include all key fields."""
        mock_result = MagicMock()
        mock_result.language = "en"
        mock_result.text = "Hello, world!"
        mock_result.avg_logprob = -0.25
        mock_result.no_speech_prob = 0.01
        mock_result.compression_ratio = 1.5
        mock_result.temperature = 0.0
        mock_result.tokens = [1, 2, 3, 4]

        formatted = format_decoding_result(mock_result)
        assert "en" in formatted
        assert "Hello, world!" in formatted
        assert "-0.2500" in formatted
        assert "0.0100" in formatted
        assert "1.50" in formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
