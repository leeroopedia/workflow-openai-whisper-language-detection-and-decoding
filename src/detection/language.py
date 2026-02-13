"""
Language detection using Whisper's audio encoder.

Performs language identification by passing the mel spectrogram through the
encoder, then running a single decoder step with the start-of-transcript token
to obtain probability scores over all supported language tokens.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor
from whisper import Whisper
from whisper.decoding import detect_language as _whisper_detect_language

logger = logging.getLogger(__name__)


def detect_language(
    model: Whisper,
    mel: Tensor,
) -> Tuple[str, Dict[str, float]]:
    """Detect the spoken language in an audio segment.

    Runs the mel spectrogram through the encoder and uses a single decoder
    step to determine language probabilities. Supports 99+ languages.

    Args:
        model: Loaded Whisper model instance.
        mel: Mel spectrogram tensor of shape (n_mels, 3000).

    Returns:
        Tuple of (detected_language_code, language_probabilities_dict).
        The language code is a two-letter ISO code (e.g., "en", "fr", "zh").
        The probabilities dict maps language codes to their detection scores.
    """
    mel_on_device = mel.to(model.device)

    # detect_language expects the mel to match model dtype for encoded features
    _, language_probs = _whisper_detect_language(model, mel_on_device)

    detected_language = max(language_probs, key=language_probs.get)
    confidence = language_probs[detected_language]

    logger.info(
        "Detected language: %s (confidence: %.4f)", detected_language, confidence
    )

    return detected_language, language_probs


def format_language_probs(
    language_probs: Dict[str, float],
    top_k: int = 5,
) -> str:
    """Format language probabilities as a human-readable string.

    Args:
        language_probs: Dictionary mapping language codes to probabilities.
        top_k: Number of top languages to include.

    Returns:
        Formatted string showing the top-k language detections with scores.
    """
    sorted_langs = sorted(
        language_probs.items(), key=lambda x: x[1], reverse=True
    )[:top_k]

    lines = []
    for i, (lang, prob) in enumerate(sorted_langs, 1):
        bar_length = int(prob * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        lines.append(f"  {i}. {lang:>4s}  {bar} {prob:.4f}")

    return "\n".join(lines)
