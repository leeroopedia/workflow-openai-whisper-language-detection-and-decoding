"""
Decoding options configuration and single-segment decoding.

Handles the final two steps of the pipeline:
5. Decoding Options Configuration - Set up the DecodingOptions dataclass
6. Single Segment Decoding - Run the decoder to produce text output
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
from torch import Tensor
from whisper import Whisper, DecodingOptions, DecodingResult, decode

logger = logging.getLogger(__name__)


@dataclass
class DecodingConfig:
    """Configuration for the decoding step.

    Wraps the parameters that control Whisper's decoding behavior into
    a plain dataclass that can be loaded from YAML config files.

    Attributes:
        task: "transcribe" for same-language output, "translate" for X→English.
        language: ISO language code, or None for auto-detection.
        temperature: Sampling temperature. 0.0 = greedy decoding.
        beam_size: Beam search width. Mutually exclusive with best_of.
        best_of: Number of sampling candidates. Requires temperature > 0.
        patience: Beam search patience factor.
        length_penalty: Length penalty alpha for ranking (0-1).
        prompt: Previous context as string or token list.
        prefix: Current context prefix as string or token list.
        suppress_tokens: Token IDs to suppress, or "-1" for defaults.
        suppress_blank: Whether to suppress blank outputs.
        without_timestamps: Disable timestamp tokens.
        max_initial_timestamp: Maximum initial timestamp in seconds.
        fp16: Use half precision for inference.
    """
    task: str = "transcribe"
    language: Optional[str] = None
    temperature: float = 0.0
    beam_size: Optional[int] = None
    best_of: Optional[int] = None
    patience: Optional[float] = None
    length_penalty: Optional[float] = None
    prompt: Optional[Union[str, List[int]]] = None
    prefix: Optional[Union[str, List[int]]] = None
    suppress_tokens: Optional[Union[str, List[int]]] = "-1"
    suppress_blank: bool = True
    without_timestamps: bool = False
    max_initial_timestamp: Optional[float] = 1.0
    fp16: bool = True


def configure_decoding(config: DecodingConfig) -> DecodingOptions:
    """Build a Whisper DecodingOptions instance from a DecodingConfig.

    Converts the pipeline's configuration dataclass into the frozen
    DecodingOptions dataclass that Whisper's decode() function expects.

    Args:
        config: A DecodingConfig with the desired decoding parameters.

    Returns:
        A frozen DecodingOptions instance ready for whisper.decode().
    """
    options = DecodingOptions(
        task=config.task,
        language=config.language,
        temperature=config.temperature,
        beam_size=config.beam_size,
        best_of=config.best_of,
        patience=config.patience,
        length_penalty=config.length_penalty,
        prompt=config.prompt,
        prefix=config.prefix,
        suppress_tokens=config.suppress_tokens,
        suppress_blank=config.suppress_blank,
        without_timestamps=config.without_timestamps,
        max_initial_timestamp=config.max_initial_timestamp,
        fp16=config.fp16,
    )

    logger.info(
        "Configured decoding: task=%s, language=%s, temperature=%.1f, "
        "beam_size=%s, fp16=%s",
        options.task,
        options.language or "auto",
        options.temperature,
        options.beam_size,
        options.fp16,
    )

    return options


def decode_segment(
    model: Whisper,
    mel: Tensor,
    options: DecodingOptions,
) -> DecodingResult:
    """Decode a single 30-second audio segment.

    Runs the full decoding pipeline: encodes audio features, constructs
    initial token sequence, runs autoregressive generation with logit
    filtering, and returns the decoded text with quality metrics.

    Args:
        model: Loaded Whisper model instance.
        mel: Mel spectrogram tensor of shape (n_mels, 3000).
        options: Configured DecodingOptions instance.

    Returns:
        DecodingResult containing:
            - text: Decoded transcript text
            - language: Detected/specified language code
            - tokens: List of generated token IDs
            - avg_logprob: Average log probability of the tokens
            - no_speech_prob: Probability that the segment contains no speech
            - compression_ratio: Text compression ratio (quality indicator)
            - temperature: Sampling temperature used
    """
    logger.info("Decoding audio segment...")

    mel_on_device = mel.to(model.device)
    result = decode(model, mel_on_device, options)

    logger.info("Decoded text: %s", result.text[:100] + ("..." if len(result.text) > 100 else ""))
    logger.info(
        "Metrics: avg_logprob=%.4f, no_speech_prob=%.4f, compression_ratio=%.2f",
        result.avg_logprob,
        result.no_speech_prob,
        result.compression_ratio,
    )

    return result


def format_decoding_result(result: DecodingResult) -> str:
    """Format a DecodingResult as a human-readable summary.

    Args:
        result: The DecodingResult from decode_segment().

    Returns:
        Multi-line formatted string with the transcription and metadata.
    """
    lines = [
        "=" * 60,
        "DECODING RESULT",
        "=" * 60,
        f"  Language:          {result.language}",
        f"  Text:              {result.text}",
        "-" * 60,
        f"  Avg Log Prob:      {result.avg_logprob:.4f}",
        f"  No Speech Prob:    {result.no_speech_prob:.4f}",
        f"  Compression Ratio: {result.compression_ratio:.2f}",
        f"  Temperature:       {result.temperature:.1f}",
        f"  Token Count:       {len(result.tokens)}",
        "=" * 60,
    ]
    return "\n".join(lines)
