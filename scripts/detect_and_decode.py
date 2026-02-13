#!/usr/bin/env python3
"""
Full language detection and decoding pipeline for a single audio segment.

Runs all six steps of the pipeline:
  1. Audio Loading
  2. Audio Padding/Trimming
  3. Mel Spectrogram Computation
  4. Language Detection
  5. Decoding Options Configuration
  6. Single Segment Decoding

Usage:
    python scripts/detect_and_decode.py audio.wav
    python scripts/detect_and_decode.py audio.mp3 --model medium --task translate
    python scripts/detect_and_decode.py audio.flac --config config/default.yaml
    python scripts/detect_and_decode.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.preprocessing import load_audio, pad_or_trim_audio, compute_mel_spectrogram
from src.detection.language import detect_language, format_language_probs
from src.decoding.decoder import (
    DecodingConfig,
    configure_decoding,
    decode_segment,
    format_decoding_result,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the configuration values.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "audio",
        type=str,
        help="Path to the audio file (any format supported by ffmpeg)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Whisper model name: tiny, base, small, medium, large-v2, large-v3, turbo",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cpu, cuda, cuda:0 (default: auto-detect)",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["transcribe", "translate"],
        default=None,
        help="Task: transcribe (X→X) or translate (X→English)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g., en, fr, zh). Omit for auto-detection",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (0.0 = greedy)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Beam search width (mutually exclusive with --best-of)",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=None,
        help="N-best sampling candidates (requires temperature > 0)",
    )
    parser.add_argument(
        "--without-timestamps",
        action="store_true",
        default=None,
        help="Disable timestamp token generation",
    )
    parser.add_argument(
        "--skip-language-detection",
        action="store_true",
        help="Skip the language detection step",
    )
    parser.add_argument(
        "--top-k-languages",
        type=int,
        default=5,
        help="Number of top languages to display (default: 5)",
    )
    args = parser.parse_args()

    # Load config file
    config = {}
    config_path = args.config or str(
        Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    )
    if Path(config_path).exists():
        config = load_config(config_path)
        logger.info("Loaded configuration from: %s", config_path)

    # Resolve model settings (CLI overrides config file)
    model_config = config.get("model", {})
    model_name = args.model or model_config.get("name", "base")
    device = args.device or model_config.get("device")

    # Resolve decoding settings
    decoding_config_dict = config.get("decoding", {})
    decoding_cfg = DecodingConfig(
        task=args.task or decoding_config_dict.get("task", "transcribe"),
        language=args.language or decoding_config_dict.get("language"),
        temperature=(
            args.temperature
            if args.temperature is not None
            else decoding_config_dict.get("temperature", 0.0)
        ),
        beam_size=args.beam_size or decoding_config_dict.get("beam_size"),
        best_of=args.best_of or decoding_config_dict.get("best_of"),
        patience=decoding_config_dict.get("patience"),
        length_penalty=decoding_config_dict.get("length_penalty"),
        prompt=decoding_config_dict.get("prompt"),
        prefix=decoding_config_dict.get("prefix"),
        suppress_tokens=decoding_config_dict.get("suppress_tokens", "-1"),
        suppress_blank=decoding_config_dict.get("suppress_blank", True),
        without_timestamps=(
            args.without_timestamps
            if args.without_timestamps is not None
            else decoding_config_dict.get("without_timestamps", False)
        ),
        max_initial_timestamp=decoding_config_dict.get("max_initial_timestamp", 1.0),
        fp16=decoding_config_dict.get("fp16", True),
    )

    output_config = config.get("output", {})
    top_k = args.top_k_languages or output_config.get("top_k_languages", 5)
    skip_detection = args.skip_language_detection

    # Validate audio file
    audio_path = Path(args.audio)
    if not audio_path.exists():
        logger.error("Audio file not found: %s", audio_path)
        sys.exit(1)

    # ── Step 0: Load Model ─────────────────────────────────────────────
    logger.info("Loading Whisper model: %s", model_name)
    import whisper
    model = whisper.load_model(model_name, device=device)
    logger.info("Model loaded on device: %s", model.device)

    # Determine n_mels based on model
    n_mels = 128 if model_name in ("large-v3", "turbo", "large-v3-turbo") else 80

    # ── Step 1: Audio Loading ──────────────────────────────────────────
    logger.info("Step 1/6: Loading audio")
    audio = load_audio(str(audio_path))

    # ── Step 2: Padding/Trimming ───────────────────────────────────────
    logger.info("Step 2/6: Padding/trimming audio to 30 seconds")
    audio = pad_or_trim_audio(audio)

    # ── Step 3: Mel Spectrogram ────────────────────────────────────────
    logger.info("Step 3/6: Computing mel spectrogram")
    mel = compute_mel_spectrogram(audio, n_mels=n_mels, device=model.device)

    # ── Step 4: Language Detection ─────────────────────────────────────
    if not skip_detection:
        logger.info("Step 4/6: Detecting language")
        detected_lang, lang_probs = detect_language(model, mel)
        print(f"\nDetected language: {detected_lang}")
        print(f"Top {top_k} languages:")
        print(format_language_probs(lang_probs, top_k=top_k))
        print()

        # Use detected language if not explicitly set
        if decoding_cfg.language is None:
            decoding_cfg = DecodingConfig(
                **{
                    **decoding_cfg.__dict__,
                    "language": detected_lang,
                }
            )
    else:
        logger.info("Step 4/6: Skipping language detection (--skip-language-detection)")

    # ── Step 5: Decoding Options ───────────────────────────────────────
    logger.info("Step 5/6: Configuring decoding options")
    options = configure_decoding(decoding_cfg)

    # ── Step 6: Single Segment Decoding ────────────────────────────────
    logger.info("Step 6/6: Decoding audio segment")
    result = decode_segment(model, mel, options)

    # ── Output ─────────────────────────────────────────────────────────
    print()
    print(format_decoding_result(result))


if __name__ == "__main__":
    main()
