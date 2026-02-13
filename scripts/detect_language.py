#!/usr/bin/env python3
"""
Standalone language detection for audio files.

Runs only the language identification portion of the pipeline (Steps 1-4)
without performing full decoding. Useful when you only need to identify
the spoken language in an audio file.

Usage:
    python scripts/detect_language.py audio.wav
    python scripts/detect_language.py audio.mp3 --model medium --top-k 10
    python scripts/detect_language.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.preprocessing import load_and_preprocess
from src.detection.language import detect_language, format_language_probs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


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
        "--model",
        type=str,
        default="base",
        help="Whisper model name (default: base)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: cpu, cuda (default: auto-detect)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top languages to display (default: 10)",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        logger.error("Audio file not found: %s", audio_path)
        sys.exit(1)

    # Load model
    logger.info("Loading Whisper model: %s", args.model)
    import whisper
    model = whisper.load_model(args.model, device=args.device)

    # Determine n_mels based on model
    n_mels = 128 if args.model in ("large-v3", "turbo", "large-v3-turbo") else 80

    # Preprocess audio (load → pad/trim → mel spectrogram)
    mel = load_and_preprocess(str(audio_path), n_mels=n_mels, device=model.device)

    # Detect language
    detected_lang, lang_probs = detect_language(model, mel)

    # Display results
    print(f"\nDetected language: {detected_lang}")
    print(f"\nTop {args.top_k} languages by probability:")
    print(format_language_probs(lang_probs, top_k=args.top_k))
    print()


if __name__ == "__main__":
    main()
