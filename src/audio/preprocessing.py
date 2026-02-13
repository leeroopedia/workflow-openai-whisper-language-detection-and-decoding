"""
Audio loading and preprocessing for Whisper inference.

Handles the first three steps of the pipeline:
1. Audio Loading - Load audio via ffmpeg and convert to 16kHz mono float32
2. Padding/Trimming - Adjust to exactly 30 seconds (480,000 samples)
3. Mel Spectrogram - Compute log-scaled mel spectrogram for the encoder
"""

import logging
from typing import Optional, Union

import numpy as np
import torch
import whisper

logger = logging.getLogger(__name__)


def load_audio(file_path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load an audio file and convert to mono waveform at the target sample rate.

    Uses ffmpeg under the hood to handle any audio format. The output is a
    float32 NumPy array normalized to [-1.0, 1.0].

    Args:
        file_path: Path to the audio file (any format supported by ffmpeg).
        sample_rate: Target sample rate in Hz. Defaults to 16000.

    Returns:
        NumPy array of shape (n_samples,) containing the audio waveform.

    Raises:
        RuntimeError: If ffmpeg fails to load the audio file.
    """
    logger.info("Loading audio from: %s", file_path)
    audio = whisper.load_audio(file_path, sr=sample_rate)
    duration = len(audio) / sample_rate
    logger.info("Loaded %.2f seconds of audio (%d samples)", duration, len(audio))
    return audio


def pad_or_trim_audio(
    audio: Union[np.ndarray, torch.Tensor],
    length: int = 480000,
) -> Union[np.ndarray, torch.Tensor]:
    """Pad or trim audio to exactly the target length.

    Whisper's encoder expects exactly 30 seconds of audio (480,000 samples at
    16kHz). Short audio is zero-padded on the right; long audio is truncated.

    Args:
        audio: Audio waveform as NumPy array or PyTorch tensor.
        length: Target length in samples. Defaults to 480000 (30s at 16kHz).

    Returns:
        Audio array/tensor of exactly the target length.
    """
    original_length = audio.shape[-1] if torch.is_tensor(audio) else len(audio)
    result = whisper.pad_or_trim(audio, length)

    if original_length < length:
        logger.info(
            "Padded audio from %d to %d samples (%.2fs → %.2fs)",
            original_length, length,
            original_length / 16000, length / 16000,
        )
    elif original_length > length:
        logger.info(
            "Trimmed audio from %d to %d samples (%.2fs → %.2fs)",
            original_length, length,
            original_length / 16000, length / 16000,
        )
    else:
        logger.info("Audio is exactly %d samples, no padding/trimming needed", length)

    return result


def compute_mel_spectrogram(
    audio: Union[np.ndarray, torch.Tensor],
    n_mels: int = 80,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute the log-mel spectrogram from an audio waveform.

    Transforms the time-domain signal using STFT (window=400, hop=160),
    projects through a mel filterbank, and applies log scaling.

    Args:
        audio: Audio waveform (NumPy array or tensor), should be 30s padded/trimmed.
        n_mels: Number of mel frequency bins. 80 for most models, 128 for large-v3/turbo.
        device: Target device for the output tensor.

    Returns:
        Tensor of shape (n_mels, 3000) containing the log-mel spectrogram.
    """
    logger.info("Computing mel spectrogram with %d mel bands", n_mels)
    mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels)

    if device is not None:
        mel = mel.to(device)

    logger.info("Mel spectrogram shape: %s", tuple(mel.shape))
    return mel


def load_and_preprocess(
    file_path: str,
    n_mels: int = 80,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Full audio preprocessing pipeline: load → pad/trim → mel spectrogram.

    Convenience function that chains all three preprocessing steps.

    Args:
        file_path: Path to the audio file.
        n_mels: Number of mel frequency bins.
        device: Target device for the output tensor.

    Returns:
        Tensor of shape (n_mels, 3000) ready for the Whisper encoder.
    """
    audio = load_audio(file_path)
    audio = pad_or_trim_audio(audio)
    mel = compute_mel_spectrogram(audio, n_mels=n_mels, device=device)
    return mel
