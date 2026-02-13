# Whisper Language Detection and Decoding

> Low-level pipeline for manual audio preprocessing, language identification, and single-segment decoding using OpenAI Whisper's granular API.

## Overview

### What is this?

This project provides a step-by-step pipeline that breaks down Whisper's speech processing into individual, controllable stages. Instead of using the high-level `model.transcribe()` function, it exposes each stage — audio loading, preprocessing, language detection, and decoding — as separate, composable operations.

### Why use this?

The high-level `transcribe()` function handles everything automatically, but many real-world applications need finer control. This pipeline lets you:

- **Detect language without transcribing** — identify the spoken language in audio clips without running full decoding
- **Customize each processing stage** — swap out audio preprocessing, adjust mel spectrogram parameters, or modify decoding behavior per segment
- **Build custom pipelines** — integrate individual Whisper components into larger systems like streaming transcription, custom VAD pipelines, or batch processing workflows
- **Access decoding metadata** — get log probabilities, no-speech scores, and compression ratios for quality filtering

### When to use this?

Use this workflow when you need control beyond what `model.transcribe()` provides:

- Processing pre-segmented audio clips (e.g., from a VAD system)
- Performing language identification only, without full transcription
- Customizing the decoding strategy per segment
- Building a streaming system that processes 30-second windows individually
- Integrating Whisper components into a larger ML pipeline

**Example use cases:**
- Language routing in a multilingual call center
- Audio content classification by language
- Custom streaming transcription with segment-level control
- Quality-filtered transcription using decoding metadata

---

## Quick Start

### Prerequisites

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) installed and available in PATH
- GPU recommended for larger models (CPU works for tiny/base)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-whisper-language-detection-and-decoding.git
cd workflow-openai-whisper-language-detection-and-decoding
pip install -r requirements.txt
```

### Basic Usage

**Detect language and decode an audio file:**

```bash
python scripts/detect_and_decode.py path/to/audio.wav
```

**Detect language only:**

```bash
python scripts/detect_language.py path/to/audio.wav
```

**Use a larger model and translate to English:**

```bash
python scripts/detect_and_decode.py audio.mp3 --model medium --task translate
```

---

## Project Structure

```
workflow-openai-whisper-language-detection-and-decoding/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── audio/
│   │   ├── __init__.py
│   │   └── preprocessing.py      # Steps 1-3: load, pad/trim, mel spectrogram
│   ├── detection/
│   │   ├── __init__.py
│   │   └── language.py           # Step 4: language identification
│   └── decoding/
│       ├── __init__.py
│       └── decoder.py            # Steps 5-6: configure options and decode
├── scripts/
│   ├── detect_and_decode.py      # Full pipeline entry point
│   └── detect_language.py        # Language detection only
└── tests/
    └── test_pipeline.py          # Unit tests
```

**Why this structure?** This is an inference/processing pipeline, so the code is organized by processing stage: `audio/` handles raw input preprocessing, `detection/` handles language identification, and `decoding/` handles text generation. Each module corresponds to specific steps in the Whisper pipeline, making it straightforward to use individual components or extend them.

---

## Configuration

The pipeline is configured through `config/default.yaml` and command-line arguments. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name` | Whisper model size | `base` |
| `model.device` | PyTorch device | `null` (auto) |
| `decoding.task` | `transcribe` (X→X) or `translate` (X→English) | `transcribe` |
| `decoding.language` | Language code or `null` for auto-detect | `null` |
| `decoding.temperature` | Sampling temperature (0 = greedy) | `0.0` |
| `decoding.beam_size` | Beam search width | `null` (greedy) |
| `decoding.fp16` | Half precision inference | `true` |
| `decoding.without_timestamps` | Disable timestamp tokens | `false` |
| `output.top_k_languages` | Languages to show in detection output | `5` |

### Available Models

| Model | Parameters | English-only | Multilingual | Relative Speed |
|-------|-----------|:------------:|:------------:|:--------------:|
| `tiny` | 39M | `tiny.en` | `tiny` | ~10x |
| `base` | 74M | `base.en` | `base` | ~7x |
| `small` | 244M | `small.en` | `small` | ~4x |
| `medium` | 769M | `medium.en` | `medium` | ~2x |
| `large-v3` | 1550M | — | `large-v3` | 1x |
| `turbo` | 809M | — | `turbo` | ~8x |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline executes six steps sequentially:

**Step 1 — Audio Loading:** Loads any audio format via ffmpeg, converts to mono 16kHz float32.

**Step 2 — Padding/Trimming:** Adjusts the waveform to exactly 30 seconds (480,000 samples), the fixed window size Whisper's encoder expects.

**Step 3 — Mel Spectrogram:** Computes the log-mel spectrogram using STFT with a 25ms window and 10ms hop, producing a tensor of shape `(80, 3000)`.

**Step 4 — Language Detection:** Passes the mel spectrogram through the encoder and runs a single decoder step with the start-of-transcript token to identify the spoken language from 99+ candidates.

**Step 5 — Decoding Options:** Configures the decoding strategy (greedy vs. beam search, temperature, token suppression, timestamp handling).

**Step 6 — Decoding:** Runs autoregressive decoding to produce the transcript text along with quality metrics.

### Advanced Options

```bash
# Greedy decoding (default, fastest)
python scripts/detect_and_decode.py audio.wav --temperature 0.0

# Beam search decoding (higher quality)
python scripts/detect_and_decode.py audio.wav --beam-size 5

# Force a specific language (skip auto-detection)
python scripts/detect_and_decode.py audio.wav --language fr

# Translate any language to English
python scripts/detect_and_decode.py audio.wav --task translate

# Skip language detection step entirely
python scripts/detect_and_decode.py audio.wav --skip-language-detection --language en

# Use a custom config file
python scripts/detect_and_decode.py audio.wav --config config/default.yaml
```

### Using as a Library

You can import individual components for use in your own code:

```python
import whisper
from src.audio.preprocessing import load_and_preprocess
from src.detection.language import detect_language
from src.decoding.decoder import DecodingConfig, configure_decoding, decode_segment

# Load model
model = whisper.load_model("base")

# Preprocess audio
mel = load_and_preprocess("audio.wav", device=model.device)

# Detect language
language, probs = detect_language(model, mel)
print(f"Detected: {language}")

# Decode
config = DecodingConfig(language=language)
options = configure_decoding(config)
result = decode_segment(model, mel, options)
print(result.text)
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Logging is available at INFO and DEBUG levels for tracing pipeline execution.

---

## References

- [OpenAI Whisper Repository](https://github.com/openai/whisper)
- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — original Whisper paper
- [Whisper API Documentation](https://github.com/openai/whisper#python-usage)

---

## License

This project follows the same license as [OpenAI Whisper](https://github.com/openai/whisper/blob/main/LICENSE) (MIT License).
