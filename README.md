# Automated Video Dubbing System

**Convert YouTube videos into naturally spoken English-dubbed videos using AI.**

An end-to-end Python application that automatically downloads YouTube videos, transcribes speech in its original language, translates it into English, generates natural English speech, synchronizes the generated audio with the original timeline, and produces a final dubbed video while preserving the original visuals.

---

## 1. Project Overview

The Automated Video Dubbing System automates the process of converting videos from different languages into English-dubbed versions.

Instead of simply translating subtitles, the system generates actual English speech and replaces the original audio track.

The application uses hosted AI services for speech recognition and translation, neural text-to-speech for speech generation, and FFmpeg for audio synchronization and video processing.

### Key Features

- YouTube video downloading using yt-dlp.
- Audio extraction into FLAC format, mono, 16 kHz.
- Long audio processing through overlapping chunks.
- Multilingual transcription using Groq Whisper.
- Automatic source-language detection.
- Natural English translation using Google Gemini.
- Grouped text-to-speech generation using Edge TTS.
- Timeline-based audio synchronization.
- Caching of generated speech.
- Original video stream preservation.
- Processing and testing with 30-minute and 2.5-hour videos.

---

## 2. System Architecture

The following diagram illustrates the complete architecture, from YouTube video ingestion to final English-dubbed video generation.

![Automated Video Dubbing System Architecture](docs/system-architecture.png)

### Pipeline Overview

| Stage | Technology | Responsibility |
|---|---|---|
| Video Download | yt-dlp | Download the source video |
| Audio Extraction | FFmpeg | Extract audio from the video |
| Audio Preprocessing | FFmpeg | Convert audio to mono, 16 kHz FLAC |
| Audio Chunking | Python + FFmpeg | Split audio into manageable chunks |
| Speech Recognition | Groq Whisper | Generate original-language transcripts with timestamps |
| Translation | Google Gemini | Translate speech into natural English |
| Speech Generation | Edge TTS | Generate English neural speech |
| Speech Grouping | Python | Combine related translated segments into natural speech blocks |
| Audio Synchronization | Python + FFmpeg | Place and synchronize generated speech |
| Final Video Generation | FFmpeg | Replace the original audio while preserving video |

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and pipeline orchestration |
| yt-dlp | YouTube video downloading |
| FFmpeg | Audio extraction, processing and video generation |
| ffmpeg-python | FFmpeg integration with Python |
| Groq API | Hosted speech recognition |
| Whisper large-v3-turbo | Multilingual speech transcription |
| Google Gemini API | English translation |
| google-genai | Gemini API integration |
| Edge TTS | Neural text-to-speech generation |
| asyncio | Asynchronous speech generation |
| Git & GitHub | Version control and source code management |

---

## 4. How the System Works

### 4.1 Video Downloading

The application accepts a YouTube URL and downloads the source video using yt-dlp.

The original video is retained for the final audio replacement stage.

### 4.2 Audio Extraction and Preprocessing

FFmpeg extracts the audio and converts it into:

- Format: FLAC
- Channels: Mono
- Sample rate: 16 kHz

FLAC provides lossless compression of the converted audio while generally requiring less storage than uncompressed WAV.

### 4.3 Audio Chunking

Long audio recordings are divided into smaller chunks to accommodate transcription API upload limits.

**Current configuration:**

| Parameter | Value |
|---|---|
| Default chunk duration | 10 minutes |
| Overlap | 2 seconds |
| Audio format | FLAC |
| Upload-size threshold | 25 MB |

Oversized chunks are split further based on their actual file size.

The overlap provides additional context around chunk boundaries, reducing the possibility of losing words between consecutive chunks.

### 4.4 Speech Recognition

Each audio chunk is sent to the Groq API using:

`whisper-large-v3-turbo`

The transcription process:

- Automatically detects the source language.
- Generates the original-language transcript.
- Returns segment-level timestamps.
- Reconstructs timestamps against the original audio timeline.

### 4.5 English Translation

The original transcript is translated using Google Gemini.

**Model:** `gemini-3.5-flash-lite`

The translation stage focuses on:

- Preserving the original meaning.
- Producing natural conversational English.
- Avoiding unnecessary wording.
- Maintaining the relationship between original and translated segments.
- Estimating an appropriate English word budget based on available speech duration.

Transcription and translation are deliberately separate stages to maintain traceability and independent control over translation quality.

### 4.6 Grouped Text-to-Speech Generation

The translated English text is converted into speech using Edge TTS.

**Default voice:** `en-US-AriaNeural`

Instead of generating audio for every individual transcription segment, the system combines consecutive related translated segments into natural speech blocks.

This approach:

- Reduces fragmented speech.
- Produces more continuous speech.
- Reduces the number of individual TTS generations.
- Retains original segment information for traceability.

Generated audio is cached to avoid unnecessary regeneration.

### 4.7 Audio Synchronization

The generated English speech may have a different duration from the original-language speech.

The synchronization stage:

1. Retains the original timeline of each speech block.
2. Measures the actual generated audio duration.
3. Compares it with the available timeline.
4. Applies controlled speed adjustment when necessary.
5. Places speech at its corresponding original timeline position.
6. Combines the generated speech blocks into a complete audio track.

Python handles timeline coordination, while FFmpeg performs audio processing and assembly.

### 4.8 Final Video Generation

The final stage combines:

- The original video stream.
- The newly generated English audio.

FFmpeg replaces the original audio while copying the original video stream without re-encoding it.

The final dubbed video is saved in the `outputs/` directory.

---

## 5. Important Technical Decisions

| Decision | Reason |
|---|---|
| Groq Whisper instead of local Faster-Whisper | Local inference was too slow on the available CPU hardware. |
| Gemini instead of IndicTrans2 | Broader multilingual translation support through one API. |
| Separate translation from Whisper | Retains original transcripts and provides independent translation control. |
| FLAC instead of WAV | Lossless compression with generally smaller intermediate files. |
| Mono, 16 kHz audio | Standardized speech-recognition input. |
| 10-minute chunks | Balances API request count and manageable upload sizes. |
| 2-second overlap | Provides context around chunk boundaries. |
| Grouped TTS | Produces more continuous speech instead of fragmented segment-level audio. |
| Edge TTS | Neural speech generation without requiring local GPU inference. |
| FFmpeg video stream copying | Preserves the original video without unnecessary re-encoding. |
| Modular Python architecture | Improves maintainability, debugging and code organization. |

---

## 6. Project Structure

```text
YT Debugging Project/
│
├── main.py
├── config.py
├── generate_grouped_tts.py
│
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── docs/
│   └── system-architecture.png
│
├── pipeline/
│   ├── __init__.py
│   ├── utils.py
│   ├── ingestion.py
│   ├── tts_pipeline.py
│   └── output.py
│
├── src/
│
├── temp/
├── outputs/
│
├── .env
└── venv/
```

### Module Responsibilities

| File | Description |
|---|---|
| `main.py` | Main application and pipeline orchestration |
| `config.py` | Project paths and configuration |
| `pipeline/utils.py` | Shared utility functions |
| `pipeline/ingestion.py` | Video/audio ingestion, chunking, transcription and translation |
| `pipeline/tts_pipeline.py` | Speech grouping, TTS generation and caching |
| `pipeline/output.py` | Audio synchronization, final video generation and output verification |
| `generate_grouped_tts.py` | Grouped speech-generation implementation |

---

## 7. Installation and Setup

### Prerequisites

- Python 3.10 or later, compatible with project dependencies.
- FFmpeg installed and available in PATH.
- Git.
- Internet connection.
- Groq API key.
- Google Gemini API key.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd "YT Debugging Project"
```

### Step 2: Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install FFmpeg

Download FFmpeg and configure its `bin` directory in your Windows PATH.

Verify the installation:

```bash
ffmpeg -version
ffprobe -version
```

### Step 5: Configure API Keys

Create a `.env` file in the project root.

Configure the API credentials using the environment-variable names expected by `config.py` and the respective pipeline modules.

Required services:

- Groq API
- Google Gemini API

**Important:** Never commit your `.env` file or expose API keys on GitHub.

### Step 6: Run the Application

```bash
python main.py
```

Follow the terminal prompt to provide the YouTube URL and start processing.

---

## 8. Testing and Validation

The system has been tested with videos of different durations.

| Test | Result |
|---|---|
| Short YouTube video | Successfully processed using the refactored pipeline |
| 30-minute video | Dubbed video generated |
| 2.5-hour video | Dubbed video generated |

The 2.5-hour test demonstrates processing beyond the two-hour assignment target.

### Validation Areas

- Video downloading.
- Audio extraction and preprocessing.
- Audio chunking.
- Multilingual transcription.
- Timestamp reconstruction.
- English translation.
- Grouped TTS generation.
- Generated audio synchronization.
- Final video/audio replacement.
- Preservation of the original video stream.

Processing-time and memory measurements should be reported separately using actual recorded results.

---

## 9. Limitations and Trade-offs

The current implementation has several limitations:

- **External API dependency:** Groq and Gemini require internet access and depend on provider availability.
- **API quotas:** Long recordings may require quota management or waiting.
- **Translation context:** Independently translated transcript segments may lose surrounding context.
- **Voice generation:** Edge TTS does not clone the original speaker's voice.
- **Speech duration:** Generated English speech may be longer or shorter than the original speech.
- **Speed adjustment:** Excessive speed adjustment can reduce speech naturalness.
- **Synchronization:** Timeline alignment does not guarantee lip synchronization.
- **Chunk overlap:** Overlapping audio can produce duplicate transcript segments.

The system focuses on producing an English-dubbed video with appropriate timing and preserved original visuals. Perfect voice cloning and lip synchronization are outside the current implementation.

---

## 10. Future Improvements

Potential improvements include:

- Context-aware translation across neighboring segments.
- More robust overlap deduplication.
- Improved speech alignment.
- Better handling of excessively long TTS blocks.
- Stronger error recovery and resumable processing.
- Speaker diarization.
- Original-speaker voice cloning.
- More comprehensive translation and synchronization evaluation.

These are potential enhancements and are not claimed as completed features.

---

## 11. Security and Repository Management

The GitHub repository contains the application source code and documentation.

The `.gitignore` file excludes:

- `.env`
- `venv/`
- `temp/`
- `outputs/`
- Generated media files.
- Python cache files.
- Logs and IDE-specific files.

API credentials and generated media files should not be committed to the public repository.

The `.env.example` file provides an example of the expected environment configuration without exposing actual credentials.

---

## 12. Conclusion

The Automated Video Dubbing System demonstrates an end-to-end AI-powered media-processing workflow combining speech recognition, multilingual translation, neural speech generation and timeline-based audio synchronization.

The application uses hosted AI services to overcome local hardware limitations and a modular Python architecture to keep the pipeline maintainable.

The final implementation has been used to generate dubbed outputs for short, 30-minute and 2.5-hour YouTube videos.

The project demonstrates how multiple AI services and deterministic media-processing tools can be integrated into a practical automated video dubbing application.
