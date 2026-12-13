import shutil
import subprocess
import json

from pathlib import Path

import yt_dlp

from src.ingestion.downloader import download_video
from src.ingestion.audio_extractor import extract_audio
from src.transcription.audio_chunker import split_audio
from src.transcription.transcriber import transcribe_chunks
from src.translation import translator

from pipeline.utils import (
    save_json,
    load_transcript,
    load_translation,
    translation_matches_transcript
)


def get_video_info(url):
    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info or not info.get("id"):
        raise RuntimeError("Could not identify the YouTube video.")

    return info


def prepare_video(url, paths):
    source = paths["source"]

    if source.is_file() and source.stat().st_size > 0:
        print(f"Reusing downloaded video: {source}")
        return source

    downloaded = Path(
        download_video(url, output_dir=str(paths["workspace"]))
    )

    if not downloaded.is_file():
        raise FileNotFoundError(downloaded)

    if downloaded.resolve() != source.resolve():
        if source.exists():
            source.unlink()

        shutil.move(str(downloaded), str(source))

    return source


def prepare_audio(video_path, paths):
    audio_path = paths["audio"]

    if audio_path.is_file() and audio_path.stat().st_size > 0:
        print(f"Reusing extracted audio: {audio_path}")
        return audio_path

    extract_audio(
        str(video_path),
        output_path=str(audio_path)
    )

    if not audio_path.is_file():
        raise RuntimeError("Audio extraction failed.")

    return audio_path


def get_transcript(audio_path, paths):
    transcript = load_transcript(paths["transcript"])

    if transcript is not None:
        print(f"Reusing transcript: {len(transcript)} segments")
        return transcript

    chunks = split_audio(
        str(audio_path),
        output_dir=str(paths["chunks_dir"])
    )

    print(f"Audio chunks: {len(chunks)}")

    transcript = transcribe_chunks(chunks)

    if not transcript:
        raise RuntimeError("Transcription returned no segments.")

    save_json(transcript, paths["transcript"])

    print(f"Transcript saved: {paths['transcript']}")

    return transcript


def get_translations(transcript, video_id, paths):
    translated = load_translation(paths["translation"])

    if translation_matches_transcript(translated, transcript):
        print(f"Reusing translations: {len(translated)} segments")
        return translated

    translator.CHECKPOINT_DIR = paths["translation_checkpoints"]

    translated = translator.translate_segments(
        transcript,
        video_id=video_id
    )

    if not translation_matches_transcript(translated, transcript):
        raise RuntimeError(
            "Generated translations do not match the transcript."
        )

    save_json(translated, paths["translation"])

    print(f"Translations saved: {paths['translation']}")

    return translated