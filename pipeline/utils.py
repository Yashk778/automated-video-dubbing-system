import json
from pathlib import Path

import ffmpeg

from config import TEMP, OUTPUTS


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    temporary.replace(path)


def get_duration(path):
    info = ffmpeg.probe(str(path))
    return float(info["format"]["duration"])


def print_stage(number, total, name):
    print(f"\n[{number}/{total}] {name}")
    print("=" * 55)


def normalize_text(text):
    return " ".join(str(text or "").split()).strip()


def get_transcript_text(segment):
    return segment.get("text", segment.get("original_text", ""))


def translation_matches_transcript(translated, transcript):
    if not isinstance(translated, list):
        return False

    if len(translated) != len(transcript):
        return False

    for source, target in zip(transcript, translated):
        source_text = normalize_text(get_transcript_text(source))
        target_text = normalize_text(target.get("original_text", ""))

        if not source_text or source_text != target_text:
            return False

    return True


def load_transcript(path):
    if not path.is_file():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(data, list) and data:
            return data

    except (json.JSONDecodeError, OSError):
        pass

    return None


def load_translation(path):
    if not path.is_file():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return data.get("segments")

    except (json.JSONDecodeError, OSError):
        pass

    return None


def get_workspace_paths(video_id):
    workspace = TEMP / video_id
    output_dir = OUTPUTS / video_id

    paths = {
        "workspace": workspace,
        "output_dir": output_dir,
        "source": workspace / "source_video.mp4",
        "audio": workspace / "audio.flac",
        "transcription_dir": workspace / "transcription",
        "chunks_dir": workspace / "transcription" / "chunks",
        "transcript": workspace / "transcript.json",
        "translation": workspace / "translated_segments.json",
        "translation_checkpoints": workspace / "translation_checkpoints",
        "pauses": workspace / "all_pauses.txt",
        "tts_dir": workspace / "tts_grouped",
        "tts_manifest": workspace / "tts_grouped" / "grouped_tts_manifest.json",
        "sync_dir": workspace / "audio_sync_work",
        "dubbed_audio": output_dir / "dubbed_audio.m4a",
        "dubbed_video": output_dir / "dubbed_video.mp4",
        "source_output": output_dir / "source_video.mp4"
    }

    for key in [
        "workspace",
        "output_dir",
        "transcription_dir",
        "chunks_dir",
        "translation_checkpoints",
        "tts_dir",
        "sync_dir"
    ]:
        paths[key].mkdir(parents=True, exist_ok=True)

    return paths