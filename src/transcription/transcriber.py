
import os
import json
import time
import hashlib
import re

from pathlib import Path
from difflib import SequenceMatcher

from groq import Groq
from dotenv import load_dotenv


load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing from your .env file.")

client = Groq(api_key=API_KEY)

MODEL = os.getenv(
    "GROQ_MODEL",
    "whisper-large-v3-turbo"
)

MAX_RETRIES = 4
RETRY_DELAY = 5


# Helpers

def get_value(item, key):
    # Support dictionary and object-style API responses
    if isinstance(item, dict):
        return item[key]

    return getattr(item, key)


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def chunk_hash(chunk_path):
    # Identify a chunk using its actual file contents
    digest = hashlib.sha256()

    with open(chunk_path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    temporary.replace(path)


def load_checkpoint(path, expected_hash):
    if not path.exists():
        return None

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if data.get("chunk_hash") != expected_hash:
            return None

        return data.get("segments")

    except (json.JSONDecodeError, OSError):
        return None


# Transcribe one chunk

def transcribe_one_chunk(chunk):
    audio_path = Path(chunk["path"])

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    if audio_path.stat().st_size == 0:
        raise ValueError(f"Empty audio chunk: {audio_path}")

    expected_hash = chunk_hash(audio_path)

    checkpoint_dir = (
        audio_path.parent.parent / "transcription_checkpoints"
    )

    checkpoint_path = (
        checkpoint_dir / f"chunk_{chunk['index']:03d}.json"
    )

    cached = load_checkpoint(
        checkpoint_path,
        expected_hash
    )

    if cached is not None:
        print(
            f"Reusing transcription for chunk {chunk['index']}"
        )
        return cached

    print(f"Transcribing chunk {chunk['index']}...")

    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            with open(audio_path, "rb") as audio_file:
                result = client.audio.transcriptions.create(
                    file=audio_file,
                    model=MODEL,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"]
                )

            segments = []

            for item in result.segments:
                start = float(get_value(item, "start"))
                end = float(get_value(item, "end"))
                text = get_value(item, "text").strip()

                if not text or end <= start:
                    continue

                segments.append({
                    "start": start + float(chunk["start"]),
                    "end": end + float(chunk["start"]),
                    "text": text
                })

            if not segments:
                raise RuntimeError(
                    f"No speech segments returned for chunk "
                    f"{chunk['index']}."
                )

            save_json(
                {
                    "chunk_hash": expected_hash,
                    "chunk_index": chunk["index"],
                    "segments": segments
                },
                checkpoint_path
            )

            print(
                f"Chunk {chunk['index']} completed: "
                f"{len(segments)} segments"
            )

            return segments

        except Exception as error:
            last_error = error

            if attempt == MAX_RETRIES - 1:
                break

            wait = RETRY_DELAY * (attempt + 1)

            print(
                f"Chunk {chunk['index']} failed: {error}"
            )
            print(f"Retrying in {wait} seconds...")

            time.sleep(wait)

    raise RuntimeError(
        f"Transcription failed for chunk {chunk['index']}: "
        f"{last_error}"
    )


# Overlap deduplication

def is_duplicate(candidate, existing):
    candidate_text = normalize_text(candidate["text"])
    existing_text = normalize_text(existing["text"])

    if not candidate_text or not existing_text:
        return False

    time_distance = abs(
        candidate["start"] - existing["start"]
    )

    if time_distance > 4.0:
        return False

    similarity = SequenceMatcher(
        None,
        candidate_text,
        existing_text
    ).ratio()

    if similarity >= 0.82:
        return True

    if (
        candidate_text == existing_text
        and time_distance <= 2.5
    ):
        return True

    return False


def deduplicate_segments(segments):
    segments.sort(key=lambda item: item["start"])

    cleaned = []

    for candidate in segments:
        duplicate_index = None

        # Inspect only recent segments
        for index in range(
            len(cleaned) - 1,
            -1,
            -1
        ):
            existing = cleaned[index]

            if candidate["start"] - existing["start"] > 5:
                break

            if is_duplicate(candidate, existing):
                duplicate_index = index
                break

        if duplicate_index is None:
            cleaned.append(candidate)

    cleaned.sort(key=lambda item: item["start"])

    return cleaned


# Transcribe all chunks

def transcribe_chunks(chunks):
    if not chunks:
        raise ValueError("No audio chunks were supplied.")

    chunks = sorted(
        chunks,
        key=lambda item: item["start"]
    )

    all_segments = []

    print(f"\nTranscription model: {MODEL}")
    print(f"Total chunks: {len(chunks)}")

    for position, chunk in enumerate(chunks, start=1):
        print(
            f"\nProcessing chunk {position}/{len(chunks)}"
        )

        chunk_segments = transcribe_one_chunk(chunk)

        all_segments.extend(chunk_segments)

    print("\nRemoving duplicate overlap segments...")

    original_count = len(all_segments)

    all_segments = deduplicate_segments(all_segments)

    removed = original_count - len(all_segments)

    print(f"Original segments: {original_count}")
    print(f"Duplicates removed: {removed}")
    print(f"Final transcript segments: {len(all_segments)}")

    return all_segments


# Standalone execution

if __name__ == "__main__":
    from src.transcription.audio_chunker import split_audio

    audio_path = input("Enter FLAC audio path: ").strip()

    chunks = split_audio(audio_path)

    transcript = transcribe_chunks(chunks)

    output_path = Path("temp/transcript.json")

    save_json(transcript, output_path)

    print(f"\nTranscript saved: {output_path.resolve()}")
