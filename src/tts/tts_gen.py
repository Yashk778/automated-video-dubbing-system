
import asyncio
import hashlib
import json

from pathlib import Path

import edge_tts


VOICE = "en-US-GuyNeural"
MAX_RETRIES = 3
RETRY_DELAY = 3


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    temporary.replace(path)


def load_manifest(path):
    path = Path(path)

    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(data, dict):
            return data

    except (json.JSONDecodeError, OSError):
        pass

    return {}


async def generate_speech(text, output_path, voice=VOICE):
    text = text.strip()

    if not text:
        raise ValueError("Cannot generate speech from empty text.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(MAX_RETRIES):
        temporary = output_path.with_name(
            output_path.stem + ".tmp" + output_path.suffix
        )

        try:
            if temporary.exists():
                temporary.unlink()

            communicate = edge_tts.Communicate(
                text,
                voice
            )

            await communicate.save(str(temporary))

            if (
                not temporary.exists()
                or temporary.stat().st_size == 0
            ):
                raise RuntimeError(
                    "Generated audio file is empty."
                )

            temporary.replace(output_path)

            return output_path

        except Exception:
            if temporary.exists():
                temporary.unlink()

            if attempt == MAX_RETRIES - 1:
                raise

            wait = RETRY_DELAY * (attempt + 1)

            print(
                f"TTS failed. Retrying in {wait}s..."
            )

            await asyncio.sleep(wait)

    raise RuntimeError("TTS generation failed.")


def is_valid_cached_audio(entry, text, voice):
    if not isinstance(entry, dict):
        return False

    audio_path = Path(entry.get("audio_path", ""))

    return (
        entry.get("text_hash") == text_hash(text)
        and entry.get("voice") == voice
        and audio_path.is_file()
        and audio_path.stat().st_size > 0
    )


async def generate_segments(
    segments,
    output_dir="temp/tts",
    voice=VOICE
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "tts_manifest.json"
    manifest = load_manifest(manifest_path)

    previous = manifest.get("segments", [])
    previous_by_index = {
        item.get("index"): item
        for item in previous
        if isinstance(item, dict)
    }

    generated_segments = []

    for index, segment in enumerate(segments):
        text = segment.get("translated_text", "").strip()

        if not text:
            continue

        output_path = output_dir / f"segment_{index:03d}.mp3"

        cached = previous_by_index.get(index)

        if is_valid_cached_audio(cached, text, voice):
            output_path = Path(cached["audio_path"])
            print(
                f"Reusing speech: {index + 1}/{len(segments)}"
            )
        else:
            print(
                f"Generating speech: {index + 1}/{len(segments)}"
            )

            await generate_speech(
                text,
                output_path,
                voice
            )

        generated_segments.append({
            "index": index,
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "audio_path": str(output_path.resolve()),
            "text_hash": text_hash(text),
            "voice": voice
        })

        save_json(
            {
                "voice": voice,
                "segments": generated_segments
            },
            manifest_path
        )

    print("\nIndividual TTS generation completed.")
    print(f"Usable audio segments: {len(generated_segments)}")
    print(f"Manifest: {manifest_path.resolve()}")

    return generated_segments


if __name__ == "__main__":
    sample = input("Enter English text: ").strip()

    if not sample:
        raise ValueError("Text cannot be empty.")

    output = Path("outputs/test_speech.mp3")

    asyncio.run(
        generate_speech(
            sample,
            output
        )
    )

    print(f"Speech generated: {output.resolve()}")
