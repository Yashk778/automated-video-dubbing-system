
import os
import json
import time
import re
import hashlib

from pathlib import Path

from google import genai
from dotenv import load_dotenv


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing from your .env file.")

client = genai.Client(api_key=API_KEY)

PRIMARY_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

FALLBACK_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.8-flash,gemini-3.6-flash"
    ).split(",")
    if model.strip()
]

MODELS = list(dict.fromkeys(
    [PRIMARY_MODEL] + FALLBACK_MODELS
))

BATCH_SIZE = 10
REQUEST_DELAY = 6
MAX_RETRIES = 4

CHECKPOINT_DIR = Path("temp/checkpoints")


# Create a stable hash for the transcript

def transcript_hash(segments):
    content = json.dumps(
        [
            {
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            }
            for segment in segments
        ],
        ensure_ascii=False,
        sort_keys=True
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# Save checkpoints safely

def save_checkpoint(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


# Validate transcript segments

def validate_segments(segments):
    for index, segment in enumerate(segments):
        for key in ("start", "end", "text"):
            if key not in segment:
                raise ValueError(
                    f"Transcript segment {index} is missing '{key}'."
                )

        if not isinstance(segment["text"], str):
            raise ValueError(
                f"Transcript segment {index} has invalid text."
            )

        if float(segment["end"]) <= float(segment["start"]):
            raise ValueError(
                f"Transcript segment {index} has invalid timestamps."
            )


# Parse Gemini JSON output

def parse_response(response, batch_size):
    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    raw = response.text.strip()

    raw = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw,
        flags=re.IGNORECASE
    )

    raw = re.sub(r"\s*```$", "", raw)

    start = raw.find("[")
    end = raw.rfind("]")

    if start == -1 or end == -1:
        raise ValueError("Gemini did not return a valid JSON array.")

    result = json.loads(raw[start:end + 1])

    if not isinstance(result, list):
        raise ValueError("Gemini response must be a JSON array.")

    translations = {}

    for item in result:
        if not isinstance(item, dict):
            raise ValueError("Invalid translation item.")

        item_id = item.get("id")
        translation = item.get("translation")

        if not isinstance(item_id, int):
            raise ValueError("Invalid translation ID.")

        if not isinstance(translation, str):
            raise ValueError("Invalid translation text.")

        if item_id in translations:
            raise ValueError(f"Duplicate translation ID: {item_id}")

        if not translation.strip():
            raise ValueError(
                f"Empty translation returned for ID {item_id}."
            )

        translations[item_id] = translation.strip()

    expected_ids = set(range(batch_size))

    if set(translations) != expected_ids:
        raise ValueError(
            "Missing or unexpected translation IDs."
        )

    return translations


# Translate one batch using the configured model fallback chain

def translate_batch(batch):
    data = []

    for index, segment in enumerate(batch):
        duration = float(segment["end"]) - float(segment["start"])

        data.append({
            "id": index,
            "text": segment["text"],
            "word_budget": max(1, round(duration * 2.5))
        })

    prompt = f"""
Translate these speech segments into natural, conversational English.

Rules:
- Preserve the original meaning and order.
- Correct obvious transcription errors only when context supports the correction.
- Do not invent information.
- Keep translations concise and natural for spoken narration.
- Respect the estimated word budgets where possible.
- Do not merge or omit segments.
- Return ONLY a valid JSON array.
- Each item must contain exactly an id and a translation.

Segments:
{json.dumps(data, ensure_ascii=False)}
"""

    errors = []

    for model in MODELS:
        print(f"Using translation model: {model}")

        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                translations = parse_response(
                    response,
                    len(batch)
                )

                return translations

            except Exception as error:
                error_message = str(error)
                lower_error = error_message.lower()

                errors.append(
                    f"{model}, attempt {attempt + 1}: {error_message}"
                )

                if (
                    "per day" in lower_error
                    or "requests per day" in lower_error
                ):
                    print(
                        f"Daily quota reached for {model}. "
                        "Trying the next configured model."
                    )
                    break

                is_rate_limit = (
                    "429" in error_message
                    or "resource_exhausted" in lower_error
                    or "rate limit" in lower_error
                )

                if is_rate_limit:
                    if attempt == MAX_RETRIES - 1:
                        break

                    wait = REQUEST_DELAY * (attempt + 2)

                    print(
                        f"Rate limit reached. "
                        f"Waiting {wait} seconds..."
                    )

                    time.sleep(wait)
                    continue

                if attempt == MAX_RETRIES - 1:
                    break

                wait = 5 * (attempt + 1)

                print(
                    f"Translation error: {error_message}"
                )

                time.sleep(wait)

    raise RuntimeError(
        "All configured translation models failed.\n"
        + "\n".join(errors)
    )


# Validate previously translated segments

def validate_checkpoint(saved, segments, expected_hash):
    if saved.get("transcript_hash") != expected_hash:
        return []

    translated = saved.get("segments")

    if not isinstance(translated, list):
        return []

    if len(translated) > len(segments):
        return []

    for index, item in enumerate(translated):
        original = segments[index]

        if not isinstance(item, dict):
            return []

        if item.get("original_text") != original["text"]:
            return []

        if item.get("start") != original["start"]:
            return []

        if item.get("end") != original["end"]:
            return []

        if not isinstance(item.get("translated_text"), str):
            return []

        if not item["translated_text"].strip():
            return []

    return translated


# Translate all transcript segments

def translate_segments(segments, video_id="default"):
    if not segments:
        raise ValueError("Transcript is empty.")

    validate_segments(segments)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    safe_video_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(video_id)
    )

    checkpoint = (
        CHECKPOINT_DIR /
        f"{safe_video_id}_translations.json"
    )

    current_hash = transcript_hash(segments)

    translated = []

    # Resume only when the transcript hash and saved records match
    if checkpoint.exists():
        try:
            saved = json.loads(
                checkpoint.read_text(encoding="utf-8")
            )

            translated = validate_checkpoint(
                saved,
                segments,
                current_hash
            )

            if translated:
                print(
                    f"Resuming translation: "
                    f"{len(translated)}/{len(segments)} segments."
                )
            else:
                print(
                    "Previous checkpoint is invalid or belongs "
                    "to a different transcript."
                )

        except (json.JSONDecodeError, OSError, TypeError) as error:
            print(f"Could not load checkpoint: {error}")
            translated = []

    total_batches = (
        len(segments) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for start in range(
        len(translated),
        len(segments),
        BATCH_SIZE
    ):
        batch = segments[start:start + BATCH_SIZE]

        batch_number = start // BATCH_SIZE + 1

        print(
            f"\nTranslating batch "
            f"{batch_number}/{total_batches}..."
        )

        results = translate_batch(batch)

        for index, segment in enumerate(batch):
            translated.append({
                "start": segment["start"],
                "end": segment["end"],
                "original_text": segment["text"],
                "translated_text": results[index]
            })

        # Save progress immediately after each successful batch
        save_checkpoint(
            {
                "video_id": safe_video_id,
                "transcript_hash": current_hash,
                "model_chain": MODELS,
                "segments": translated
            },
            checkpoint
        )

        print(
            f"Saved checkpoint: "
            f"{len(translated)}/{len(segments)} segments."
        )

        if start + BATCH_SIZE < len(segments):
            time.sleep(REQUEST_DELAY)

    if len(translated) != len(segments):
        raise RuntimeError(
            "Translation count does not match transcript count."
        )

    print("\nTranslation completed successfully.")

    return translated


if __name__ == "__main__":
    transcript_path = Path("temp/transcript.json")

    if not transcript_path.exists():
        raise FileNotFoundError(transcript_path)

    transcript = json.loads(
        transcript_path.read_text(encoding="utf-8")
    )

    translated = translate_segments(
        transcript,
        video_id="manual_test"
    )

    output_path = Path("temp/translated_segments.json")

    save_checkpoint(
        translated,
        output_path
    )

    print(f"Output saved: {output_path.resolve()}")
