
import asyncio
import hashlib
import json
import re
from pathlib import Path

from src.tts.tts_gen import generate_speech, VOICE


INPUT_PATH = Path("temp/translated_segments.json")
PAUSES_PATH = Path("temp/all_pauses.txt")
OUTPUT_DIR = Path("temp/tts_grouped_clean")

PAUSE_THRESHOLD = 0.6
MAX_GROUP_DURATION = 28.0
TARGET_GROUP_DURATION = 14.0
MIN_GROUP_DURATION = 5.0
MAX_GROUP_SEGMENTS = 15

MANIFEST_NAME = "grouped_tts_manifest.json"


def load_segments():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    data = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    segments = data if isinstance(data, list) else data["segments"]

    previous_start = -1.0

    for index, segment in enumerate(segments):
        for key in ("start", "end", "translated_text"):
            if key not in segment:
                raise ValueError(
                    f"Segment {index} is missing '{key}'."
                )

        start = float(segment["start"])
        end = float(segment["end"])

        if start < 0 or end <= start:
            raise ValueError(
                f"Invalid timestamps in segment {index}."
            )

        if start < previous_start:
            raise ValueError(
                "Translated segments are not chronological."
            )

        previous_start = start

    return segments


def load_pauses():
    if not PAUSES_PATH.exists():
        raise FileNotFoundError(PAUSES_PATH)

    raw = PAUSES_PATH.read_bytes()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        content = raw.decode("utf-16")
    else:
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("utf-16")

    pattern = re.compile(
        r"silence_end:\s*([\d.]+).*?"
        r"silence_duration:\s*([\d.]+)"
    )

    pauses = []

    for line in content.splitlines():
        match = pattern.search(line)

        if not match:
            continue

        end = float(match.group(1))
        duration = float(match.group(2))

        if duration >= PAUSE_THRESHOLD:
            pauses.append({
                "start": end - duration,
                "end": end,
                "duration": duration
            })

    return sorted(
        pauses,
        key=lambda item: item["start"]
    )


def ends_sentence(text):
    text = text.strip()

    if not text:
        return False

    if text.endswith(("...", "…", ",", ";", ":", "—", "-")):
        return False

    return text.endswith((".", "?", "!", "।", "॥"))


def pause_between(previous, current, pauses):
    previous_end = float(previous["end"])
    current_start = float(current["start"])

    if current_start < previous_end:
        return False

    for pause in pauses:
        overlaps_gap = (
            pause["start"] <= current_start + 0.25
            and pause["end"] >= previous_end - 0.25
        )

        if overlaps_gap and pause["duration"] >= PAUSE_THRESHOLD:
            return True

    return False


def create_group(items, group_id):
    usable = [
        (index, segment)
        for index, segment in items
        if segment["translated_text"].strip()
    ]

    if not usable:
        return None

    text = " ".join(
        segment["translated_text"].strip()
        for _, segment in usable
    )

    start = float(usable[0][1]["start"])
    end = float(usable[-1][1]["end"])

    return {
        "group_id": group_id,
        "segment_indices": [
            index for index, _ in usable
        ],
        "start": start,
        "end": end,
        "duration": end - start,
        "text": text
    }


def merge_short_groups(groups):
    if len(groups) <= 1:
        return groups

    merged = []

    for group in groups:
        current = dict(group)

        if merged and merged[-1]["duration"] < MIN_GROUP_DURATION:
            previous = merged[-1]

            previous["end"] = max(
                previous["end"],
                current["end"]
            )

            previous["duration"] = (
                previous["end"] - previous["start"]
            )

            previous["text"] = (
                previous["text"].strip()
                + " "
                + current["text"].strip()
            )

            previous["segment_indices"].extend(
                current["segment_indices"]
            )

        else:
            merged.append(current)

    return merged


def build_groups(segments, pauses):
    indexed = [
        (index, segment)
        for index, segment in enumerate(segments)
        if segment["translated_text"].strip()
    ]

    if not indexed:
        raise ValueError("No translated segments available.")

    groups = []
    current = []

    def save_current():
        if not current:
            return

        group = create_group(current, len(groups))

        if group:
            groups.append(group)

    for item in indexed:
        index, segment = item

        if not current:
            current.append(item)
            continue

        previous_index, previous = current[-1]

        current_start = float(current[0][1]["start"])
        candidate_end = float(segment["end"])
        candidate_duration = candidate_end - current_start

        sentence_boundary = ends_sentence(
            previous["translated_text"]
        )

        natural_pause = pause_between(
            previous,
            segment,
            pauses
        )

        segment_limit = len(current) >= MAX_GROUP_SEGMENTS

        should_split = (
            sentence_boundary
            and (
                natural_pause
                or candidate_duration >= TARGET_GROUP_DURATION
                or segment_limit
            )
        )

        if (
            candidate_duration > MAX_GROUP_DURATION
            and sentence_boundary
        ):
            should_split = True

        if should_split:
            save_current()
            current = []

        current.append(item)

    save_current()

    groups = merge_short_groups(groups)

    for index, group in enumerate(groups):
        group["group_id"] = index

    return groups


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_manifest(generated_groups):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / MANIFEST_NAME
    temporary_path = OUTPUT_DIR / "manifest.tmp"

    data = {
        "voice": VOICE,
        "groups": generated_groups
    }

    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    temporary_path.replace(manifest_path)


async def generate_groups(groups):
    if not groups:
        raise ValueError("No groups supplied for TTS.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated_groups = []

    print("\nFRESH GROUPED PARAGRAPH TTS")
    print(f"Groups: {len(groups)}")
    print(f"Voice: {VOICE}")
    print(f"Output: {OUTPUT_DIR.resolve()}")

    for position, group in enumerate(groups, start=1):
        group_id = group["group_id"]
        text = group["text"].strip()

        if not text:
            continue

        digest = text_hash(text)

        output_path = (
            OUTPUT_DIR / f"group_{group_id:03d}.mp3"
        )

        if output_path.exists():
            output_path.unlink()

        print(
            f"[{position}/{len(groups)}] "
            f"Generating fresh group {group_id:03d} "
            f"({len(text.split())} words)"
        )

        await generate_speech(
            text,
            output_path,
            voice=VOICE
        )

        if (
            not output_path.is_file()
            or output_path.stat().st_size == 0
        ):
            raise RuntimeError(
                f"Generation failed for group {group_id}."
            )

        result = {
            "group_id": group_id,
            "segment_indices": group["segment_indices"],
            "start": group["start"],
            "end": group["end"],
            "duration": group["duration"],
            "text": text,
            "text_hash": digest,
            "voice": VOICE,
            "audio_path": str(output_path.resolve())
        }

        generated_groups.append(result)
        save_manifest(generated_groups)

    print("\nFresh grouped TTS completed.")
    print(f"Generated recordings: {len(generated_groups)}")
    print(
        f"Manifest: "
        f"{(OUTPUT_DIR / MANIFEST_NAME).resolve()}"
    )

    return generated_groups


async def main():
    segments = load_segments()
    pauses = load_pauses()

    print(f"Translated segments: {len(segments)}")
    print(f"Detected pauses: {len(pauses)}")

    groups = build_groups(segments, pauses)

    print(f"\nGroups created: {len(groups)}")

    for group in groups:
        print(
            f"Group {group['group_id']:03d} | "
            f"{group['start']:.2f}-{group['end']:.2f}s | "
            f"{len(group['segment_indices'])} segments | "
            f"{len(group['text'].split())} words"
        )

    await generate_groups(groups)


if __name__ == "__main__":
    asyncio.run(main())
