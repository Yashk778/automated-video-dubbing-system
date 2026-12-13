import asyncio
import hashlib
import json

from pathlib import Path

import generate_grouped_tts as grouped_tts

from config import MAX_SPEED

from pipeline.utils import (
    save_json,
    get_duration
)


def detect_pauses(audio_path, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(audio_path),
        "-af", "silencedetect=noise=-35dB:d=1.2",
        "-f", "null",
        "-"
    ]

    import subprocess

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Pause detection failed:\n{result.stderr[-2000:]}"
        )

    output_path.write_text(result.stderr, encoding="utf-8")


def load_tts_cache(manifest_path):
    cache = {}

    if not manifest_path.is_file():
        return cache

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError):
        return cache

    for group in manifest.get("groups", []):
        digest = group.get("text_hash")
        audio_path = Path(group.get("audio_path", ""))

        if not audio_path.is_absolute():
            audio_path = Path.cwd() / audio_path

        if (
            digest
            and audio_path.is_file()
            and audio_path.stat().st_size > 0
            and group.get("voice") == grouped_tts.VOICE
        ):
            cache[digest] = audio_path.resolve()

    print(f"Cached TTS recordings available: {len(cache)}")

    return cache


def group_hash(text):
    return hashlib.sha256(
        text.strip().encode("utf-8")
    ).hexdigest()


def save_tts_manifest(generated, manifest_path):
    save_json(
        {
            "voice": grouped_tts.VOICE,
            "groups": generated
        },
        manifest_path
    )


def generate_one_group(group, cache, paths):
    text = group["text"].strip()

    if not text:
        raise ValueError(
            f"Group {group['group_id']} has empty text."
        )

    digest = group_hash(text)
    voice = grouped_tts.VOICE

    cached_path = cache.get(digest)

    if cached_path and cached_path.is_file():
        audio_path = cached_path
        print(f"Reusing TTS group {group['group_id']:03d}")

    else:
        audio_path = (
            paths["tts_dir"]
            / f"group_{group['group_id']:03d}_{digest[:12]}.mp3"
        )

        print(
            f"Generating TTS group {group['group_id']:03d} "
            f"({len(text.split())} words)"
        )

        asyncio.run(
            grouped_tts.generate_speech(
                text,
                audio_path,
                voice=voice
            )
        )

        if not audio_path.is_file() or audio_path.stat().st_size == 0:
            raise RuntimeError(
                f"TTS generation failed for group {group['group_id']}."
            )

        audio_path = audio_path.resolve()
        cache[digest] = audio_path

    return {
        "group_id": group["group_id"],
        "segment_indices": group["segment_indices"],
        "start": float(group["start"]),
        "end": float(group["end"]),
        "duration": float(group["duration"]),
        "text": text,
        "text_hash": digest,
        "voice": voice,
        "audio_path": str(audio_path),
        "_tts_duration": get_duration(audio_path)
    }


def generate_all_groups(groups, cache, paths):
    generated = []
    total = len(groups)

    for index, group in enumerate(groups, start=1):
        print(f"\n[{index}/{total}]", end=" ")

        result = generate_one_group(group, cache, paths)
        generated.append(result)

        save_tts_manifest(
            generated,
            paths["tts_manifest"]
        )

    return generated


def merge_groups(first, second):
    start = min(float(first["start"]), float(second["start"]))
    end = max(float(first["end"]), float(second["end"]))

    return {
        "group_id": first["group_id"],
        "segment_indices": (
            list(first["segment_indices"])
            + list(second["segment_indices"])
        ),
        "start": start,
        "end": end,
        "duration": end - start,
        "text": (
            first["text"].strip()
            + " "
            + second["text"].strip()
        ).strip()
    }


def regroup_incrementally(groups, total_duration, cache, paths):
    generated = generate_all_groups(
        [dict(group) for group in groups],
        cache,
        paths
    )

    index = 0
    merge_count = 0

    print("\nINCREMENTAL TTS TIMING VALIDATION")
    print(f"Initial groups: {len(generated)}")

    while index < len(generated):
        current = generated[index]

        if index + 1 < len(generated):
            next_start = float(generated[index + 1]["start"])
        else:
            next_start = total_duration

        start = float(current["start"])
        available = next_start - start
        speech_duration = float(current["_tts_duration"])

        if available <= 0:
            required_speed = float("inf")
        else:
            required_speed = speech_duration / available

        if required_speed <= MAX_SPEED:
            index += 1
            continue

        print(f"\nGroup {current['group_id']} cannot fit safely.")
        print(f"Speech duration: {speech_duration:.2f}s")
        print(f"Available time: {available:.2f}s")
        print(f"Required speed: {required_speed:.3f}x")

        if index + 1 >= len(generated):
            raise RuntimeError(
                f"Final group {current['group_id']} cannot fit safely. "
                "No following group is available to merge."
            )

        following = generated[index + 1]
        merged_plan = merge_groups(current, following)

        print(
            f"Merging groups {current['group_id']} "
            f"and {following['group_id']}."
        )

        merged_result = generate_one_group(
            merged_plan,
            cache,
            paths
        )

        generated[index:index + 2] = [merged_result]

        for new_id, item in enumerate(generated):
            item["group_id"] = new_id

        save_tts_manifest(
            generated,
            paths["tts_manifest"]
        )

        merge_count += 1

        if merge_count > len(groups):
            raise RuntimeError(
                "Regrouping could not find a safe timing arrangement."
            )

        print(
            f"Groups remaining: {len(generated)} | "
            f"Merges: {merge_count}"
        )

    print("\nAll groups passed incremental timing validation.")
    print(f"Final groups: {len(generated)}")
    print(f"Groups merged: {merge_count}")

    save_tts_manifest(
        generated,
        paths["tts_manifest"]
    )

    return generated


def generate_grouped_speech(translated, total_duration, paths):
    pauses_path = paths["pauses"]

    if not pauses_path.is_file():
        print("Detecting pauses...")
        detect_pauses(paths["audio"], pauses_path)
    else:
        print(f"Reusing pause detection: {pauses_path}")

    grouped_tts.INPUT_PATH = paths["translation"]
    grouped_tts.PAUSES_PATH = pauses_path
    grouped_tts.OUTPUT_DIR = paths["tts_dir"]

    pauses = grouped_tts.load_pauses()

    groups = grouped_tts.build_groups(
        translated,
        pauses
    )

    print(f"Initial paragraph groups: {len(groups)}")

    cache = load_tts_cache(paths["tts_manifest"])

    return regroup_incrementally(
        groups,
        total_duration,
        cache,
        paths
    )