
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np


MANIFEST_PATH = Path("temp/tts_grouped_clean/grouped_tts_manifest.json")
ORIGINAL_AUDIO = Path("temp/audio.flac")
OUTPUT_PATH = Path("outputs/dubbed_audio_30min_retest.m4a")
WORK_DIR = Path("temp/audio_sync_work")

SAMPLE_RATE = 44100
CHANNELS = 2
MAX_SPEED = 1.15
FRAME_SECONDS = 0.02
SPEECH_THRESHOLD_DB = -38.0
MIN_SPEECH_FRAMES = 5


def run_command(command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed:\n{' '.join(map(str, command))}\n"
            f"{result.stderr}"
        )

    return result.stdout.strip()


def get_duration(path):
    output = run_command([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path)
    ])

    return float(output)


def decode_original_audio(path):
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(path),
            "-ac", "1",
            "-ar", "16000",
            "-f", "s16le",
            "-"
        ],
        capture_output=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.decode(errors="replace")
        )

    return (
        np.frombuffer(result.stdout, dtype=np.int16)
        .astype(np.float32) / 32768.0
    )


def detect_speech_onset(audio, start, end):
    sample_rate = 16000
    frame_size = int(sample_rate * FRAME_SECONDS)

    first = max(0, int(start * sample_rate))
    last = min(len(audio), int(end * sample_rate))

    section = audio[first:last]

    if len(section) < frame_size:
        return start

    count = len(section) // frame_size
    frames = section[:count * frame_size].reshape(
        count, frame_size
    )

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-8))
    active = db >= SPEECH_THRESHOLD_DB

    for i in range(len(active) - MIN_SPEECH_FRAMES + 1):
        if np.all(active[i:i + MIN_SPEECH_FRAMES]):
            return first / sample_rate + i * FRAME_SECONDS

    return start


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    data = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    groups = data.get("groups", [])

    if not groups:
        raise ValueError("No groups found in manifest.")

    groups.sort(
        key=lambda g: (
            float(g["start"]),
            int(g["group_id"])
        )
    )

    seen = set()

    for group in groups:
        path = Path(group["audio_path"])

        if not path.is_absolute():
            path = Path.cwd() / path

        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        if path in seen:
            raise ValueError(f"Duplicate audio file: {path}")

        seen.add(path)
        group["_audio_path"] = path
        group["_tts_duration"] = get_duration(path)

    return groups


def prepare_group_audio(group, speed):
    output = WORK_DIR / (
        f"group_{int(group['group_id']):03d}_prepared.wav"
    )

    filters = []

    if speed > 1.0001:
        filters.append(f"atempo={speed:.8f}")

    filters.extend([
        f"aresample={SAMPLE_RATE}",
        "aformat=sample_fmts=s16:channel_layouts=stereo"
    ])

    run_command([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(group["_audio_path"]),
        "-vn",
        "-af", ",".join(filters),
        "-ac", str(CHANNELS),
        "-ar", str(SAMPLE_RATE),
        str(output)
    ])

    return output


def read_stereo_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (
            wav.getnchannels() != CHANNELS
            or wav.getframerate() != SAMPLE_RATE
            or wav.getsampwidth() != 2
        ):
            raise ValueError(f"Invalid prepared WAV: {path}")

        raw = wav.readframes(wav.getnframes())

    return (
        np.frombuffer(raw, dtype=np.int16)
        .reshape(-1, CHANNELS)
        .astype(np.float32) / 32768.0
    )


def write_stereo_wav(path, audio):
    pcm = (
        np.clip(audio, -1.0, 1.0) * 32767.0
    ).astype(np.int16)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def schedule_groups(groups, total_duration, original):
    placements = []

    for index, group in enumerate(groups):
        group_id = int(group["group_id"])
        original_start = float(group["start"])

        next_start = (
            float(groups[index + 1]["start"])
            if index + 1 < len(groups)
            else total_duration
        )

        if index == 0:
            desired_start = detect_speech_onset(
                original,
                original_start,
                min(float(group["end"]), next_start)
            )
        else:
            desired_start = original_start

        tts_duration = group["_tts_duration"]
        required_duration = tts_duration / MAX_SPEED

        previous_end = (
            placements[-1]["end"]
            if placements
            else 0.0
        )

        if desired_start < previous_end:
            desired_start = previous_end

        available = next_start - desired_start

        if tts_duration > available * MAX_SPEED:
            adjusted_start = next_start - required_duration

            if adjusted_start < previous_end - 0.001:
                raise RuntimeError(
                    f"Group {group_id} cannot fit safely.\n"
                    f"TTS duration: {tts_duration:.2f}s\n"
                    f"Next boundary: {next_start:.2f}s\n"
                    f"Previous group ends: {previous_end:.2f}s\n"
                    f"Required start at {MAX_SPEED}x: "
                    f"{adjusted_start:.2f}s\n"
                    f"Insufficient space between adjacent groups."
                )

            desired_start = max(previous_end, adjusted_start)
            available = next_start - desired_start

        if available <= 0:
            raise RuntimeError(
                f"Group {group_id} has no available time."
            )

        speed = max(1.0, tts_duration / available)

        if speed > MAX_SPEED + 1e-6:
            raise RuntimeError(
                f"Group {group_id} requires {speed:.3f}x speed."
            )

        estimated_end = desired_start + tts_duration / speed

        placement = {
            "group_id": group_id,
            "start": desired_start,
            "end": estimated_end,
            "speed": speed,
            "tts_duration": tts_duration,
            "available": available
        }

        if placements and desired_start < placements[-1]["end"] - 0.001:
            raise RuntimeError(
                f"Scheduling overlap between groups "
                f"{placements[-1]['group_id']} and {group_id}."
            )

        placements.append(placement)

        print(
            f"Group {group_id:03d}: "
            f"start={desired_start:.2f}s | "
            f"TTS={tts_duration:.2f}s | "
            f"available={available:.2f}s | "
            f"speed={speed:.3f}x"
        )

    return placements


def sync_audio():
    if not ORIGINAL_AUDIO.is_file():
        raise FileNotFoundError(ORIGINAL_AUDIO)

    total_duration = get_duration(ORIGINAL_AUDIO)

    original = decode_original_audio(ORIGINAL_AUDIO)
    groups = load_manifest()

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Original duration: {total_duration:.3f}s")
    print(f"Groups loaded: {len(groups)}")

    placements = schedule_groups(
        groups,
        total_duration,
        original
    )

    prepared = []

    for group, placement in zip(groups, placements):
        group_id = placement["group_id"]

        prepared_path = prepare_group_audio(
            group,
            placement["speed"]
        )

        audio = read_stereo_wav(prepared_path)
        actual_duration = len(audio) / SAMPLE_RATE

        available = (
            (placements[groups.index(group) + 1]["start"]
             if groups.index(group) + 1 < len(groups)
             else total_duration)
            - placement["start"]
        )

        if actual_duration > available + 0.05:
            raise RuntimeError(
                f"Group {group_id} exceeds its actual time window."
            )

        prepared.append({
            "group_id": group_id,
            "start_sample": int(
                round(placement["start"] * SAMPLE_RATE)
            ),
            "audio": audio
        })

    output_samples = int(
        math.ceil(total_duration * SAMPLE_RATE)
    )

    mixed = np.zeros(
        (output_samples, CHANNELS),
        dtype=np.float32
    )

    for item in prepared:
        start = item["start_sample"]
        audio = item["audio"]
        end = start + len(audio)

        if end > output_samples:
            raise RuntimeError(
                f"Group {item['group_id']} exceeds output duration."
            )

        mixed[start:end] += audio

    wav_path = WORK_DIR / "dubbed_audio_synced.wav"

    write_stereo_wav(wav_path, mixed)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    run_command([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(wav_path),
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(OUTPUT_PATH)
    ])

    final_duration = get_duration(OUTPUT_PATH)

    if abs(final_duration - total_duration) > 0.15:
        raise RuntimeError(
            f"Output duration mismatch: "
            f"{final_duration:.3f}s vs {total_duration:.3f}s"
        )

    print("\nSynchronization completed.")
    print(f"Output: {OUTPUT_PATH.resolve()}")
    print(f"Duration: {final_duration:.3f}s")

    return OUTPUT_PATH


if __name__ == "__main__":
    sync_audio()
