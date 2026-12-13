import argparse
import os
import shutil
import time

from dotenv import load_dotenv

load_dotenv()

from config import OUTPUTS

from pipeline.utils import (
    get_duration,
    get_workspace_paths,
    print_stage
)

from pipeline.ingestion import (
    get_video_info,
    prepare_video,
    prepare_audio,
    get_transcript,
    get_translations
)

from pipeline.tts_pipeline import generate_grouped_speech

from pipeline.output import (
    synchronize_audio,
    replace_audio,
    verify_video
)


def process_video(url):
    started = time.perf_counter()

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is missing from .env")

    info = get_video_info(url)
    video_id = info["id"]

    paths = get_workspace_paths(video_id)

    print("\nAUTOMATED VIDEO DUBBING SYSTEM")
    print("=" * 55)
    print(f"Video ID: {video_id}")
    print(f"Duration: {info.get('duration', 'Unknown')} seconds")
    print(f"Workspace: {paths['workspace'].resolve()}")

    print_stage(1, 7, "DOWNLOADING VIDEO")

    video_path = prepare_video(url, paths)

    if not paths["source_output"].exists():
        shutil.copy2(video_path, paths["source_output"])

    print(f"Source video: {video_path}")

    print_stage(2, 7, "EXTRACTING AUDIO")

    audio_path = prepare_audio(video_path, paths)
    total_duration = get_duration(audio_path)

    print(f"Audio duration: {total_duration:.2f}s")

    print_stage(3, 7, "TRANSCRIBING SPEECH")

    transcript = get_transcript(audio_path, paths)

    print(f"Transcript segments: {len(transcript)}")

    print_stage(4, 7, "TRANSLATING INTO ENGLISH")

    translated = get_translations(
        transcript,
        video_id,
        paths
    )

    print(f"Translated segments: {len(translated)}")

    print_stage(5, 7, "GENERATING GROUPED TTS")

    generated_groups = generate_grouped_speech(
        translated,
        total_duration,
        paths
    )

    print(f"Final TTS groups: {len(generated_groups)}")

    print_stage(6, 7, "SYNCHRONIZING DUBBED AUDIO")

    synchronize_audio(paths)

    print(f"Dubbed audio: {paths['dubbed_audio']}")

    print_stage(7, 7, "CREATING FINAL DUBBED VIDEO")

    replace_audio(
        video_path,
        paths["dubbed_audio"],
        paths["dubbed_video"]
    )

    verify_video(
        paths["dubbed_video"],
        get_duration(video_path)
    )

    print("\n" + "=" * 55)
    print("DUBBING COMPLETED")
    print("=" * 55)
    print(f"Dubbed video: {paths['dubbed_video'].resolve()}")
    print(
        f"Total time: "
        f"{(time.perf_counter() - started) / 60:.2f} minutes"
    )

    return paths["dubbed_video"]


def main():
    parser = argparse.ArgumentParser(
        description="YouTube to English video dubbing system"
    )

    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube video URL"
    )

    args = parser.parse_args()
    url = args.url or input("Enter YouTube URL: ").strip()

    if not url:
        raise ValueError("A YouTube URL is required.")

    process_video(url)


if __name__ == "__main__":
    main()