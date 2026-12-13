from pathlib import Path

import ffmpeg

from src.tts import audio_sync

from pipeline.utils import get_duration


def synchronize_audio(paths):
    audio_sync.MANIFEST_PATH = paths["tts_manifest"]
    audio_sync.ORIGINAL_AUDIO = paths["audio"]
    audio_sync.OUTPUT_PATH = paths["dubbed_audio"]
    audio_sync.WORK_DIR = paths["sync_dir"]

    audio_sync.sync_audio()

    if not paths["dubbed_audio"].is_file():
        raise RuntimeError("Synchronized audio was not created.")


def replace_audio(video_path, audio_path, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_output = output_path.with_name(
        output_path.stem + ".tmp.mp4"
    )

    video = ffmpeg.input(str(video_path)).video
    audio = ffmpeg.input(str(audio_path)).audio

    try:
        (
            ffmpeg
            .output(
                video,
                audio,
                str(temporary_output),
                vcodec="copy",
                acodec="copy",
                movflags="+faststart"
            )
            .overwrite_output()
            .run()
        )

        if (
            not temporary_output.is_file()
            or temporary_output.stat().st_size == 0
        ):
            raise RuntimeError("Final video is empty.")

        temporary_output.replace(output_path)

    finally:
        if temporary_output.exists():
            temporary_output.unlink()


def verify_video(video_path, expected_duration):
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError("Final video was not created.")

    info = ffmpeg.probe(str(video_path))

    video_stream = next(
        (
            stream for stream in info["streams"]
            if stream["codec_type"] == "video"
        ),
        None
    )

    audio_stream = next(
        (
            stream for stream in info["streams"]
            if stream["codec_type"] == "audio"
        ),
        None
    )

    if video_stream is None or audio_stream is None:
        raise RuntimeError(
            "Final video is missing an audio or video stream."
        )

    duration = float(info["format"]["duration"])

    if abs(duration - expected_duration) > 3:
        raise RuntimeError(
            f"Duration mismatch: expected {expected_duration:.2f}s, "
            f"got {duration:.2f}s"
        )

    print("\nFinal video verification passed.")
    print(f"Duration: {duration:.2f}s")
    print(f"Video codec: {video_stream.get('codec_name')}")
    print(f"Audio codec: {audio_stream.get('codec_name')}")
    print(
        f"Size: {video_path.stat().st_size / (1024 * 1024):.2f} MB"
    )