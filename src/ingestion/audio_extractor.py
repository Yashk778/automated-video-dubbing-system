
from pathlib import Path
import ffmpeg


def extract_audio(vid_path: str, output_path: str = "temp/audio.flac") -> str:

    if not Path(vid_path).exists():
        raise FileNotFoundError(f"Video not found: {vid_path}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    (
        ffmpeg
        .input(vid_path)
        .output(
            output_path,
            vn=None,
            ac=1,
            ar=16000,
            acodec="flac"
        )
        .overwrite_output()
        .run()
    )

    return str(Path(output_path).resolve())


if __name__ == "__main__":
    video_path = input("Enter video path: ").strip()
    audio_path = extract_audio(video_path)
    print(f"Audio extracted successfully: {audio_path}")
