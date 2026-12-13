
from pathlib import Path

import yt_dlp


def download_video(url: str, output_dir: str = "temp/downloads") -> str:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    options = {
        "format": "bestvideo+bestaudio/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "overwrites": False,
        "continuedl": True
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)

        candidates = []

        if info.get("filepath"):
            candidates.append(Path(info["filepath"]))

        for item in info.get("requested_downloads", []):
            if item.get("filepath"):
                candidates.append(Path(item["filepath"]))

        prepared = Path(ydl.prepare_filename(info))
        candidates.append(prepared)

        candidates.extend([
            prepared.with_suffix(".mp4"),
            prepared.with_suffix(".mkv"),
            prepared.with_suffix(".webm")
        ])

        video_path = next(
            (
                path for path in candidates
                if path.is_file() and path.stat().st_size > 0
            ),
            None
        )

        if video_path is None:
            video_id = info.get("id", "unknown")
            matches = list(output_dir.glob(f"{video_id}.*"))

            video_path = next(
                (
                    path for path in matches
                    if path.is_file() and path.stat().st_size > 0
                ),
                None
            )

        if video_path is None:
            raise FileNotFoundError(
                "yt-dlp completed but the downloaded video "
                "could not be located."
            )

    return str(video_path.resolve())


if __name__ == "__main__":
    url = input("Enter YouTube URL: ").strip()
    print(download_video(url))
