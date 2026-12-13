
from pathlib import Path

import ffmpeg


MAX_SIZE = 25 * 1024 * 1024
DEFAULT_CHUNK_SECONDS = 600
DEFAULT_OVERLAP_SECONDS = 2


def split_audio(
    audio_path: str,
    output_dir: str = "temp/chunks",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: int = DEFAULT_OVERLAP_SECONDS
) -> list:

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be greater than zero.")

    if overlap_seconds < 0:
        raise ValueError("overlap_seconds cannot be negative.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for old_chunk in output_dir.glob("chunk_*.flac"):
        old_chunk.unlink()

    total_duration = float(
        ffmpeg.probe(str(audio_path))["format"]["duration"]
    )

    if total_duration <= 0:
        raise ValueError("Audio duration is invalid.")

    chunks = []

    def create_chunk(core_start, core_end):
        extract_start = max(0.0, core_start - overlap_seconds)
        extract_end = min(total_duration, core_end)
        duration = extract_end - extract_start

        if duration <= 0:
            raise ValueError("Invalid chunk duration.")

        chunk_path = output_dir / f"chunk_{len(chunks):03d}.flac"

        (
            ffmpeg
            .input(str(audio_path))
            .output(
                str(chunk_path),
                ss=extract_start,
                t=duration,
                ac=1,
                ar=16000,
                acodec="flac"
            )
            .overwrite_output()
            .run(quiet=True)
        )

        if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
            raise RuntimeError(f"Chunk creation failed: {chunk_path}")

        if chunk_path.stat().st_size > MAX_SIZE:
            chunk_path.unlink()

            if core_end - core_start <= 10:
                raise ValueError(
                    f"Unable to reduce chunk below 25 MB: "
                    f"{core_start:.2f}-{core_end:.2f}"
                )

            midpoint = (core_start + core_end) / 2
            create_chunk(core_start, midpoint)
            create_chunk(midpoint, core_end)
            return

        chunks.append({
            "index": len(chunks),
            "path": str(chunk_path.resolve()),
            "start": extract_start,
            "end": extract_end,
            "core_start": core_start,
            "core_end": core_end
        })

        print(
            f"Created chunk {len(chunks):03d}: "
            f"{extract_start:.2f}-{extract_end:.2f}s "
            f"({chunk_path.stat().st_size / (1024 * 1024):.2f} MB)"
        )

    core_start = 0.0

    while core_start < total_duration:
        core_end = min(
            total_duration,
            core_start + chunk_seconds
        )

        create_chunk(core_start, core_end)
        core_start = core_end

    print(f"\nAudio splitting completed.")
    print(f"Duration: {total_duration:.2f}s")
    print(f"Chunks: {len(chunks)}")

    return chunks


if __name__ == "__main__":
    audio_path = input("Enter audio file path: ").strip()
    split_audio(audio_path)
