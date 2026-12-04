"""
backend/video_crop.py
Ritaglio del video intero per l'analisi (nodo video_crop del grafo, backend/engine.py).

Nei video registrati in sala lo stimolo mostrato al paziente occupa il quadrante in basso a destra.
Per i video caricati interi, l'analisi delle scene e il VLM lavorano sul solo quadrante in basso a destra
(metà larghezza e metà altezza, il 25% dell'area), con lo stesso comando ffmpeg dello strumento croppa-video
usato per preparare i video degli esperimenti. L'audio è copiato senza modifiche e i tempi restano gli stessi
del video intero, quindi trascrizione, timeline e salti nel video valgono per entrambi.

Il video intero resta in video.<ext> (è quello mostrato nella plancia); il ritaglio è salvato in video_crop.mp4.
"""

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

CROP_FILENAME = "video_crop.mp4"

# Quadrante in basso a destra; larghezza e altezza pari (richieste dalla codifica H.264 yuv420p)
CROP_FILTER = "crop=trunc(iw/4)*2:trunc(ih/4)*2:iw-trunc(iw/4)*2:ih-trunc(ih/4)*2"


def ffmpeg_executable() -> str:
    """ffmpeg di sistema se presente, altrimenti quello incluso in imageio-ffmpeg (dipendenza di moviepy)."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def cropped_video_path(work_dir: str) -> Path:
    return Path(work_dir) / CROP_FILENAME


def crop_is_current(video_path: str, crop_path: Path) -> bool:
    """Ritaglio già fatto dopo l'ultimo caricamento del video."""
    return crop_path.exists() and crop_path.stat().st_mtime >= Path(video_path).stat().st_mtime


def crop_video(
    video_path: str,
    crop_path: Path,
    duration: Optional[float] = None,
    on_progress: Optional[Callable[[float], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None
) -> None:
    """Scrive in crop_path il quadrante in basso a destra di video_path (on_progress riceve la frazione da 0 a 1)."""
    tmp_path = crop_path.with_name(crop_path.stem + ".tmp.mp4")
    cmd = [
        ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", CROP_FILTER,
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "copy",
        "-progress", "pipe:1", "-nostats",
        str(tmp_path)
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            if should_stop and should_stop():
                proc.kill()
                proc.wait()
                tmp_path.unlink(missing_ok=True)
                return
            match = re.match(r"out_time_us=(\d+)", line.strip())
            if match and duration and on_progress:
                on_progress(min(1.0, int(match.group(1)) / 1e6 / duration))
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"Ritaglio del video non riuscito: {proc.stderr.read().strip()[-500:]}")
        tmp_path.replace(crop_path)
    finally:
        if proc.poll() is None:
            proc.kill()
        tmp_path.unlink(missing_ok=True)
