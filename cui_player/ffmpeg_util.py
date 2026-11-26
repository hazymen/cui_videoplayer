"""ffmpeg実行ファイルのパスを取得するユーティリティ。"""

from __future__ import annotations

import shutil


def get_ffmpeg_exe() -> str:
    """imageio-ffmpeg経由、またはPATHからffmpegを探す。"""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe as _get_ffmpeg

        return _get_ffmpeg()
    except Exception:
        pass
    for name in ("ffmpeg.exe", "ffmpeg"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError(
        "ffmpegが見つかりません。'pip install imageio-ffmpeg' を実行するか、"
        "ffmpegをPATHに追加してください。"
    )
