"""yt-dlpを使い、YouTubeのURLから直接再生可能な映像・音声ソースを取得する。"""

from __future__ import annotations

import os
import tempfile

import yt_dlp

from .ffmpeg_util import get_ffmpeg_exe


def _stream_selector(max_height: int) -> str:
    # 同期再生のため映像+音声の組み合わせを優先する
    return (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"bestvideo+bestaudio/"
        f"best[height<={max_height}]/best"
    )


def _download_selector(max_height: int) -> str:
    # 映像と音声をマージした単一ファイルをダウンロードする
    return (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"bestvideo+bestaudio/"
        f"best[height<={max_height}]/best"
    )


def resolve_av_urls(url: str, max_height: int = 720) -> tuple[str, str, str, float | None]:
    """ストリーミング用の (映像URL, 音声URL, タイトル, 秒数) を返す。

    結合フォーマットしか無い場合は映像URLと音声URLが同じになる。
    """
    opts = {
        "format": _stream_selector(max_height),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    requested = info.get("requested_formats") or [info]
    video_url = requested[0]["url"]
    audio_url = requested[1]["url"] if len(requested) > 1 else requested[0]["url"]
    duration = info.get("duration")
    return video_url, audio_url, info.get("title") or "untitled", duration


def download_video(url: str, max_height: int = 720) -> tuple[str, str, float | None]:
    """映像+音声入りの単一ファイルを一時ディレクトリにダウンロードする。

    Returns:
        (ダウンロードしたファイルパス, タイトル, 秒数)
    """
    dest = tempfile.mkdtemp(prefix="cui_videoplayer_")
    opts = {
        "format": _download_selector(max_height),
        "outtmpl": os.path.join(dest, "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location": get_ffmpeg_exe(),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = ydl.prepare_filename(info)
    duration = info.get("duration")
    return path, info.get("title") or "untitled", duration
