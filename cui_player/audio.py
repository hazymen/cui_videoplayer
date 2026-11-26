"""YouTubeの音声ストリームをffmpegでデコードし、Windows waveOutで再生する。"""

from __future__ import annotations

import queue
import subprocess
import threading
import time

from .ffmpeg_util import get_ffmpeg_exe
from .waveout import WaveOutPlayer


class AudioPlayer:
    """音声URLをデコード・再生し、再生位置を秒数で返す。"""

    # 既定出力フォーマット: 48kHz 16bit ステレオ PCM
    SAMPLE_RATE = 48000
    CHANNELS = 2
    BYTES_PER_SAMPLE = 2
    CHUNK_DURATION = 0.2  # 秒
    QUEUE_MAXSIZE = 30  # 約6秒分のバッファ

    def __init__(
        self,
        url: str,
        start_offset: float = 0.0,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        bits: int = BYTES_PER_SAMPLE * 8,
    ) -> None:
        self.url = url
        self._start_offset = start_offset
        self.sample_rate = sample_rate
        self.channels = channels
        self.bits = bits
        self.bytes_per_sample = bits // 8
        self._ffmpeg: subprocess.Popen | None = None
        self._decoder_thread: threading.Thread | None = None
        self._player_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._q: queue.Queue[bytes | None] = queue.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._stop_event = threading.Event()
        self._error: str | None = None
        self._eof = False
        self._start_time: float | None = None
        self._pause_start: float | None = None
        self._paused_total: float = 0.0
        self._position_seen = False
        self._lock = threading.Lock()
        self._stderr_lines: list[str] = []
        self._waveout: WaveOutPlayer | None = None

    @property
    def alive(self) -> bool:
        """再生中、または未再生バッファが残っていればTrue。"""
        if self._stop_event.is_set() or self._error is not None:
            return False
        if self._player_thread is not None and self._player_thread.is_alive():
            return True
        if self._waveout is not None and self._waveout.has_pending():
            return True
        return False

    def _stderr_loop(self) -> None:
        if self._ffmpeg is None or self._ffmpeg.stderr is None:
            return
        try:
            for line in self._ffmpeg.stderr:
                self._stderr_lines.append(line.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass

    def _decode_loop(self) -> None:
        chunk_bytes = int(
            self.sample_rate * self.channels * self.bytes_per_sample * self.CHUNK_DURATION
        )
        try:
            while not self._stop_event.is_set() and self._ffmpeg is not None:
                data = self._ffmpeg.stdout.read(chunk_bytes)
                if not data:
                    self._eof = True
                    break
                while not self._stop_event.is_set():
                    try:
                        self._q.put(data, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self._error = f"デコードエラー: {e}"
        finally:
            # プレイヤースレッドに EOF を通知する。stop フラグはここでは立てず、
            # 明示的な stop() 呼び出し時のみ立てる。そうしないと waveOut バッファに
            # 未再生データが残っていても alive=False になってしまう。
            try:
                self._q.put(None, timeout=1.0)
            except queue.Full:
                pass

    def _play_loop(self) -> None:
        first = True
        try:
            while True:
                try:
                    data = self._q.get(timeout=0.2)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
                if data is None:
                    break
                if self._stop_event.is_set():
                    break
                if first:
                    with self._lock:
                        self._start_time = time.perf_counter()
                    first = False
                self._waveout.play_buffer(data)
        except Exception as e:
            self._error = f"再生エラー: {e}"

    def start(self) -> None:
        """音声デコード・再生を開始する。"""
        ffmpeg = get_ffmpeg_exe()
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            self.url,
        ]
        if self._start_offset > 0:
            cmd.extend(["-ss", str(self._start_offset)])

        # 8bit の場合は unsigned PCM、16bit の場合は signed little-endian
        if self.bits == 8:
            fmt = "u8"
            codec = "pcm_u8"
        else:
            fmt = "s16le"
            codec = "pcm_s16le"

        cmd.extend([
            "-vn",
            "-f",
            fmt,
            "-acodec",
            codec,
            "-ar",
            str(self.sample_rate),
            "-ac",
            str(self.channels),
            "-",
        ])
        self._ffmpeg = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._stderr_thread.start()

        self._waveout = WaveOutPlayer(self.sample_rate, self.channels, self.bits)
        self._decoder_thread = threading.Thread(target=self._decode_loop, daemon=True)
        self._decoder_thread.start()
        self._player_thread = threading.Thread(target=self._play_loop, daemon=True)
        self._player_thread.start()

    def time(self) -> float:
        """現在の再生位置（秒）。再生開始前は0.0。"""
        with self._lock:
            if self._start_time is None:
                return 0.0
            # waveOut の実際の再生位置を優先。少なくとも1回でも正の値を取得できれば、
            # それ以降は位置ベースで返す（時計ベースへのフォールバックによる逆戻りを防ぐ）
            if self._waveout is not None:
                pos = self._waveout.position()
                if pos > 0.0:
                    self._position_seen = True
                if self._position_seen:
                    return pos + self._start_offset
            extra = 0.0
            if self._pause_start is not None:
                extra = time.perf_counter() - self._pause_start
            return (
                time.perf_counter()
                - self._start_time
                - self._paused_total
                - extra
                + self._start_offset
            )

    def set_paused(self, paused: bool) -> None:
        """再生の一時停止・再開。"""
        with self._lock:
            if paused:
                if self._waveout is not None:
                    self._waveout.pause()
                if self._pause_start is None:
                    self._pause_start = time.perf_counter()
            else:
                if self._pause_start is not None:
                    self._paused_total += time.perf_counter() - self._pause_start
                    self._pause_start = None
                if self._waveout is not None:
                    self._waveout.resume()

    def is_eof(self) -> bool:
        """音声ストリームが正常終了（EOF）していればTrue。"""
        return self._eof

    def get_error(self) -> str | None:
        return self._error or (
            "\n".join(self._stderr_lines[-5:]) if self._stderr_lines else None
        )

    def stop(self) -> None:
        """再生を停止し、リソースを解放する。"""
        self._stop_event.set()
        if self._waveout is not None:
            self._waveout.stop()
        if self._ffmpeg is not None:
            try:
                self._ffmpeg.terminate()
                self._ffmpeg.wait(timeout=2)
            except Exception:
                try:
                    self._ffmpeg.kill()
                except Exception:
                    pass
        for t in (self._player_thread, self._decoder_thread, self._stderr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2)
