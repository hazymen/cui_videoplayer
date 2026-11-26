"""Windows waveOut APIをctypesで呼び出す最小限のPCM再生バックエンド。"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


_DWORD_PTR = ctypes.c_size_t


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", wintypes.LPSTR),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", _DWORD_PTR),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", _DWORD_PTR),
    ]


class _MMTIME_SMPTE(ctypes.Structure):
    _fields_ = [
        ("hour", wintypes.BYTE),
        ("min", wintypes.BYTE),
        ("sec", wintypes.BYTE),
        ("frame", wintypes.BYTE),
        ("fps", wintypes.BYTE),
        ("dummy", wintypes.BYTE),
        ("pad", wintypes.BYTE * 2),
    ]


class _MMTIME_U(ctypes.Union):
    _fields_ = [
        ("ms", wintypes.DWORD),
        ("sample", wintypes.DWORD),
        ("cb", wintypes.DWORD),
        ("ticks", wintypes.DWORD),
        ("smpte", _MMTIME_SMPTE),
        ("midi", wintypes.DWORD),
    ]


class MMTIME(ctypes.Structure):
    _fields_ = [("wType", wintypes.WORD), ("u", _MMTIME_U)]


WAVE_FORMAT_PCM = 1
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x00000001
TIME_BYTES = 0x00000004


_winmm = ctypes.WinDLL("winmm")
_winmm.waveOutOpen.argtypes = [
    ctypes.POINTER(wintypes.HANDLE),
    wintypes.UINT,
    ctypes.POINTER(WAVEFORMATEX),
    _DWORD_PTR,
    _DWORD_PTR,
    wintypes.DWORD,
]
_winmm.waveOutOpen.restype = wintypes.UINT
_winmm.waveOutPrepareHeader.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(WAVEHDR),
    wintypes.UINT,
]
_winmm.waveOutPrepareHeader.restype = wintypes.UINT
_winmm.waveOutWrite.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
_winmm.waveOutWrite.restype = wintypes.UINT
_winmm.waveOutUnprepareHeader.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(WAVEHDR),
    wintypes.UINT,
]
_winmm.waveOutUnprepareHeader.restype = wintypes.UINT
_winmm.waveOutReset.argtypes = [wintypes.HANDLE]
_winmm.waveOutReset.restype = wintypes.UINT
_winmm.waveOutClose.argtypes = [wintypes.HANDLE]
_winmm.waveOutClose.restype = wintypes.UINT
_winmm.waveOutPause.argtypes = [wintypes.HANDLE]
_winmm.waveOutPause.restype = wintypes.UINT
_winmm.waveOutRestart.argtypes = [wintypes.HANDLE]
_winmm.waveOutRestart.restype = wintypes.UINT
_winmm.waveOutGetPosition.argtypes = [wintypes.HANDLE, ctypes.POINTER(MMTIME), wintypes.UINT]
_winmm.waveOutGetPosition.restype = wintypes.UINT


class WaveOutPlayer:
    """16bit PCMのバイト列を順次Windowsの音声出力に流す。"""

    # 同時に書き込んでおく WAVEHDR の上限（0.2秒チャンクで 50 = 10秒分）
    _MAX_HEADERS = 50

    def __init__(self, sample_rate: int = 48000, channels: int = 2, bits: int = 16) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.bits = bits
        self._stopped = False
        self._closed = False
        self._lock = threading.Lock()
        self._hwo = wintypes.HANDLE()
        self._last_position = 0.0
        self._headers: list[tuple[WAVEHDR, ctypes.Array[ctypes.c_char]]] = []

        fmt = WAVEFORMATEX()
        fmt.wFormatTag = WAVE_FORMAT_PCM
        fmt.nChannels = channels
        fmt.nSamplesPerSec = sample_rate
        fmt.nAvgBytesPerSec = sample_rate * channels * bits // 8
        fmt.nBlockAlign = channels * bits // 8
        fmt.wBitsPerSample = bits
        fmt.cbSize = 0

        res = _winmm.waveOutOpen(
            ctypes.byref(self._hwo),
            wintypes.UINT(WAVE_MAPPER),
            ctypes.byref(fmt),
            0,
            0,
            0,
        )
        if res != 0:
            raise RuntimeError(f"waveOutOpen failed (MMRESULT={res})")

        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()

    def _cleanup_loop(self) -> None:
        """再生済みの WAVEHDR を解放し続けるバックグラウンドスレッド。"""
        while not self._stopped:
            with self._lock:
                done = [item for item in self._headers if item[0].dwFlags & WHDR_DONE]
                for hdr, _ in done:
                    if not self._closed and self._hwo:
                        _winmm.waveOutUnprepareHeader(
                            self._hwo, ctypes.byref(hdr), ctypes.sizeof(hdr)
                        )
                    self._headers.remove((hdr, _))
            time.sleep(0.01)

    def play_buffer(self, data: bytes) -> None:
        """1チャンクをデバイスに書き込む。ブロックせず、即座に返る。"""
        if not data:
            return
        with self._lock:
            if self._stopped or self._closed:
                return
            # 同時書き込み数の上限に達していたら空きが出るまで待つ
            while (
                len(self._headers) >= self._MAX_HEADERS
                and not self._stopped
                and not self._closed
            ):
                self._lock.release()
                time.sleep(0.001)
                self._lock.acquire()
            if self._stopped or self._closed:
                return

        buf = ctypes.create_string_buffer(data)
        hdr = WAVEHDR()
        hdr.lpData = ctypes.cast(buf, wintypes.LPSTR)
        hdr.dwBufferLength = len(data)
        hdr.dwFlags = 0
        hdr.dwLoops = 0

        with self._lock:
            if self._stopped or self._closed:
                return
            res = _winmm.waveOutPrepareHeader(self._hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
            if res != 0:
                raise RuntimeError(f"waveOutPrepareHeader failed ({res})")
            res = _winmm.waveOutWrite(self._hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
            if res != 0:
                _winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
                raise RuntimeError(f"waveOutWrite failed ({res})")
            self._headers.append((hdr, buf))

    def pause(self) -> None:
        """再生を一時停止する。"""
        with self._lock:
            if self._hwo and not self._closed:
                _winmm.waveOutPause(self._hwo)

    def resume(self) -> None:
        """一時停止を再開する。"""
        with self._lock:
            if self._hwo and not self._closed:
                _winmm.waveOutRestart(self._hwo)

    def position(self) -> float:
        """現在の再生位置を秒数で返す。"""
        with self._lock:
            if self._closed or not self._hwo:
                return 0.0
            mm = MMTIME()
            mm.wType = TIME_BYTES
            res = _winmm.waveOutGetPosition(self._hwo, ctypes.byref(mm), ctypes.sizeof(mm))
            if res != 0:
                return self._last_position
            bytes_per_sec = self.sample_rate * self.channels * self.bits // 8
            if bytes_per_sec <= 0:
                return self._last_position
            pos = mm.u.cb / bytes_per_sec
            if pos < 0.0:
                return self._last_position
            self._last_position = pos
            return pos

    def has_pending(self) -> bool:
        """未再生のバッファがあればTrue。"""
        with self._lock:
            if self._closed or not self._hwo:
                return False
            return any(not (hdr.dwFlags & WHDR_DONE) for hdr, _ in self._headers)

    def stop(self) -> None:
        """再生を停止し、デバイスを解放する。"""
        with self._lock:
            self._stopped = True
            self._last_position = 0.0
            if not self._closed and self._hwo:
                _winmm.waveOutReset(self._hwo)
                for hdr, _buf in list(self._headers):
                    _winmm.waveOutUnprepareHeader(
                        self._hwo, ctypes.byref(hdr), ctypes.sizeof(hdr)
                    )
                self._headers.clear()
                _winmm.waveOutClose(self._hwo)
                self._hwo = None
                self._closed = True
