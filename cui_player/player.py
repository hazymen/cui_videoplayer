"""動画フレームを読み出し、音声に同期してターミナルに連続的に上書き描画するプレイヤー。"""

from __future__ import annotations

import os
import shutil
import sys
import time
import unicodedata

import cv2

from .renderer import ANSIRenderer, RESET

try:  # 音声用依存(sounddevice等)が無くても映像のみで動作できるようにする
    from .audio import AudioPlayer
except Exception:  # pragma: no cover
    AudioPlayer = None  # type: ignore[assignment]

HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
CLEAR_SCREEN = "\x1b[2J"
CURSOR_HOME = "\x1b[H"
DISABLE_WRAP = "\x1b[?7l"  # 自動改行(折り返し)を無効化
ENABLE_WRAP = "\x1b[?7h"


def _char_display_width(ch: str) -> int:
    """1文字のターミナル表示幅を返す(全角=2、それ以外=1)。"""
    w = unicodedata.east_asian_width(ch)
    return 2 if w in ("F", "W") else 1


def _display_width(s: str) -> int:
    """文字列のターミナル表示幅を返す。"""
    return sum(_char_display_width(ch) for ch in s)


def _truncate_to_width(s: str, max_width: int) -> str:
    """表示幅が max_width を超えないように文字列を切り詰める。"""
    width = 0
    out: list[str] = []
    for ch in s:
        cw = _char_display_width(ch)
        if width + cw > max_width:
            break
        out.append(ch)
        width += cw
    return "".join(out)


def enable_virtual_terminal() -> None:
    """WindowsのコンソールでANSIエスケープシーケンス(VT処理)を有効化する。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        handle = ctypes.windll.kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong(0)
        if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def _poll_key() -> str | None:
    """押されたキーを1文字返す。押されていなければNone。Windows専用。

    方向キーは2バイトシーケンスなので、先頭の '\x00'/'\xe0' を読み飛ばして
    スキャンコードから LEFT/RIGHT を返す。Windows Terminal 等で ANSI エスケープ
    シーケンスとして入力される場合も吸収する。
    """
    try:
        import msvcrt

        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()

        # ESC で始まる ANSI シーケンス (\x1b[D / \x1b[C など)
        if ch == "\x1b":
            if not msvcrt.kbhit():
                return ch
            ch2 = msvcrt.getwch()
            if ch2 == "[":
                if not msvcrt.kbhit():
                    return None
                ch3 = msvcrt.getwch()
                if ch3 == "D":
                    return "LEFT"
                if ch3 == "C":
                    return "RIGHT"
            return None

        # Windows 低水準コンソールの2バイトシーケンス
        if ch in ("\x00", "\xe0"):
            # 2バイト目が到着するまで少し待つ（高速ループで2バイト目を見落とすのを防ぐ）
            for _ in range(100):
                if msvcrt.kbhit():
                    sc = msvcrt.getwch()
                    if sc in ("K", "k"):
                        return "LEFT"
                    if sc in ("M", "m"):
                        return "RIGHT"
                    return None
                time.sleep(0.001)
            return None

        return ch
    except Exception:
        pass
    return None


class Player:
    """OpenCVでフレームを読み、音声クロックに同期してANSIレンダラーで描画する。"""

    SEEK_SECONDS = 5.0

    # レトロ風音声プリセット。サンプリングレート低下とビット深度低下で
    # チップチューン/古いゲーム機風の質感を再現し、データ量も削減する。
    _RETRO_PRESETS: dict[str, dict[str, int]] = {
        "none": {"sample_rate": 48000, "channels": 2, "bits": 16},
        "ps2": {"sample_rate": 48000, "channels": 2, "bits": 16},
        "ps1": {"sample_rate": 22050, "channels": 2, "bits": 16},
        "famicom": {"sample_rate": 11025, "channels": 1, "bits": 8},
    }

    def __init__(
        self,
        source: str,
        title: str,
        renderer: ANSIRenderer,
        fps: float | None = None,
        duration: float | None = None,
        total_duration: float | None = None,
        audio_source: str | None = None,
        verbose: bool = False,
        retro_audio: str = "none",
        retro_presets: dict[str, dict[str, int]] | None = None,
        pixelart=None,
    ) -> None:
        self.source = source
        self.title = title
        self.renderer = renderer
        self.fps = fps
        self.duration = duration
        self.total_duration = total_duration
        self.audio_source = audio_source
        self.verbose = verbose
        self.pixelart = pixelart
        self._retro_audio = retro_audio
        self._retro_presets = retro_presets or self._RETRO_PRESETS
        self._retro_params = self._retro_presets.get(
            retro_audio, self._RETRO_PRESETS["none"]
        )

    def _start_audio(self, offset: float = 0.0) -> AudioPlayer | None:
        """音声再生を指定オフセットから開始する。失敗してもNoneを返す。"""
        if not self.audio_source or AudioPlayer is None:
            return None
        try:
            if self.verbose:
                print(f"[verbose] 音声URL: {self.audio_source}", file=sys.stderr)
            audio = AudioPlayer(
                self.audio_source,
                start_offset=offset,
                **self._retro_params,
            )
            audio.start()
            if self.verbose:
                print("[verbose] 音声再生スレッドを開始しました", file=sys.stderr)
            deadline = time.perf_counter() + 5.0
            while (
                audio.alive
                and audio.time() <= offset
                and time.perf_counter() < deadline
            ):
                time.sleep(0.02)
            if not audio.alive:
                err = audio.get_error() if hasattr(audio, "get_error") else None
                if err:
                    print(f"警告: 音声再生が停止しました: {err}", file=sys.stderr)
                else:
                    print(
                        "警告: 音声再生が即座に終了しました。音声なしで続行します。",
                        file=sys.stderr,
                    )
                audio.stop()
                return None
            if self.verbose:
                print(f"[verbose] 音声再生開始 位置={audio.time():.2f}s", file=sys.stderr)
            return audio
        except Exception as e:
            print(f"警告: 音声の再生を開始できませんでした: {e}", file=sys.stderr)
            return None

    def _progress_line(self, rows: int, cols: int, current: float) -> str:
        """ASCII簡易プログレスバーを返す。"""
        inner = max(1, cols - 2)
        total = self.total_duration
        if total and total > 0:
            frac = max(0.0, min(1.0, current / total))
        else:
            frac = 0.0
        filled = int(frac * inner)
        if filled >= inner:
            bar = "=" * inner
        else:
            bar = "=" * filled + ">" + "-" * (inner - filled - 1)
        return f"\x1b[{rows - 1};1H\x1b[2K{RESET}[{bar}]"

    def _status_line(
        self,
        rows: int,
        cols: int,
        frame_no: int,
        elapsed: float,
        paused: bool,
        width: int,
        height: int,
        avg_fps: float,
    ) -> str:
        state = "一時停止中" if paused else "再生中"
        px = width * height
        text = (
            f" {self.title} | {state} | {elapsed:6.1f}s | {width}x{height}={px}px"
            f" | avg{avg_fps:.1f}fps | frame {frame_no}"
            " | [q]終了 [←/→]±5s [space]一時停止"
        )
        # 全角文字を考慮して表示幅で切り詰め、端末幅を超えて折り返すのを防ぐ
        text = _truncate_to_width(text, max(1, cols - 1))
        return f"\x1b[{rows};1H\x1b[2K{RESET}{text}"

    def run(self) -> int:
        """再生ループ。描画したフレーム数を返す。"""
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError("映像ソースを開けませんでした")

        # fps の扱い:
        #   - 明示指定(--fps / config defaults.fps) → 実際の「描画レート」として機能
        #   - 未指定 → 動画メタデータのfpsで従来どおり同期
        #
        # 同期(A/Vズレ防止)と描画レートは分離する:
        #   同期は音声クロック(実時間)と動画の CAP_PROP_POS_MSEC で行い、
        #   映像は常に音声に遅れないよう最新フレームへ追従する。
        #   fps 明示時は「いつ描画するか」だけを 1/fps 間隔に間引き、
        #   デコード(grab)は毎ループ回して破棄判定は元動画fps刻みで行う。
        #   これにより音声は通常速度で流れ、映像は指定fpsでスキップ表示される
        explicit_fps = self.fps is not None and self.fps > 0
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if video_fps <= 0 or video_fps != video_fps:
            video_fps = 30.0
        video_frame_dur = 1.0 / video_fps
        # 同期の破棄判定幅は元動画fps刻み(音声に遅れたフレームを捨てる閾値)
        sync_dur = video_frame_dur
        # 描画間隔(明示fps)。未指定なら描画間引きなし
        draw_interval = 1.0 / float(self.fps) if explicit_fps else 0.0
        # 互換性: 既存コードが frame_dur を参照している箇所のために残す
        frame_dur = video_frame_dur
        fps = video_fps
        video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360

        # 音声の準備(デバイスが無い等で失敗しても映像のみで続行する)
        audio = self._start_audio(0.0)

        out = sys.stdout
        out.write(HIDE_CURSOR + DISABLE_WRAP + CLEAR_SCREEN + CURSOR_HOME)
        out.flush()

        # マスタークロック: 音声が生きていればその再生位置を使い、
        # 無い/終端/障害時はperf_counterベースに滑らかにフォールバックする
        fallback_base = time.perf_counter()

        def now() -> float:
            nonlocal fallback_base
            if audio is not None and audio.alive:
                t = audio.time()
                fallback_base = time.perf_counter() - t  # 障害時の切替を滑らかにする
                return t
            return time.perf_counter() - fallback_base

        frame_no = 0
        paused = False
        pause_begin = 0.0
        last_elapsed = 0.0
        last_width = video_w
        last_height = video_h
        last_term_size: tuple[int, int] = (0, 0)
        render_start_time: float | None = None
        rendered_frames = 0
        # 描画レート制御用: 最後に実際に描画した壁時刻(明示fpsで間引く)
        last_draw_wall: float | None = None
        audio_restart_count = 0
        last_audio_restart_time = -10.0
        MAX_AUDIO_RESTARTS = 3

        def seek(delta: float) -> None:
            """音声・映像を delta 秒だけシークする。"""
            nonlocal audio, cap, fallback_base, frame_no, last_elapsed, last_term_size, last_draw_wall
            total = self.total_duration
            if not total or total <= 0:
                return
            cur = now()
            new_time = max(0.0, min(total, cur + delta))
            if abs(new_time - cur) < 0.1:
                return
            last_term_size = (0, 0)

            # 映像をシーク
            ok = cap.set(cv2.CAP_PROP_POS_MSEC, new_time * 1000.0)
            if not ok or not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, new_time * 1000.0)
            if not cap.isOpened():
                return

            # 音声を新しいオフセットから再開
            if audio is not None:
                audio.stop()
            audio = self._start_audio(new_time)

            # ピクセルアート変換の時間的状態(前フレーム参照)をリセット
            if self.pixelart is not None:
                self.pixelart.reset()

            fallback_base = time.perf_counter() - new_time
            frame_no = int(new_time / video_frame_dur)
            last_elapsed = new_time
            last_term_size = (0, 0)
            last_draw_wall = None  # 描画レート制御をシーク後から仕切り直し
            out.write(CLEAR_SCREEN)
            out.flush()

        try:
            while True:
                if self.duration is not None and now() >= self.duration:
                    break

                # --- 音声の自動再開（稀に途切れた場合の復旧） ---
                if (
                    audio is not None
                    and audio.alive
                    and now() - last_audio_restart_time > 5.0
                ):
                    # 5秒以上正常に再生できていればリトライカウントをリセット
                    audio_restart_count = 0

                if (
                    audio is not None
                    and not audio.alive
                    and not audio.is_eof()
                    and audio_restart_count < MAX_AUDIO_RESTARTS
                ):
                    total = self.total_duration
                    restart_offset = now()
                    if total is None or restart_offset < total - 1.0:
                        audio.stop()
                        audio_restart_count += 1
                        last_audio_restart_time = restart_offset
                        print(
                            f"警告: 音声が途切れました。{restart_offset:.1f}sから再開します。"
                            f"({audio_restart_count}/{MAX_AUDIO_RESTARTS})",
                            file=sys.stderr,
                        )
                        err = audio.get_error()
                        if err:
                            print(f"  音声エラー: {err}", file=sys.stderr)
                        audio = self._start_audio(restart_offset)
                        if audio is None and audio_restart_count >= MAX_AUDIO_RESTARTS:
                            print(
                                "音声の再開に失敗しました。映像のみで続行します。",
                                file=sys.stderr,
                            )

                # --- キー入力 ---
                key = _poll_key()
                if key in ("q", "Q", "\x1b"):
                    break
                if key == " ":
                    if paused:
                        paused = False
                        if audio is not None:
                            audio.set_paused(False)
                        fallback_base += time.perf_counter() - pause_begin  # 停止分を補正
                        last_draw_wall = None  # 描画レート制御を再開時から仕切り直し
                    else:
                        paused = True
                        pause_begin = time.perf_counter()
                        if audio is not None:
                            audio.set_paused(True)
                elif key == "LEFT":
                    seek(-self.SEEK_SECONDS)
                elif key == "RIGHT":
                    seek(self.SEEK_SECONDS)

                cols, rows = shutil.get_terminal_size()
                rows = max(rows, 3)  # 映像 + プログレスバー + 情報行の最低3行

                if paused:
                    # 一時停止中もUIは更新しておく
                    out.write(
                        self._progress_line(rows, cols, last_elapsed)
                    )
                    out.write(
                        self._status_line(
                            rows,
                            cols,
                            frame_no,
                            last_elapsed,
                            paused=True,
                            width=last_width,
                            height=last_height,
                            avg_fps=0.0,
                        )
                    )
                    out.flush()
                    time.sleep(0.05)
                    continue

                # --- 音声クロックに合わせてフレームを同期 ---
                target_ts = now()

                # 次のフレームのタイムスタンプをデコードせずに覗き見る
                if not cap.grab():
                    break
                frame_no += 1
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                frame_ts = (
                    (pos_msec / 1000.0) if pos_msec > 0 else (frame_no * video_frame_dur)
                )

                # 音声より1フレーム以上遅れていれば、このフレームを捨てて
                # 次へ進む(デコードだけして描画しない=音声に遅れない)
                if frame_ts < target_ts - sync_dur:
                    continue

                # フレームが音声より先なら、追いつくまで待機
                if frame_ts > target_ts:
                    time.sleep(frame_ts - target_ts)

                # --- 描画レート制御(明示fps) ---
                # 同期は上で済んだ。ここでは「このフレームを実際に描画するか」を
                # 指定fps間隔で間引くだけ。最後に描画してから 1/fps 秒経って
                # いなければ描画せずに continue する(音声はすでに正しく流れている)
                if draw_interval > 0.0:
                    wall = time.perf_counter()
                    if last_draw_wall is not None:
                        wait = draw_interval - (wall - last_draw_wall)
                        if wait > 0:
                            continue
                    last_draw_wall = wall

                ok, frame = cap.retrieve()
                if not ok:
                    break  # 動画の終端
                current_frame = frame_no
                last_elapsed = frame_ts

                if (cols, rows) != last_term_size:
                    out.write(CLEAR_SCREEN)
                    last_term_size = (cols, rows)
                area_rows = rows - 2  # プログレスバー行と情報行を確保

                width, height = self.renderer.fit_size(video_w, video_h, cols, area_rows)
                last_width = width
                last_height = height
                row0 = 1 + max(0, (area_rows - height // 2) // 2)
                col0 = 1 + max(0, (cols - width) // 2)

                rendered_frames += 1
                if render_start_time is None:
                    render_start_time = time.perf_counter()
                avg_fps = (
                    rendered_frames / (time.perf_counter() - render_start_time)
                    if render_start_time
                    else 0.0
                )

                out.write(self.renderer.render(frame, width, height, row0, col0))
                out.write(self._progress_line(rows, cols, last_elapsed))
                out.write(
                    self._status_line(
                        rows,
                        cols,
                        current_frame,
                        last_elapsed,
                        paused=False,
                        width=width,
                        height=height,
                        avg_fps=avg_fps,
                    )
                )
                out.flush()
        finally:
            if audio is not None:
                audio.stop()
            cap.release()
            out.write(RESET + SHOW_CURSOR + ENABLE_WRAP + CLEAR_SCREEN + CURSOR_HOME)
            out.flush()

        return rendered_frames
