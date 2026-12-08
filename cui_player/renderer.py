"""動画フレームをANSIエスケープシーケンス文字列に変換するレンダラー。"""

from __future__ import annotations

import cv2
import numpy as np

from .palette import BG_CODES, FG_CODES, NUM_COLORS, quantize

RESET = "\x1b[0m"
HALF_BLOCK = "▀"  # ▀ (上=前景色, 下=背景色)


class ANSIRenderer:
    """ハーフブロック(▀)で1文字に上下2ピクセルを表現し、256色で描画する。

    各文字行はカーソル絶対位置指定 ``\\x1b[{row};{col}H`` で始まるため、
    毎フレーム同じ位置に上書き出力すれば過去の出力は蓄積されない。

    pixelart に PixelArtProcessor を渡すと、リサイズ後・量子化前に
    ピクセルアート変換を挟む。

    max_grid を渡すと描画グリッドの上限(既定 160x90)を課す。端末が
    上限より小さい場合は端末に合わせたサイズで描画する(そのサイズで
    ピクセルアート変換も行う)。
    """

    def __init__(
        self,
        dither: bool = False,
        pixelart=None,
        max_grid: tuple[int, int] | None = None,
    ) -> None:
        self.dither = dither
        self.pixelart = pixelart
        self.max_grid = max_grid
        # SGRシーケンスを事前生成(フレーム内の文字列生成を高速化)
        self._sgr_pair = [
            [f"\x1b[{FG_CODES[t]};{BG_CODES[b]}m" for b in range(NUM_COLORS)]
            for t in range(NUM_COLORS)
        ]
        self._sgr_bg = [f"\x1b[{BG_CODES[b]}m" for b in range(NUM_COLORS)]

    @staticmethod
    def fit_size(
        video_w: int,
        video_h: int,
        max_cols: int,
        max_rows: int,
        max_grid: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        """アスペクト比を保ち、描画領域に収まるピクセルサイズを返す。

        Args:
            video_w, video_h: 動画のピクセルサイズ。
            max_cols: 描画領域の幅(文字数)。
            max_rows: 描画領域の高さ(文字行数)。1行=縦2ピクセル。
            max_grid: 描画グリッドの上限(幅px, 高さpx)。Noneで上限なし。

        Returns:
            (幅[px], 高さ[px])。高さは偶数に丸められる。
        """
        scale = min(max_cols / video_w, (max_rows * 2) / video_h)
        if max_grid is not None:
            gw, gh = max_grid
            scale = min(scale, gw / video_w, gh / video_h)
        w = max(2, int(video_w * scale))
        h = max(2, int(video_h * scale))
        return w, h - (h % 2)

    def render(
        self,
        frame_bgr: np.ndarray,
        width: int,
        height: int,
        row0: int = 1,
        col0: int = 1,
    ) -> str:
        """BGRフレーム1枚分の描画用文字列を返す。

        Args:
            frame_bgr: OpenCVのBGRフレーム。
            width, height: 出力ピクセルサイズ(heightは偶数)。
            row0, col0: 描画開始位置(1始まりのターミナル座標)。
        """
        # ドット絵のグリッドを作る縮小なので面積平均(INTER_AREA)で行う。
        # 縮小での多段・高品質補間は禁止(ドットのにじみの原因)。
        # 拡大(極小ソース)の場合は最近傍でドットを保つ。
        if frame_bgr.shape[0] > height or frame_bgr.shape[1] > width:
            interp = cv2.INTER_AREA
        else:
            interp = cv2.INTER_NEAREST
        resized = cv2.resize(frame_bgr, (width, height), interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if self.pixelart is not None:
            # 描画グリッド(既定160x90)でピクセルアート変換してから量子化する
            rgb = self.pixelart.process(rgb)
        idx = quantize(rgb, dither=self.dither)

        top = idx[0::2]  # 上ピクセル行(奇数ピクセル行) -> 前景色
        bottom = idx[1::2]  # 下ピクセル行(偶数ピクセル行) -> 背景色

        parts: list[str] = []
        append = parts.append
        sgr_pair = self._sgr_pair
        sgr_bg = self._sgr_bg
        rows, cols = top.shape
        for r in range(rows):
            # 行頭でカーソルを絶対位置に移動(前フレームの同じ行を上書きする)
            append(f"\x1b[{row0 + r};{col0}H")
            cur_t = cur_b = -1
            tr = top[r]
            br = bottom[r]
            for c in range(cols):
                t = int(tr[c])
                b = int(br[c])
                if t != cur_t or b != cur_b:
                    cur_t, cur_b = t, b
                    # 同色の上下ピクセルは背景色+スペースで表現(シーケンス短縮)
                    append(sgr_pair[t][b] if t != b else sgr_bg[b])
                append(HALF_BLOCK if t != b else " ")
        append(RESET)
        return "".join(parts)
