"""256色ANSIパレット(xterm 8-bit indexed)と、RGB画像からパレットへの高速量子化。"""

from __future__ import annotations

import numpy as np

# xterm 256色パレット
#   0..15   : 標準16色
#   16..231 : 6×6×6 色立方体 (216色)
#   232..255: グレースケール24色

# 標準16色のRGB値
_STANDARD_COLORS: list[tuple[int, int, int]] = [
    (0, 0, 0),
    (205, 0, 0),
    (0, 205, 0),
    (205, 205, 0),
    (0, 0, 238),
    (205, 0, 205),
    (0, 205, 205),
    (229, 229, 229),
    (127, 127, 127),
    (255, 0, 0),
    (0, 255, 0),
    (255, 255, 0),
    (92, 92, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 255),
]

# 6×6×6 色立方体のレベル
_CUBE_LEVELS = [0, 95, 135, 175, 215, 255]


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB を CIE Lab に変換する（numpy ベクトル化）。"""
    srgb = rgb.astype(np.float32) / 255.0
    # sRGB 逆ガンマ補正
    mask = srgb <= 0.04045
    linear = np.where(mask, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    # D65 XYZ
    x = (
        linear[..., 0] * 0.4124564
        + linear[..., 1] * 0.3575761
        + linear[..., 2] * 0.1804375
    )
    y = (
        linear[..., 0] * 0.2126729
        + linear[..., 1] * 0.7151522
        + linear[..., 2] * 0.0721750
    )
    z = (
        linear[..., 0] * 0.0193339
        + linear[..., 1] * 0.1191920
        + linear[..., 2] * 0.9503041
    )

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    lab_l = 116.0 * f(y) - 16.0
    lab_a = 500.0 * (f(x) - f(y))
    lab_b = 200.0 * (f(y) - f(z))
    return np.stack([lab_l, lab_a, lab_b], axis=-1)


def _build_palette() -> tuple[np.ndarray, np.ndarray, list[int], list[str], list[str]]:
    colors: list[tuple[int, int, int]] = []
    xterm_codes: list[int] = []

    # 標準16色
    colors.extend(_STANDARD_COLORS)
    xterm_codes.extend(range(16))

    # 6×6×6 色立方体
    for r in _CUBE_LEVELS:
        for g in _CUBE_LEVELS:
            for b in _CUBE_LEVELS:
                colors.append((r, g, b))
    for r in range(6):
        for g in range(6):
            for b in range(6):
                xterm_codes.append(16 + 36 * r + 6 * g + b)

    # グレー24色
    for i in range(24):
        v = 8 + 10 * i
        colors.append((v, v, v))
        xterm_codes.append(232 + i)

    rgb_arr = np.array(colors, dtype=np.float32)
    lab_arr = _rgb_to_lab(rgb_arr)
    fg_codes = [f"38;5;{c}" for c in xterm_codes]
    bg_codes = [f"48;5;{c}" for c in xterm_codes]
    return rgb_arr, lab_arr, xterm_codes, fg_codes, bg_codes


PALETTE_RGB, PALETTE_LAB, XT_CODES, FG_CODES, BG_CODES = _build_palette()
NUM_COLORS = len(PALETTE_RGB)

# 淡い色・暗い色でも色相を保持するための閾値。
# Lab a,b 平面での距離(彩度)がこれを超えるピクセルは、中間グレーへの
# マッピングを抑制し、色相を残した cube 色を優先する。
# 閾値は輝度依存: 暗い色(Lが低い)ほど低い彩度でもグレーを禁止する。
# xtermパレットは「暗い彩度色」(暗い暖色の壁・影など)の候補がほぼ
# 灰色しか持たないため、一律閾値では薄暗い映像の暗い彩度色が
# 灰色に置き換わってしまう。ドット絵の「影は色相シフト」にならい、
# 暗い彩度色は最も近い色付きパレットへ寄せる。
_GRAY_SUPPRESS_CHROM = 8.0
_GRAY_SUPPRESS_CHROM_DARK = 5.5  # 暗い色(L*≈0)での閾値
_GRAY_SUPPRESS_DARK_L = 150.0  # このuint8 Lab L以上は通常閾値
_GRAY_SUPPRESS_L_MIN = 64.0  # uint8 Lab Lがこれ以下(≈L*25)の色は黒・灰色を許可


def _gray_suppress_threshold(lab_l: np.ndarray) -> np.ndarray:
    """輝度に応じたグレー抑制閾値を返す(明るい色は8.0、暗い色は4.5)。"""
    frac = np.clip(
        (_GRAY_SUPPRESS_DARK_L - lab_l) / _GRAY_SUPPRESS_DARK_L, 0.0, 1.0
    )
    return (
        _GRAY_SUPPRESS_CHROM
        - (_GRAY_SUPPRESS_CHROM - _GRAY_SUPPRESS_CHROM_DARK) * frac
    )

# 4x4 Bayer マトリクス(順序付きディザリング用)
_BAYER4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=np.float32,
)

# 3D LUT: RGB空間を 32×32×32 の格子に分割し、各格子点の Lab 最寄り色を事前計算。
# 実行時はビットシフトと配列参照のみで量子化でき、フル Lab 距離計算より
# 約 400 倍高速（280x160 で 120ms → 0.3ms 程度）。
_LUT_SIZE = 32


def _apply_gray_suppression(
    dist: np.ndarray, lab: np.ndarray
) -> np.ndarray:
    """Lab 彩度が輝度依存閾値を超える色に対し、無彩色(黒・グレー)への距離を inf にする。

    暗い色ほど低彩度でも無彩色を禁止する(薄暗い映像の暗い彩度色が
    灰色に置き換わるのを防ぐ)。彩度のある暗色は飽和した暗いcube色へ
    色相シフトしてマッピングされる(ドット絵の「影は色相シフト」技法)。
    無彩色の暗色は彩度が閾値を下回るため黒・グレー利用は妨げられない。
    """
    # 無彩色判定は8.0まで許容する: OpenCVの8bit Labは暗いグレーでも
    # 丸め誤差で a,b が±5前後の値を持つため、閾値5.0では抑制対象から
    # 漏れて色相を吸い込んでしまう。cube色の最も低彩度な色相付き候補は
    # 彩度がこれより十分大きいため誤判定はない
    gray_mask = np.hypot(PALETTE_LAB[:, 1], PALETTE_LAB[:, 2]) < 8.0
    if not np.any(gray_mask):
        return dist
    chrom = np.hypot(lab[..., 1], lab[..., 2])
    suppress = chrom > _gray_suppress_threshold(lab[..., 0])
    # ごく暗い色(L<25)は抑制の対象外: 輪郭の統一暗色(26,20,28)のような
    # ほぼ黒の色はわずかなchromaで抑制に掛かり、中間の茶色に押し上げ
    # られていた(輪郭が全体で茶色く濁る原因)。ごく暗い色は黒へ落とす
    suppress &= lab[..., 0] > _GRAY_SUPPRESS_L_MIN
    if not np.any(suppress):
        return dist
    dist[..., gray_mask] = np.where(
        suppress[..., np.newaxis],
        np.inf,
        dist[..., gray_mask],
    )
    return dist


def _build_lut() -> np.ndarray:
    """32×32×32 の RGB → パレットインデックス LUT を構築する。"""
    step = 256 // _LUT_SIZE
    half = step // 2
    r = np.arange(_LUT_SIZE) * step + half
    g = np.arange(_LUT_SIZE) * step + half
    b = np.arange(_LUT_SIZE) * step + half
    R, G, B = np.meshgrid(r, g, b, indexing="ij")
    rgb_grid = np.stack([R, G, B], axis=-1).astype(np.uint8)
    lab_grid = _rgb_to_lab(rgb_grid)
    dist = ((lab_grid[..., np.newaxis, :] - PALETTE_LAB) ** 2).sum(axis=-1)
    dist = _apply_gray_suppression(dist, lab_grid)
    return dist.argmin(axis=-1).astype(np.uint8)


_LUT = _build_lut()


def quantize(pixels_rgb: np.ndarray, dither: bool = False, strength: float = 48.0) -> np.ndarray:
    """RGB画像を256色パレットのインデックス画像(0..255)に変換する。

    Args:
        pixels_rgb: (H, W, 3) uint8 のRGB画像。
        dither: 順序付きディザリングを適用するか。
            ON の場合は精度重視のフル Lab 計算にフォールバックする。
        strength: ディザリングの強さ(しきい値の振幅)。

    Returns:
        (H, W) uint8 のパレットインデックス画像。値域は 0..255。
    """
    p = pixels_rgb.astype(np.float32)
    if dither:
        h, w = p.shape[:2]
        threshold = (_BAYER4 / 16.0 - 0.5) * strength
        tiled = np.tile(threshold, ((h + 3) // 4, (w + 3) // 4))[:h, :w, np.newaxis]
        p = np.clip(p + tiled, 0.0, 255.0)
        # ディザリング時はフル Lab 計算で精度を確保
        p_lab = _rgb_to_lab(p)
        dist = ((p_lab[..., np.newaxis, :] - PALETTE_LAB) ** 2).sum(axis=-1)
        dist = _apply_gray_suppression(dist, p_lab)
        return dist.argmin(axis=-1).astype(np.uint8)

    # 高速経路: 3D LUT 参照 (pixels_rgb は uint8 のままシフトする)
    return _LUT[pixels_rgb[..., 0] >> 3, pixels_rgb[..., 1] >> 3, pixels_rgb[..., 2] >> 3]
