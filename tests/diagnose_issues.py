"""問題診断: 単色支配・塗り内模様・輪郭欠落の発生段階を数値で特定。

合成マルチシーン動画(スローパン+グラデ+ノイズ+カット)で:
  A. パレットの推移と最大色占有率(単色支配の検出)
  B. 凍結画素の「鮮度」: 凍結なしで再計算した値との差分率(スローパンでの陳腐化)
  C. 塗り内の孤立色島(模様の検出)
  D. 線画帯での輪郭の有無(欠落の検出)
実行: .venv\\Scripts\\python.exe tests\\diagnose_issues.py
"""

from __future__ import annotations

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cui_player.pixelart import OUTLINE_RGB, PixelArtProcessor  # noqa: E402
from cui_player.palette import quantize  # noqa: E402

GW, GH = 160, 90


def scene_base(t: float) -> np.ndarray:
    """スローパンする背景(グラデ空+山)+キャラの1280x720フレーム。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # グラデ空(スクロールする雲帯)
    pan = int(t * 60)  # 60px/s のパン(OPで一般的な速度)
    for y in range(0, 480, 4):
        v = 235 - int(y * 0.06)
        img[y : y + 4] = (int(v * 0.55), v, 255)
    # 雲(パンで動く)
    cx = (200 + pan) % 1400 - 100
    cv2.ellipse(img, (cx, 120), (140, 60), 0, 0, 360, (250, 250, 255), -1)
    cv2.ellipse(img, ((cx + 900) % 1400 - 100, 200), (90, 40), 0, 0, 360, (245, 248, 252), -1)
    # 山(茶色のグラデ)
    for y in range(480, 720, 4):
        v = 140 - int((y - 480) * 0.08)
        img[y : y + 4] = (v, int(v * 0.82), int(v * 0.6))
    # キャラ(固定・肌+服+髪)
    cv2.ellipse(img, (640, 300), (180, 200), 0, 0, 360, (40, 40, 90), -1)
    cv2.ellipse(img, (640, 340), (110, 120), 0, 0, 360, (255, 220, 180), -1)
    cv2.ellipse(img, (640, 560), (140, 110), 0, 0, 360, (180, 60, 60), -1)
    dark = (35, 30, 40)
    cv2.ellipse(img, (640, 300), (180, 200), 0, 0, 360, dark, 5)
    cv2.ellipse(img, (640, 340), (110, 120), 0, 0, 360, dark, 4)
    # 口の線(線画)
    cv2.line(img, (625, 400), (660, 400), (120, 80, 70), 2)
    return img


def make_video_frames(n_frames: int = 40, seed0: int = 0):
    """30fpsソース相当のフレーム列(ノイズσ3)。3シーン: パン2シーン+全面青カット。"""
    rng = np.random.default_rng(seed0)
    frames = []
    for i in range(n_frames):
        if i < 15:
            src = scene_base(float(i) / 30.0)
        elif i < 30:
            src = scene_base(float(i) / 30.0 + 5.0)
            src[:, :, 0] = np.clip(src[:, :, 0].astype(np.int32) - 60, 0, 255).astype(np.uint8)  # 夕方っぽく変化
        else:
            src = np.full((720, 1280, 3), (120, 200, 100), dtype=np.uint8)  # 全面緑カット
        src = src.astype(np.float32) + rng.normal(0, 3, src.shape)
        frames.append(np.clip(src, 0, 255).astype(np.uint8))
    return frames


def to_grid(src: np.ndarray) -> np.ndarray:
    return cv2.resize(src, (GW, GH), interpolation=cv2.INTER_AREA)


def main() -> int:
    frames = [to_grid(f) for f in make_video_frames()]
    proc = PixelArtProcessor()

    # 凍結なしで再計算するプロセッサ(参照値)
    proc_nofreeze = PixelArtProcessor()
    # freezeを無効化した参照: 毎フレームresetして前フレーム状態を消す
    outs = []
    raws = []  # 凍結なし出力
    pals = []  # フレーム時点のパレットサイズ
    for i, g in enumerate(frames):
        o = proc.process(g)
        outs.append(o)
        pals.append(0 if proc._pal_rgb is None else len(proc._pal_rgb))
        proc_nofreeze.reset()  # 常に初回フレーム扱い=凍結なし
        raws.append(proc_nofreeze.process(g))

    print("=== A. パレット推移と最大色占有率 ===")
    for i in [0, 5, 10, 14, 16, 20, 29, 32, 39]:
        o = outs[i]
        flat = o.reshape(-1, 3)
        keep = ~(flat == OUTLINE_RGB).all(-1)
        cols, cnts = np.unique(flat[keep], axis=0, return_counts=True)
        order = np.argsort(-cnts)
        top = cnts[order[0]] / max(1, int(keep.sum())) * 100.0
        topc = cols[order[0]]
        ncol = len(cols)
        print(
            f"f{i:02d} 色数={ncol:3d} 最大色={tuple(int(v) for v in topc)}"
            f" 占有率={top:5.1f}% pal={pals[i]}"
        )

    print()
    print("=== B. 凍結画素の陳腐化(凍結なし再計算との差分率) ===")
    for i in [2, 5, 10, 14, 17, 22, 29, 33, 39]:
        d = (outs[i] != raws[i]).mean() * 100.0
        print(f"f{i:02d} 凍結差分率={d:5.1f}%")

    print()
    print("=== C. 塗り内の孤立色島(模様) ===")
    for i in [5, 12, 22, 33]:
        o = outs[i]
        flat = o.reshape(-1, 3)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        lab2 = inv.reshape(GH, GW)
        islands = 0
        for k in range(len(uniq)):
            m = (lab2 == k).astype(np.uint8)
            n, _ = cv2.connectedComponents(m, connectivity=4)
            islands += max(0, n - 1)
        print(f"f{i:02d} 連結成分総数(領域分裂度)={islands}")

    print()
    print("=== D. 線画帯での輪郭有無(口の線 y≈50 x≈78-83) ===")
    for i in [5, 22, 33]:
        o = outs[i]
        band = o[48:53, 74:88]
        n_outline = int(((band == OUTLINE_RGB).all(-1)).sum())
        print(f"f{i:02d} 口の線周辺の輪郭ピクセル数={n_outline} (期待≈5-10)")

    print()
    print("=== E. xterm量子化後の色数(最終表示) ===")
    for i in [5, 22]:
        idx = quantize(outs[i])
        cols = np.unique(idx)
        flat = outs[i].reshape(-1, 3)
        pre = len(np.unique(flat, axis=0))
        print(f"f{i:02d} 変換後色数={pre} → xterm色数={len(cols)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
