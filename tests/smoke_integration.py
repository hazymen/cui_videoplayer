"""統合スモークテスト: 合成動画 → 比較PNG生成・レンダラー・CLI既定値。

実行: .venv\\Scripts\\python.exe tests\\smoke_integration.py
"""

from __future__ import annotations

import os
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as app  # noqa: E402
from cui_player.renderer import ANSIRenderer  # noqa: E402
from cui_player.pixelart import PixelArtProcessor  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_8bit import make_source_frame  # noqa: E402

FAIL: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(("✅" if ok else "❌"), name, ":", detail)
    if not ok:
        FAIL.append(name)


def build_test_video(path: str) -> None:
    """3秒30fpsの合成動画: キャラ → 雲が動く → 全面赤カット。"""
    vw = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720)
    )
    for i in range(90):
        frame = make_source_frame()
        if i >= 30:
            # 雲を右へ移動(動きシーン)
            cv2.rectangle(frame, (60, 60), (340, 180), (135, 206, 235), -1)
            cv2.ellipse(
                frame, (200 + (i - 30) * 6, 120), (140, 60), 0, 0, 360,
                (240, 245, 250), -1,
            )
        if i >= 60:
            frame[:] = (200, 60, 60)  # 全面赤カット
        vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    vw.release()


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        video = os.path.join(td, "synthetic.mp4")
        build_test_video(video)
        out_dir = os.path.join(td, "out")

        # --- 比較モード(本番コード) ---
        params = dict(app._load_pixelart_params({"pixelart": {
            "grid_w": 160, "grid_h": 90, "palette_max": 24,
        }}))
        rc = app._run_compare(video, "synthetic", 1.5, "8bit", params, out_dir)
        check("比較モード終了コード", rc == 0, f"rc={rc}")
        files = os.listdir(out_dir) if os.path.isdir(out_dir) else []
        check("比較PNG2枚", len(files) == 2, str(files))

        # --- レンダラー: max_grid ---
        # 大きい端末 → 160x90にキャップ
        w, h = ANSIRenderer.fit_size(1280, 720, 400, 100, (160, 90))
        check("グリッド上限(大端末→160x90)", (w, h) == (160, 90), f"{w}x{h}")
        # 小さい端末 → 端末サイズ
        w, h = ANSIRenderer.fit_size(1280, 720, 100, 28, (160, 90))
        check("端末サイズへ(小端末)", w <= 100 and h <= 56, f"{w}x{h}")
        # 4:3ソース → 余白フィット
        w, h = ANSIRenderer.fit_size(1440, 1080, 400, 100, (160, 90))
        check("4:3ソースのフィット", w <= 160 and h <= 90 and h % 2 == 0, f"{w}x{h}")

        # --- レンダラー: ANSI文字列生成 ---
        cap = cv2.VideoCapture(video)
        ok, frame = cap.read()
        cap.release()
        proc = PixelArtProcessor(params=params)
        r = ANSIRenderer(dither=False, pixelart=proc, max_grid=(160, 90))
        s = r.render(frame, 160, 90, 1, 1)
        check(
            "ANSI文字列生成",
            len(s) > 1000 and "\x1b[" in s and "▀" in s,
            f"長さ={len(s)}",
        )
        # none相当(従来描画)との差分確認
        r_none = ANSIRenderer(dither=False, pixelart=None, max_grid=(160, 90))
        s2 = r_none.render(frame, 160, 90, 1, 1)
        check("none描画も動作", len(s2) > 1000, f"長さ={len(s2)}")

        # --- CLI既定値 ---
        args = app.parse_args([])
        check("既定pixelart=8bit", args.pixelart == "8bit", str(args.pixelart))
        check("既定fps=8(config)", args.fps == 8, str(args.fps))
        check("strength廃止", not hasattr(args, "pixelart_strength"), "")
        args2 = app.parse_args(["--pixelart", "none"])
        check("--pixelart none", args2.pixelart == "none", "")
        args3 = app.parse_args(["-v"])
        check("verboseでpixelart有効", args3.pixelart == "8bit", "")
    print()
    if FAIL:
        print("失敗:", FAIL)
        return 1
    print("統合スモーク合格")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
