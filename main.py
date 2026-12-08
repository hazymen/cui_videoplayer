"""指定したURLのYouTube動画をCUI(ANSIエスケープシーケンス)上で描画・再生するアプリ。"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import traceback

_BOOTSTRAP_FLAG = "CUI_VIDEOPLAYER_BOOTSTRAPPED"


def _owns_console() -> bool:
    """このプロセス専用のコンソールか(=エクスプローラーからのダブルクリック起動か)を判定する。"""
    if os.name != "nt":
        return False
    try:
        import ctypes

        buf = (ctypes.c_ulong * 16)()
        count = ctypes.windll.kernel32.GetConsoleProcessList(buf, 16)
        return 0 < count <= 1
    except Exception:
        return False


def _pause_if_standalone() -> None:
    """専用コンソールで起動された場合だけ、ウィンドウがすぐ閉じないようキー入力を待つ。"""
    if not sys.stdin.isatty() or not _owns_console():
        return
    try:
        input("\nEnterキーを押すと終了します...")
    except (EOFError, KeyboardInterrupt):
        pass


def _relaunch_in_venv() -> None:
    """venv外のPythonで起動された場合、プロジェクトのvenvのPythonで再起動する。

    エクスプローラーからのダブルクリック起動ではファイル関連付けのPythonが使われ、
    依存パッケージが無くて即終了してしまうため、ここでvenvに付け替える。
    """
    if getattr(sys, "frozen", False):
        return
    if os.environ.get(_BOOTSTRAP_FLAG):
        return
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_python = os.path.join(script_dir, ".venv", "Scripts", "python.exe")
    if not os.path.exists(venv_python):
        return
    if os.path.realpath(sys.executable) == os.path.realpath(venv_python):
        return
    os.environ[_BOOTSTRAP_FLAG] = "1"
    code = subprocess.call([venv_python, os.path.abspath(__file__), *sys.argv[1:]])
    # 子プロセス終了後にここで待機し、メッセージを読めるようにしてから閉じる
    _pause_if_standalone()
    raise SystemExit(code)


_relaunch_in_venv()

try:
    import cv2
    import numpy as np

    from cui_player.player import Player, enable_virtual_terminal
    from cui_player.palette import PALETTE_RGB, quantize
    from cui_player.pixelart import DEFAULT_PARAMS, PixelArtProcessor
    from cui_player.renderer import ANSIRenderer
    from cui_player.evaluate import (
        evaluate_frame,
        format_report,
        save_comparison_pngs,
    )
    from cui_player.youtube import download_video, resolve_av_urls
except ImportError:
    traceback.print_exc()
    print("\n依存パッケージを読み込めませんでした。次を実行してください:")
    print("  python -m venv .venv")
    print("  .venv\\Scripts\\python.exe -m pip install -r requirements.txt")
    _pause_if_standalone()
    raise SystemExit(1)


def _setup_stdout() -> None:
    """ハーフブロック文字'▀'を出すためstdoutをUTF-8に設定する。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _prompt_url() -> str | None:
    """起動時にURLを対話的に訪ねる。空入力や中断時はNoneを返す。"""
    try:
        return input("YouTubeのURLを入力してください: ").strip() or None
    except (EOFError, KeyboardInterrupt):
        return None


# 既定のレトロ音声プリセット。config.json の retro_presets で上書き・拡張可能。
_DEFAULT_RETRO_PRESETS: dict[str, dict[str, int]] = {
    "none": {"sample_rate": 48000, "channels": 2, "bits": 16},
    "ps2": {"sample_rate": 48000, "channels": 2, "bits": 16},
    "ps1": {"sample_rate": 22050, "channels": 2, "bits": 16},
    "famicom": {"sample_rate": 11025, "channels": 1, "bits": 8},
}


def _load_config() -> dict:
    """実行ファイル( exe横優先 )またはスクリプト直下の config.json を読み込む。存在しなくても空dictを返す。"""
    if getattr(sys, "frozen", False):
        base_dirs = [os.path.dirname(sys.executable), os.path.dirname(os.path.abspath(__file__))]
    else:
        base_dirs = [os.path.dirname(os.path.abspath(__file__))]
    for config_path in (os.path.join(d, "config.json") for d in base_dirs):
        if not os.path.exists(config_path):
            continue
        try:
            # utf-8-sig で BOM 付きファイルにも対応
            with open(config_path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception as e:
            print(f"警告: config.json の読み込みに失敗しました: {e}", file=sys.stderr)
            return {}
    return {}


def _validate_preset(name: str, params: object) -> bool:
    """レトロプリセットのパラメータが有効かチェックする。"""
    if not isinstance(params, dict):
        print(
            f"警告: retro_presets['{name}'] は辞書である必要があります。無視します。",
            file=sys.stderr,
        )
        return False
    required = {"sample_rate", "channels", "bits"}
    if not required.issubset(params.keys()):
        print(
            f"警告: retro_presets['{name}'] に {required} が必要です。無視します。",
            file=sys.stderr,
        )
        return False
    for key in required:
        val = params.get(key)
        if not isinstance(val, int) or val <= 0:
            print(
                f"警告: retro_presets['{name}'].{key} は正の整数である必要があります。無視します。",
                file=sys.stderr,
            )
            return False
    if params["bits"] not in (8, 16):
        print(
            f"警告: retro_presets['{name}'].bits は 8 または 16 である必要があります。無視します。",
            file=sys.stderr,
        )
        return False
    if params["channels"] not in (1, 2):
        print(
            f"警告: retro_presets['{name}'].channels は 1 または 2 である必要があります。無視します。",
            file=sys.stderr,
        )
        return False
    if params["sample_rate"] > 192000:
        print(
            f"警告: retro_presets['{name}'].sample_rate が大きすぎます。無視します。",
            file=sys.stderr,
        )
        return False
    return True


def _load_retro_presets(config: dict) -> dict[str, dict[str, int]]:
    """既定プリセットと config.json の retro_presets をマージする。"""
    presets = dict(_DEFAULT_RETRO_PRESETS)
    custom = config.get("retro_presets")
    if not isinstance(custom, dict):
        if custom is not None:
            print(
                "警告: config.json の retro_presets は辞書である必要があります。無視します。",
                file=sys.stderr,
            )
        return presets
    for name, params in custom.items():
        if not isinstance(name, str) or not name:
            print(f"警告: retro_presets のキー '{name}' は無効です。無視します。", file=sys.stderr)
            continue
        if _validate_preset(name, params):
            presets[name] = {"sample_rate": params["sample_rate"], "channels": params["channels"], "bits": params["bits"]}
    return presets


# config.json の "defaults" セクションで変更できるCLI既定値。
# (キー, 型, 検証) の順。型は "int" / "float" / "bool" / "str" / "path"。
_DEFAULT_SPEC: dict[str, tuple[str, object]] = {
    "quality": ("int", (1, 4320)),          # 最大解像度(高さpx)
    "fps": ("float_or_null", (1.0, 240.0)),  # 再生fps(None=動画メタデータ)
    "dither": ("bool", None),
    "download": ("bool", None),
    "no_audio": ("bool", None),
    "verbose": ("bool", None),
    "duration": ("float_or_null", (0.1, 86400.0)),
    "out": ("path", None),                   # --compare-frame のPNG出力先
    "compare_frame": ("float_or_null", (0.0, 86400.0)),  # None=通常再生
    "evaluate_frame": ("float_or_null", (0.0, 86400.0)),  # None=通常再生
    "default_pixelart": ("enum", ("none", "8bit")),
    "default_retro_audio": ("str", None),
}

# 組み込み既定値(defaults セクションや旧キーが無い場合)
_BUILTIN_DEFAULTS: dict[str, object] = {
    "quality": 720,
    "fps": None,
    "dither": False,
    "download": False,
    "no_audio": False,
    "verbose": False,
    "duration": None,
    "out": ".",
    "compare_frame": None,
    "evaluate_frame": None,
    "default_pixelart": "8bit",
    "default_retro_audio": "none",
}


def _valid_default(key: str, val: object, kind: str, spec: object) -> bool:
    """defaults の1値が妥当か検証する。"""
    if kind == "bool":
        return isinstance(val, bool)
    if kind in ("int", "float", "float_or_null"):
        if val is None:
            return kind.endswith("_or_null")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        low, high = spec  # type: ignore[misc]
        return low <= float(val) <= high
    if kind == "enum":
        return isinstance(val, str) and val in spec  # type: ignore[operator]
    if kind == "str":
        return isinstance(val, str)
    if kind == "path":
        return isinstance(val, str) and len(val) > 0
    return False


def _load_cli_defaults(config: dict) -> dict[str, object]:
    """config.json の "defaults" セクションを読み、検証済みの既定値辞書を返す。

    旧来のトップレベルキー(default_pixelart / default_retro_audio)も
    後方互換で読み取る。"defaults" が優先される。
    不正な値は警告して組み込み既定にフォールバックする。
    """
    result = dict(_BUILTIN_DEFAULTS)
    custom = config.get("defaults")
    if custom is not None and not isinstance(custom, dict):
        print(
            "警告: config.json の defaults は辞書である必要があります。無視します。",
            file=sys.stderr,
        )
        custom = None
    custom = custom or {}

    for key, (kind, spec) in _DEFAULT_SPEC.items():
        # 優先順: defaults セクション → 旧トップレベルキー → 組み込み既定
        if key in custom:
            val = custom[key]
            src = f"defaults.{key}"
        elif key in ("default_pixelart", "default_retro_audio") and key in config:
            val = config[key]
            src = key
        else:
            continue
        if _valid_default(key, val, kind, spec):
            if kind == "int":
                val = int(val)
            elif kind in ("float", "float_or_null") and val is not None:
                val = float(val)
            result[key] = val
        else:
            print(
                f"警告: config.json の {src}={val!r} は無効です。"
                f"既定値 {result[key]!r} を使用します。",
                file=sys.stderr,
            )

    # defaults セクションの不明キーも警告しておく(タイプミス検知)
    for key in custom:
        if key not in _DEFAULT_SPEC:
            print(
                f"警告: config.json の defaults['{key}'] は不明なキーです。無視します。",
                file=sys.stderr,
            )
    return result


# ピクセルアート詳細パラメータの設定可能範囲 (config.json の "pixelart" セクション)
_PIXELART_PARAM_RANGES: dict[str, tuple[float, float]] = {
    "grid_w": (64.0, 320.0),
    "grid_h": (36.0, 180.0),
    "palette_max": (4.0, 64.0),
    "merge_tol": (0.0, 60.0),
    "min_region_px": (0.0, 200.0),
    "shadow_luma": (0.3, 0.8),
    "shadow_min_area": (0.0, 200.0),
    "highlight_min_area": (0.0, 400.0),
    "cut_threshold": (0.2, 0.9),
    "novel_frames": (1.0, 10.0),
}


def _load_pixelart_params(config: dict) -> dict[str, float]:
    """config.json の "pixelart" セクションを読み、検証済みのパラメータ辞書を返す。"""
    params: dict[str, float] = {}
    custom = config.get("pixelart")
    if custom is None:
        return params
    if not isinstance(custom, dict):
        print(
            "警告: config.json の pixelart は辞書である必要があります。無視します。",
            file=sys.stderr,
        )
        return params
    for key, val in custom.items():
        if key not in DEFAULT_PARAMS:
            print(
                f"警告: pixelart['{key}'] は不明なパラメータです。無視します。",
                file=sys.stderr,
            )
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            print(
                f"警告: pixelart['{key}'] は数値である必要があります。無視します。",
                file=sys.stderr,
            )
            continue
        low, high = _PIXELART_PARAM_RANGES[key]
        if not (low <= float(val) <= high):
            print(
                f"警告: pixelart['{key}'] は {low}..{high} の範囲で指定してください。無視します。",
                file=sys.stderr,
            )
            continue
        params[key] = float(val)
    return params


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config = _load_config()
    d = _load_cli_defaults(config)
    retro_presets = _load_retro_presets(config)
    default_retro = str(d["default_retro_audio"])
    if default_retro not in retro_presets:
        print(
            f"警告: config.json の default_retro_audio='{default_retro}' は無効です。"
            "'none' を使用します。",
            file=sys.stderr,
        )
        default_retro = "none"
    pixelart_params = _load_pixelart_params(config)
    default_pixelart = str(d["default_pixelart"])

    p = argparse.ArgumentParser(
        description="YouTube動画をCUI上に256色ANSIで描画・再生する"
    )
    p.add_argument(
        "url", nargs="?", help="YouTube動画のURL(省略時は起動後に入力を求める)"
    )
    p.add_argument(
        "--quality",
        type=int,
        default=d["quality"],
        help=f"最大解像度(高さpx)。既定: {d['quality']} (config.json で変更可)",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=d["fps"],
        help=(
            "再生fpsの上書き。"
            f"既定: {d['fps']} (config.json の defaults.fps で変更可。null=動画メタデータ)"
        ),
    )
    p.add_argument(
        "--dither",
        action=argparse.BooleanOptionalAction,
        default=d["dither"],
        help=(
            "順序付きディザリングの有効/無効。"
            f"既定: {d['dither']} (config.json で変更可)"
        ),
    )
    p.add_argument(
        "--pixelart",
        choices=["none", "8bit"],
        default=default_pixelart,
        help=(
            "ピクセルアート変換のスタイル。'8bit'=8bitイラスト風"
            "(1ドット輪郭・ベタ塗り・シーンパレット、既定)。"
            "'none' で従来の描画(縮小+減色のみ)に戻る。"
            f"既定: {default_pixelart} (config.json で変更可)"
        ),
    )
    p.add_argument(
        "--compare-frame",
        type=float,
        default=d["compare_frame"],
        metavar="SEC",
        help=(
            "検証用: 指定時刻(秒)のフレームを「従来描画」「ピクセルアート描画」の"
            "2種類のPNGとして保存して終了する。"
            f"既定: {d['compare_frame']} (config.json で変更可。null=通常再生)"
        ),
    )
    p.add_argument(
        "--evaluate-frame",
        type=float,
        default=d["evaluate_frame"],
        metavar="SEC",
        help=(
            "検証用: 指定時刻(秒)の元フレームと変換後フレームを比較し、"
            "評価レポート(ΔE・色収縮・塗り内模様・輪郭カバー率)と"
            "比較PNG(source / pixelart / side_by_side / outline_overlay /"
            " missing_lineart)を出力して終了する。"
            f"既定: {d['evaluate_frame']} (config.json で変更可。null=通常再生)"
        ),
    )
    p.add_argument(
        "--out",
        default=d["out"],
        help=(
            "--compare-frame のPNG出力先ディレクトリ。"
            f"既定: {d['out']} (config.json で変更可)"
        ),
    )
    p.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=d["download"],
        help=(
            "ストリーミングせず、一時ファイルにダウンロードしてから再生する。"
            f"既定: {d['download']} (config.json で変更可。--no-download で無効化可)"
        ),
    )
    p.add_argument(
        "--duration",
        type=float,
        default=d["duration"],
        help=(
            "指定秒数で自動終了する(動作テスト用)。"
            f"既定: {d['duration']} (config.json で変更可)"
        ),
    )
    # 既存の --no-audio を維持しつつ、config で既定が無効な場合でも
    # --audio で有効に戻せるようにする(相互排他グループ)
    audio_group = p.add_mutually_exclusive_group()
    audio_group.add_argument(
        "--no-audio",
        dest="no_audio",
        action="store_true",
        default=d["no_audio"],
        help=(
            "音声を無効化して映像のみを再生する。"
            f"既定: {d['no_audio']} (config.json で変更可。--audio で上書き可)"
        ),
    )
    audio_group.add_argument(
        "--audio",
        dest="no_audio",
        action="store_false",
        help="音声を有効化する(config の既定が無効な場合の上書き用)",
    )
    p.add_argument(
        "--retro-audio",
        choices=list(retro_presets.keys()),
        default=default_retro,
        help=(
            "レトロ風音声処理。サンプリングレート/ビット深度を下げて"
            "軽量化・チップチューン風音質にする。"
            f"既定: {default_retro} (config.json で変更可)"
        ),
    )
    p.add_argument(
        "--verbose",
        "-v",
        action=argparse.BooleanOptionalAction,
        default=d["verbose"],
        help=(
            "詳細な動作ログを標準エラー出力に表示する。"
            f"既定: {d['verbose']} (config.json で変更可。--no-verbose で無効化可)"
        ),
    )
    args = p.parse_args(argv)
    args.retro_presets = retro_presets
    args.pixelart_params = pixelart_params
    return args


def _save_quantized_png(rgb: np.ndarray, path: str) -> None:
    """RGB画像を256色パレットへ量子化した実際の表示色でPNG保存する。

    cv2.imwrite はWindowsで非ASCIIパスに対応しないため、imencode + open で書く。
    """
    idx = quantize(rgb)
    out = PALETTE_RGB[idx].astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"PNGエンコードに失敗しました: {path}")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _run_compare(
    source: str,
    title: str,
    target_sec: float,
    style: str,
    params: dict[str, float],
    out_dir: str,
) -> int:
    """指定時刻のフレームを「従来描画」「ピクセルアート描画」でPNG保存する。

    時間的状態(前フレーム参照・パレット)を持つため、目標時刻の約2秒前から
    デコードして状態を本番同様に温めてからキャプチャする。
    """
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        # Player.run() と同様に RuntimeError を投げるとダウンロードへ自動フォールバックする
        raise RuntimeError("映像ソースを開けませんでした")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_dur = 1.0 / fps
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    # 品質設計の基準グリッド(config.json の pixelart.grid_w/grid_h)
    max_grid = (int(params.get("grid_w", 160.0)), int(params.get("grid_h", 90.0)))
    width, height = ANSIRenderer.fit_size(
        video_w, video_h, max_grid[0], max_grid[1] // 2, max_grid
    )

    warmup = 2.0
    start = max(0.0, target_sec - warmup)
    if start > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    proc = PixelArtProcessor(params=params, verbose=True)
    legacy: np.ndarray | None = None
    art: np.ndarray | None = None
    ts = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        legacy = rgb
        art = proc.process(rgb)
        if ts >= target_sec - frame_dur * 0.5:
            break
    cap.release()
    if legacy is None or art is None:
        print("エラー: 指定時刻までフレームを読み込めませんでした", file=sys.stderr)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    safe = re.sub(r"[^\w\-]+", "_", title or "video")[:40] or "video"
    legacy_path = os.path.join(out_dir, f"compare_{safe}_{target_sec:.1f}s_legacy.png")
    art_path = os.path.join(out_dir, f"compare_{safe}_{target_sec:.1f}s_pixelart.png")
    _save_quantized_png(legacy, legacy_path)
    _save_quantized_png(art, art_path)
    print("比較PNGを保存しました:")
    print(f"  従来描画       : {legacy_path}")
    print(f"  ピクセルアート : {art_path}")
    st = proc.last_stats
    print(
        f"変換統計 @ {ts:.2f}s: "
        + " ".join(f"{k}={v}" for k, v in st.items()),
        file=sys.stderr,
    )
    return 0


def _run_evaluate(
    source: str,
    title: str,
    target_sec: float,
    params: dict[str, float],
    out_dir: str,
) -> int:
    """指定時刻の元フレームと変換後フレームを比較し、評価レポートを出す。

    元フレーム(グリッド縮小版)と変換後フレーム(実際の表示色)の差分を
    定量評価(ΔE・色収縮・塗り内模様・輪郭カバー率)し、比較PNG
    (source / pixelart / side_by_side / outline_overlay / missing_lineart)
    を保存する。時間的状態(パレット)を本番同様に温めてから評価する。
    """
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("映像ソースを開けませんでした")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_dur = 1.0 / fps
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    max_grid = (int(params.get("grid_w", 160.0)), int(params.get("grid_h", 90.0)))
    width, height = ANSIRenderer.fit_size(
        video_w, video_h, max_grid[0], max_grid[1] // 2, max_grid
    )

    warmup = 2.0
    start = max(0.0, target_sec - warmup)
    if start > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    proc = PixelArtProcessor(params=params, verbose=True)
    src: np.ndarray | None = None
    art: np.ndarray | None = None
    ts = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        src = rgb
        art = proc.process(rgb)
        if ts >= target_sec - frame_dur * 0.5:
            break
    cap.release()
    if src is None or art is None:
        print("エラー: 指定時刻までフレームを読み込めませんでした", file=sys.stderr)
        return 1

    os.makedirs(out_dir, exist_ok=True)
    safe = re.sub(r"[^\w\-]+", "_", title or "video")[:40] or "video"
    tag = f"{safe}_{target_sec:.1f}s"
    paths = save_comparison_pngs(src, art, out_dir, tag)

    m = evaluate_frame(src, art)
    print()
    print(format_report(m))
    print()
    print("比較PNGを保存しました:")
    for p in paths:
        print(f"  {p}")
    st = proc.last_stats
    print(
        f"変換統計 @ {ts:.2f}s: "
        + " ".join(f"{k}={v}" for k, v in st.items()),
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enable_virtual_terminal()
    _setup_stdout()

    url = args.url
    if not url:
        url = _prompt_url()
        if not url:
            print("\nURLが指定されませんでした。終了します。")
            return 1

    # ピクセルアート変換プロセッサ(noneなら従来描画)
    pixelart = None
    if args.pixelart != "none":
        pixelart = PixelArtProcessor(
            params=args.pixelart_params,
            verbose=args.verbose,
        )
    # 描画グリッド上限は pixelart.grid_w/grid_h(既定 160x90)
    max_grid = (
        int(args.pixelart_params.get("grid_w", 160.0)),
        int(args.pixelart_params.get("grid_h", 90.0)),
    )
    renderer = ANSIRenderer(dither=args.dither, pixelart=pixelart, max_grid=max_grid)

    try:
        if args.download:
            print("ダウンロードしています...")
            source, title, total_duration = download_video(url, args.quality)
            audio_source = None if args.no_audio else source
        else:
            print("ストリームURLを解決しています...")
            video_url, audio_url, title, total_duration = resolve_av_urls(url, args.quality)
            source = video_url
            audio_source = None if args.no_audio else audio_url

        # 静止画比較モード: 1フレームを2スタイルでPNG保存して終了。
        # ストリーミングを開けない場合はダウンロードへ自動フォールバック
        if args.compare_frame is not None:
            try:
                return _run_compare(
                    source,
                    title,
                    max(0.0, args.compare_frame),
                    args.pixelart,
                    args.pixelart_params,
                    args.out,
                )
            except RuntimeError:
                if args.download:
                    raise
                print("ストリーミングを開けないため、ダウンロードして比較します...")
                source, title, total_duration = download_video(url, args.quality)
                return _run_compare(
                    source,
                    title,
                    max(0.0, args.compare_frame),
                    args.pixelart,
                    args.pixelart_params,
                    args.out,
                )

        # 変換評価モード: 元フレームと変換後フレームを比較して定量評価。
        # ストリーミングを開けない場合はダウンロードへ自動フォールバック
        if args.evaluate_frame is not None:
            try:
                return _run_evaluate(
                    source,
                    title,
                    max(0.0, args.evaluate_frame),
                    args.pixelart_params,
                    args.out,
                )
            except RuntimeError:
                if args.download:
                    raise
                print("ストリーミングを開けないため、ダウンロードして評価します...")
                source, title, total_duration = download_video(url, args.quality)
                return _run_evaluate(
                    source,
                    title,
                    max(0.0, args.evaluate_frame),
                    args.pixelart_params,
                    args.out,
                )

        player = Player(
            source,
            title,
            renderer,
            fps=args.fps,
            duration=args.duration,
            total_duration=total_duration,
            audio_source=audio_source,
            verbose=args.verbose,
            retro_audio=args.retro_audio,
            retro_presets=args.retro_presets,
            pixelart=pixelart,
        )
        try:
            frames = player.run()
        except RuntimeError:
            if args.download:
                raise
            # ストリーミングを開けないため、ダウンロードして再生します...
            print("ストリーミングを開けないため、ダウンロードして再生します...")
            source, title, total_duration = download_video(url, args.quality)
            audio_source = None if args.no_audio else source
            frames = Player(
                source,
                title,
                renderer,
                fps=args.fps,
                duration=args.duration,
                total_duration=total_duration,
                audio_source=audio_source,
                verbose=args.verbose,
                retro_audio=args.retro_audio,
                retro_presets=args.retro_presets,
                pixelart=pixelart,
            ).run()
    except KeyboardInterrupt:
        print("\n中断しました。")
        return 130
    except Exception as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    print(f"再生終了: {frames}フレーム描画しました。")
    return 0


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except Exception:
        traceback.print_exc()
    _pause_if_standalone()
    raise SystemExit(exit_code)
