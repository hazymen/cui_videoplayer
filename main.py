"""指定したURLのYouTube動画をCUI(ANSIエスケープシーケンス)上で描画・再生するアプリ。"""

from __future__ import annotations

import argparse
import json
import os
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
    from cui_player.player import Player, enable_virtual_terminal
    from cui_player.renderer import ANSIRenderer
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config = _load_config()
    retro_presets = _load_retro_presets(config)
    default_retro = config.get("default_retro_audio", "none")
    if default_retro not in retro_presets:
        print(
            f"警告: config.json の default_retro_audio='{default_retro}' は無効です。"
            "'none' を使用します。",
            file=sys.stderr,
        )
        default_retro = "none"

    p = argparse.ArgumentParser(
        description="YouTube動画をCUI上に256色ANSIで描画・再生する"
    )
    p.add_argument(
        "url", nargs="?", help="YouTube動画のURL(省略時は起動後に入力を求める)"
    )
    p.add_argument(
        "--quality", type=int, default=720, help="最大解像度(高さpx)。既定: 720"
    )
    p.add_argument("--fps", type=float, default=None, help="再生fpsの上書き")
    p.add_argument(
        "--dither",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="順序付きディザリングの有効/無効。既定: 無効(軽量化のため)",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="ストリーミングせず、一時ファイルにダウンロードしてから再生する",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=None,
        help="指定秒数で自動終了する(動作テスト用)",
    )
    p.add_argument(
        "--no-audio",
        action="store_true",
        help="音声を無効にして映像のみを再生する",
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
        action="store_true",
        help="詳細な動作ログを標準エラー出力に表示する",
    )
    args = p.parse_args(argv)
    args.retro_presets = retro_presets
    return args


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

    renderer = ANSIRenderer(dither=args.dither)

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
