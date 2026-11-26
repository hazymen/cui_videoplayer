# CUI Video Player - プロジェクト詳細ドキュメント

YouTube動画をターミナル上にANSIエスケープシーケンスで描画・再生する、Windows向けPython製CUIビデオプレイヤーの開発状況・要件・技術詳細をまとめたドキュメント。

---

## 1. プロジェクト概要

| 項目 | 内容 |
|---|---|
| 対象プラットフォーム | Windows 10以降 (conhost / Windows Terminal) |
| 実行言語 | Python 3.12 (プロジェクトvenvで実行) |
| 描画方式 | 半角ブロック `▀` による256色 (xterm 8-bit indexed) ANSIレンダリング |
| 音声方式 | ffmpegデコード → WinMM waveOut再生 (ctypes直呼び)。レトロ風音声プリセットでサンプリングレート/ビット深度を変更可能 |
| 動画ソース | yt-dlpで解決したYouTubeストリーミングURL、またはダウンロード済みファイル |
| 同期方式 | 音声再生位置(waveOutGetPosition)をマスタークロックとし、フレームタイムスタンプで同期 |

---

## 2. 開発状況

### 2.1 実装済み機能

| 機能 | 状態 | 備考 |
|---|---|---|
| 256色ANSI映像描画 | ✅ 完了 | xterm 256色パレット、CIE Lab 空間で3D LUTによる高速最近傍量子化 |
| 音声再生 (waveOut) | ✅ 完了 | ctypesでWinMM APIを直接呼び出し |
| 音声・映像同期 | ✅ 完了 | フレームタイムスタンプ + 音声実再生位置 |
| プログレスバー | ✅ 完了 | ASCII簡易形式、映像下2行目 |
| 左右矢印キー ±5秒シーク | ✅ 完了 | ストリーミング対応(ベストエフォート) |
| ピクセル数・平均FPS表示 | ✅ 完了 | ステータス行に表示 |
| 一時停止 / 再開 | ✅ 完了 | spaceキー、音声も連動 |
| 音声自動復旧 | ✅ 完了 | watchdogで最大3回再試行 |
| venvブートストラップ | ✅ 完了 | venv外のPythonで起動した場合に自動付け替え |
| URL対話入力 | ✅ 完了 | コマンドライン引数省略時にプロンプト表示 |
| ダウンロードフォールバック | ✅ 完了 | ストリーミング失敗時に自動でダウンロードへ切替 |
| 診断ログ (--verbose) | ✅ 完了 | 音声URL・再生開始状態をstderrへ出力 |
| 色表現の改善 | ✅ 完了 | CIE Lab空間での量子化と中間グレー抑制により、淡い色・暗い色でも色相を保持 |

### 2.2 未実装要件（定義済み・対応待ち）

現時点で未対応の定義済み要件はありません。

### 2.3 主要な設計決定の履歴

| 決定 | 以前 | 現在 | 理由 |
|---|---|---|---|
| 音声バックエンド | simpleaudio | ctypes waveOut | simpleaudioはPython 3.12でMSVC 14.0が必要となりビルド失敗 |
| 色数 | 10色 → 256色 → 64色 → 128色 | 256色 | 3D LUT化で高速化できたため、xterm 256色をフルに使用して品質向上 |
| ディザリング既定値 | ON | OFF | 出力サイズ・CPU負荷の軽量化（ディザありだと約+30%） |
| 同期基準 | `frame_no × frame_dur` | `CAP_PROP_POS_MSEC` | cv2のfpsメタデータが実際と異なる場合に長時間でズレが蓄積するため |
| 音声クロック | perf_counter推定 | `waveOutGetPosition`実測 | MMTIME構造体のサイズ誤り(8byte→12byte)でGetPositionが常に失敗し、壁時計にフォールバックしていたのが音ズレの根本原因 |
| リサイズ補間 | INTER_AREA | INTER_LINEAR | 処理速度優先。ターミナル表示では品質差が小さい |
| ステータス行切り詰め | 文字数ベース | 表示幅ベース | 全角文字で実際の表示幅が端末幅を超え、折り返して出力が蓄積する問題を修正 |

---

## 3. 定義された要件一覧

### 3.1 映像描画

- 半角ブロック `▀` で1文字に上下2ピクセルを表現
- 256色xtermパレット（`38;5;N` / `48;5;N` SGRコード）
- CIE Lab 空間での最近傍量子化。実行時は 32×32×32 の3D LUT参照により高速化
- Bayer 4×4ディザリングはオプション（既定OFF）
- RLE最適化（色変化時のみSGR出力、上下同色は背景色+スペース）
- アスペクト比を維持してターミナル描画領域にフィット
- カーソル絶対位置指定で毎フレーム同一位置に上書き（スクロール防止）

### 3.2 音声

- YouTube音声ストリームをffmpegで48kHz/16bit/stereo PCMにデコード
- Windows waveOut APIで再生
- 実再生位置（`waveOutGetPosition` / `TIME_BYTES`）を音声クロックとして使用
- 音声デバイスやffmpegが無い場合は映像のみへ自動フォールバック
- 一時停止に音声を連動（waveOutPause / waveOutRestart）
- シーク時はffmpegを`-ss`付きで再起動
- 音声異常停止時の自動復旧（watchdog、最大3回、5秒安定でリトライ回数リセット）
- レトロ風音声オプション(`--retro-audio`)でサンプリングレート/ビット深度/モノラル化を変更。これにより音質を古いゲーム機風にしつつ、データ転送量を削減して軽量化

### 3.3 同期

- 音声クロックをマスターとする
- 映像フレームの実際のタイムスタンプ（`CAP_PROP_POS_MSEC`）と音声位置を比較
- 1フレーム以上遅れたフレームはデコード済みでも描画をスキップ
- 映像が先の場合は音声に追いつくまで待機
- 音声終了・障害時はperf_counterベースに滑らかにフォールバック

### 3.4 UI

- 映像下2行をUIに予約:
  - 最終行から2行目: プログレスバー `[====>----]`（ASCII簡易形式）
  - 最終行: ステータス行
- ステータス行の表示内容:
  - タイトル / 再生状態 / 経過秒 / 描画ピクセル数（幅×高さ）/ 平均FPS / フレーム番号 / 操作ガイド
- 全角文字を考慮した表示幅で切り詰め（折り返し防止）
- 再生中はカーソル非表示・端末自動折り返し無効化

### 3.5 操作

| キー | 動作 |
|---|---|
| `q` / `Q` / `ESC` | 終了 |
| `space` | 一時停止 / 再開 |
| `←` | 5秒戻る |
| `→` | 5秒進む |

### 3.6 起動・実行基盤

- URLはコマンドライン引数または起動時プロンプトで入力
- venv外のPythonで起動された場合、venvのPythonで自動再起動
- エクスプローラーからのダブルクリック起動（専用コンソール）では終了時に入力待ちで画面を保持
- ストリーミング失敗時にダウンロードへ自動フォールバック
- ffmpegは`imageio-ffmpeg`パッケージから自動解決

---

## 4. 技術詳細

### 4.1 ファイル構成

```
cui_videoplayer/
├── main.py                     # エントリーポイント・CLI・venvブートストラップ
├── requirements.txt            # 依存パッケージ
├── PROJECT.md                  # 本ドキュメント
└── cui_player/
    ├── __init__.py
    ├── palette.py              # 256色パレット定義・高速3D LUT量子化
    ├── renderer.py             # ANSI半角ブロックレンダラー
    ├── youtube.py              # yt-dlpによるURL解決・ダウンロード
    ├── player.py               # 再生ループ・同期・UI・シーク
    ├── audio.py                # ffmpeg音声デコード・再生スレッド
    ├── waveout.py              # WinMM waveOut ctypesラッパー
    └── ffmpeg_util.py          # ffmpeg実行ファイルパス解決
```

### 4.2 カラーシステム (palette.py)

- **パレット構成（256色）**: xterm 256色そのまま
  - 標準16色
  - 6×6×6 色立方体（216色）
  - グレースケール24色
- **量子化**: sRGB → CIE Lab 変換後、全256色との距離計算による最近傍探索
  - **高速化**: RGB空間を 32×32×32 の格子に分割した3D LUTを構築。実行時はビットシフトと配列参照のみで、280×160画素で約 120ms → 0.3ms に短縮
  - `--dither` 有効時のみ精度重視のフル Lab 計算にフォールバック
- **色相保持（グレー抑制）**: Lab a,b 平面での彩度が閾値（8.0）を超えるピクセルは中間グレー（黒を除く）へのマッピングを抑制し、cube 色を優先
- **ディザリング**: Bayer 4×4マトリクス、強度48（`--dither`で有効化）
- **SGR事前生成**: 256×256 = 65,536個の前景/背景ペア文字列を初期化時に生成

### 4.3 音声システム (audio.py / waveout.py)

```
YouTube音声URL
    │
    ▼
ffmpeg (-i URL -vn -ar 48000 -ac 2 -f s16le -)   ← デコードスレッド
    │
    ▼
queue.Queue (最大30チャンク ≒ 6秒分)
    │
    ▼
WaveOutPlayer.play_buffer()                       ← 再生スレッド
    │
    ▼
WinMM waveOutWrite → サウンドデバイス
```

- チャンク長: 0.2秒（プリセットにより変化。例: 48kHz stereo 16bit = 38,400 bytes/chunk）
- `WaveOutPlayer` は非ブロッキング: チャンクを `waveOutWrite` したら即座に返り、複数 WAVEHDR を管理。完了したヘッダは専用スレッドで `waveOutUnprepareHeader`
- `AudioPlayer` は 8bit/16bit、モノラル/ステレオ、各種サンプリングレートに対応。レトロプリセット時は ffmpeg が低品質 PCM を直接出力
- `waveOutGetPosition(TIME_BYTES)` で実際の再生位置（秒）を取得。取得失敗時は最後に成功した位置を返す
  - **重要**: `MMTIME`構造体はSMPTE共用体を含む12バイト定義が必要。8バイト定義では`waveOutGetPosition`が常に`MMSYSERR_ERROR`を返す
- `AudioPlayer.time()` は位置取得後に `_start_offset` を加算してシーク対応。perf_counter フォールバック時も `_start_offset` を加算
- `AudioPlayer.alive` は再生スレッドの生存に加え、waveOut 未再生バッファの有無も考慮

### 4.4 同期機構 (player.py)

```
毎フレーム:
  target_ts = now()                      ← 音声再生位置
  cap.grab()                             ← デコードせずにフレーム取得
  frame_ts = CAP_PROP_POS_MSEC / 1000    ← 実際のフレーム時刻
  if frame_ts < target_ts - 1フレーム分:
      continue                          ← 遅れているので破棄
  if frame_ts > target_ts:
      sleep(frame_ts - target_ts)       ← 音声に追いつくまで待機
  cap.retrieve() → render → 出力
```

### 4.5 シーク処理 (player.py)

1. 現在位置から±5秒の新位置を算出（`total_duration`でクランプ）
2. 映像: `cap.set(CAP_PROP_POS_MSEC, 新位置)` → 失敗時はキャプチャ再オープン
3. 音声: 旧AudioPlayer停止 → `AudioPlayer(url, start_offset=新位置)`で新規起動
4. `fallback_base`・`frame_no`を新位置に更新、画面クリア

---

## 5. セットアップと使い方

### 5.1 セットアップ

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

オプションで `config.json` をプロジェクトルートに配置すると、CLI の既定値を変更できます：

```json
{
    "default_retro_audio": "famicom",
    "retro_presets": {
        "none": {"sample_rate": 48000, "channels": 2, "bits": 16},
        "ps1": {"sample_rate": 22050, "channels": 2, "bits": 16},
        "famicom": {"sample_rate": 11025, "channels": 1, "bits": 8},
        "my_preset": {"sample_rate": 16000, "channels": 1, "bits": 8}
    }
}
```

- `default_retro_audio`: 起動時の既定プリセット名
- `retro_presets`: 既定プリセットの上書きや独自プリセットの追加。各プリセットは `sample_rate`（Hz）、`channels`（1または2）、`bits`（8または16）を指定
- CLI で `--retro-audio` を明示的に指定した場合、config.json の値より優先されます

依存パッケージ:

| パッケージ | 用途 |
|---|---|
| yt-dlp | YouTubeストリームURL解決・ダウンロード |
| opencv-python | 映像フレーム読み込み |
| numpy | 色量子化・画像処理 |
| imageio-ffmpeg | ffmpeg実行ファイルの提供 |

### 5.2 実行

```powershell
# URLを指定して再生（音声あり・既定）
.\.venv\Scripts\python.exe main.py "https://www.youtube.com/watch?v=XXXX"

# URLを省略すると起動時に対話入力
.\.venv\Scripts\python.exe main.py

# 映像のみ
.\.venv\Scripts\python.exe main.py "URL" --no-audio

# ダウンロードしてから再生
.\.venv\Scripts\python.exe main.py "URL" --download

# ディザリングを有効化
.\.venv\Scripts\python.exe main.py "URL" --dither

# ファミコン風音声（11.025kHz 8bit mono）で軽量化
.\.venv\Scripts\python.exe main.py "URL" --retro-audio famicom

# PS1風音声（22.05kHz 16bit stereo）
.\.venv\Scripts\python.exe main.py "URL" --retro-audio ps1
```

### 5.3 CLIオプション一覧

| オプション | 既定 | 説明 |
|---|---|---|
| `url` (位置引数) | - | YouTube動画URL（省略時はプロンプトで入力） |
| `--quality N` | 720 | 最大解像度（高さpx） |
| `--fps F` | 自動 | 再生fpsの上書き |
| `--dither` / `--no-dither` | OFF | 順序付きディザリングの有効/無効 |
| `--download` | OFF | ストリーミングせずダウンロードして再生 |
| `--duration F` | - | 指定秒数で自動終了（動作テスト用） |
| `--no-audio` | OFF | 音声を無効化して映像のみ再生 |
| `--retro-audio` | none | レトロ風音声（none/ps2/ps1/famicom）。サンプリングレート/ビット深度を下げて軽量化 |
| `--verbose` / `-v` | OFF | 詳細ログをstderrに出力 |

---

## 6. 検証状況

### 6.1 実施済みテスト

| テスト | 結果 |
|---|---|
| `py_compile` 全モジュール | ✅ OK |
| 単色フレーム描画（赤/緑/青/白/黒/グレー） | ✅ 正しいxtermコード出力を確認 |
| 上下異色フレーム（半角ブロック） | ✅ `38;5;196;48;5;46m▀` 出力確認 |
| WaveOutPlayer単体（440Hz 1秒） | ✅ open → play → stop 正常動作 |
| waveOutGetPosition | ✅ 1.5秒再生で position=1.500 を確認 |
| 5秒ストリーミング再生 | ✅ exit=0, 76フレーム, UI毎フレーム更新 |
| 10秒ストリーミング再生 | ✅ exit=0, 151フレーム（15fps理論値150に一致） |
| テスト動画フル再生（19秒・284フレーム） | ✅ exit=0, stderrなし |
| 3秒ダウンロード後再生 | ✅ exit=0, 46フレーム |
| `--no-audio`回帰 | ✅ exit=0, 正常描画 |
| WaveOutPlayer 非ブロッキング単体 | ✅ 1秒再生で position=1.000, pending 状態が正しく遷移 |
| AudioPlayer WAVファイル再生 | ✅ 2秒音声で time=2.000, EOF 後も未再生バッファ分 alive=True |
| レトロ風音声プリセット | ✅ none/ps1/famicom 各プリセットで time=2.000 まで正常再生 |
| 8bit/モノラル ffmpeg 変換 | ✅ 48kHz16bitstereo → 11kHz8bitmono が正しいバイト数で変換 |
| 色表現改善（Lab量子化） | ✅ 淡い色・暗い色で色相を保持したマッピングを確認 |

### 6.2 出力サイズ実測（4秒・80×20ターミナル）

| 色数 | ディザ | 出力サイズ |
|---|---|---|
| 64色 | OFF | 約620KB |
| 128色 | OFF | 約833KB |
| 128色 | ON | 約1.10MB |
| 256色（現行） | OFF | 約1,050KB（目安） |
| 256色 | ON | 約1,280KB（目安） |

※ 256色化に伴い、128色比で約25-30%出力サイズが増加する見込み。

---

## 7. 既知の制限と今後の課題

### 7.1 既知の制限

- **狭い端末ではステータス行が切り詰められる**: 表示する情報が多いため、80桁以下では操作ガイド部分から順に削られる
- **ストリーミングのシークはベストエフォート**: YouTubeサーバーがレンジリクエストを拒否した場合、シークに失敗することがある（失敗時はダウンロードモードの利用を推奨）
- **出力サイズの増加**: 256色化により128色比で約25-30%出力バイト数が増加し、大きな端末や遅いコンソールではFPSが低下する可能性
- **矢印キーの自動テスト未実施**: コンソール入力が必要なため自動化できておらず、実機での対話確認は残課題

### 7.2 今後の課題

1. **矢印キーシークの実機検証**
2. **長時間動画でのA/V同期検証**（90秒以上での累積ズレ確認）
