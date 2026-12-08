"""8bitイラスト風ピクセルアート変換(確定仕様・決定論的パイプライン)。

目標は「8bitイラスト」: 1ドット幅の輪郭線・領域ごとの単色ベタ塗り・
硬い階調の陰影・シーン限定パレット。フレーム統計による適応制御や
学習機構は持たず、毎フレーム同じ手続きを同じパラメータで適用する。

パイプライン(毎フレーム、決定論的):
    ① 領域分割: 降噪後のフレームをLab距離で色クラスタリングし、
       連結成分ごとの「素材領域」を求める。孤立小領域は隣接最大領域に
       吸収し、目・口・髪1本などの暗い細線構造は輪郭ラベルとして保護
    ② 塗り決定: 各領域を代表色(領域内平均)でベタ塗り。
       影は領域内の輝度分布で閾値を切り、基本色の輝度×shadow_luma・
       色相を寒色側へシフトした色で硬い段差を描く。広い領域のみ
       ハイライトを追加し、合計で最大3階調。アンチエイリアス中間色は
       作らない
    ③ 輪郭描画: 素材領域の境界のうち「線画の証拠」がある場所だけ
       (境界付近に両側の塗りより明確に暗い画素がある/片方が十分暗い)
       統一暗色(既定 RGB 26,20,28)で1ドット置換する。影・ハイライトの
       段差には線を引かない(硬い段差のまま)。1ドットの途切れは補完
    ④ シーンパレット: 輝度ヒストグラムの全変動でカットを検出し、
       カット時に≤palette_max色のパレットを構築してロック。
       カット中の新規色はnovel_framesフレーム連続で出現すると吸収
    ⑤ 時間安定化: 動きのない画素は前フレームの出力をビット完全一致で
       再利用する(静止シーンの出力変化率を≈0%に保つ)

輪郭・塗り・陰影の決定はすべて現在フレームと前フレームの差分だけで
行い、乱数・適応状態・学習状態に依存しない。
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np

# 既定パラメータ。config.json の "pixelart" セクションで上書き可能。
# 値はすべて float(main.py の範囲検証に合わせる)。
DEFAULT_PARAMS: dict[str, float] = {
    "grid_w": 160.0,  # 基準グリッド幅(端末より大きい場合は端末に合わせる)
    "grid_h": 90.0,   # 基準グリッド高さ(16:9)
    "palette_max": 24.0,  # シーンパレットの上限色数
    "merge_tol": 22.0,    # 隣接領域を統合するLab距離(u8スケール≈ΔE8.6)
    "min_region_px": 6.0, # この面積未満の孤立領域は隣接最大領域に吸収
    "shadow_luma": 0.55,  # 影色の輝度係数(基本色×この値)
    "shadow_min_area": 10.0,  # 影を付ける最小領域面積(px)
    "highlight_min_area": 60.0,  # ハイライトを付ける最小領域面積(px)
    "cut_threshold": 0.55,  # 輝度ヒストグラム全変動のカット閾値
    "novel_frames": 3.0,  # 新規色をパレットに吸収する連続出現フレーム数
}

# 輪郭の統一暗色(全シーン共通の固定1色)。ほぼ黒だが純黒ではなく、
# 黒い塗り・黒背景の中でも線が沈まないようにわずかに色味を持たせる
OUTLINE_RGB = np.array([26, 20, 28], dtype=np.uint8)

# --- 構造定数(パラメータ化しない固定値) ---
_MEDIAN_K = 3          # 降噪メディアンフィルタのカーネル(圧縮ノイズ除去)
_KMEANS_ITERS = 2      # 色クラスタリングのLloyd反復回数(決定論的)
_MERGE_PASSES = 4      # 隣接類似色統合の最大パス数
_DARK_STRUCT_L = 115.0   # これ未満の輝度(u8グレー)の小領域は輪郭構造扱い
_DARK_STRUCT_MAX = 14.0  # 輪郭構造扱いする小領域の最大面積(px)
_CUT_COOLDOWN = 8      # カット判定後、最低このフレーム数は再判定しない
_MOTION_DIFF = 2.0     # 動き判定の平滑化輝度差閾値(u8グレー)
_NOVEL_TOL = 28.0      # パレットのどの色からもこれより遠い色は「新規色」
_NOVEL_MIN_DIST = 24.0  # 吸収する新規色と既存パレットの最小距離(u8 Lab)
_NOVEL_MIN_AREA = 8    # 新規色として吸収する最小画素数
# 輪郭の「線画の証拠」: 片方の領域が十分暗く(暗い塗り=線画の代用)、
# もう片方が十分明るい場所は境界線を引く
_LINE_DARK_L = 100.0   # 暗側の領域輝度がこれ未満なら線画ありとみなす
_LINE_MID_L = 90.0     # 明側の領域輝度がこれ超える必要がある
_LINE_MIN_DL = 30.0    # 領域間の輝度差がこれ未満なら陰影の段差として線を引かない
_PAIRLINE_DL = 10.0    # 境界帯の平均輝度が両側の塗りの中央値よりこれ以上暗ければ線画
_DIP_DL = 15.0         # 境界画素が自分の領域の中央値輝度よりこれ以上暗ければ線画の名残
_STRUCT_CONTRAST = 20.0  # 構造とする成分は周囲の成分よりこれ以上暗い必要がある
# 陰影(影・ハイライト)の領域内輝度分布の閾値
_SHADE_STD_MIN = 12.0    # 領域内輝度のstdがこれ未満なら平坦=陰影を付けない
_SHADOW_K = 0.30         # 影の閾値: 平均 - この倍×std
_HL_K = 1.20             # ハイライトの閾値: 平均 + この倍×std
_SHADOW_S_MUL = 1.08     # 影色の彩度倍率(暗くても色相を残す)
_HL_V_MUL = 1.18         # ハイライトの輝度倍率
_HL_S_MUL = 0.85         # ハイライトの彩度倍率
_HUE_SHIFT = 0.12        # 影の色相シフト率(寒色側へ)
_BLUE_HUE = 120.0        # OpenCV HSVでの青の色相(0..179)


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB(u8)から0..255の輝度へ( Rec.601 )。"""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return r * 0.299 + g * 0.587 + b * 0.114


def _shift_hue_toward(h: np.ndarray, target: float, rate: float) -> np.ndarray:
    """色相h(0..179)をtargetへrateの割合だけ回した色相を返す(環状)。"""
    d = target - h
    d = np.where(d > 90.0, d - 180.0, d)
    d = np.where(d < -90.0, d + 180.0, d)
    return np.mod(h + d * rate, 180.0)


def _shade_rgb(
    rgb: np.ndarray, v_mul: float, s_mul: float, hue_target: float | None
) -> np.ndarray:
    """単一RGB色(u8, shape=(3,))へ陰影処理を適用した色を返す。"""
    pix = rgb.astype(np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(pix, cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)
    h, s, v = hsv
    v = float(np.clip(v * v_mul, 0.0, 255.0))
    s = float(np.clip(s * s_mul, 0.0, 255.0))
    if hue_target is not None:
        h = float(_shift_hue_toward(np.array([h]), hue_target, _HUE_SHIFT)[0])
    hsv_out = np.array([[[h, s, v]]], dtype=np.float32).astype(np.uint8)
    return cv2.cvtColor(hsv_out, cv2.COLOR_HSV2RGB)[0, 0]


class PixelArtProcessor:
    """8bitイラスト風ピクセルアート変換プロセッサ。

    使い方:
        proc = PixelArtProcessor(params=None, verbose=False)
        rgb_out = proc.process(rgb)   # (H,W,3) uint8 RGB → 同サイズの変換結果

    入出力は同じ解像度(描画グリッド=端末に合わせたサイズ、基準160x90)。
    シークや再生開始時には reset() を呼ぶと時間的状態が初期化される。
    """

    def __init__(
        self,
        params: dict[str, float] | None = None,
        verbose: bool = False,
    ) -> None:
        base = dict(DEFAULT_PARAMS)
        if params:
            for key, val in params.items():
                if key in base:
                    base[key] = float(val)
        self._p = base
        self.verbose = verbose
        self.last_stats: dict[str, float] = {}
        self._shape: tuple[int, int] | None = None
        self.reset()

    def reset(self) -> None:
        """時間的状態(前フレーム・パレット・カット判定)を初期化する。"""
        self._prev_gray: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._prev_out: np.ndarray | None = None  # 静止画素のビット固定用
        self._novel_cnt: np.ndarray | None = None  # 新規色の連続出現回数
        self._pal_rgb: np.ndarray | None = None  # シーンパレット(RGB float)
        self._pal_lab: np.ndarray | None = None  # 同 Lab(u8スケール)
        self._pal_use: np.ndarray | None = None  # 各パレット色の使用画素数
        self._since_cut = _CUT_COOLDOWN  # シーク直後は即座にカット判定してよい
        self._frame = 0
        # ※ _shape は reset で消さない(解像度変更時のみ process 側で作り直す)

    # ------------------------------------------------------------------
    # メインパイプライン
    # ------------------------------------------------------------------

    def process(self, rgb: np.ndarray) -> np.ndarray:
        """RGBフレーム(H,W,3 uint8)を8bitイラスト風に変換して返す。"""
        t0 = time.perf_counter()
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb_u8.shape[:2]
        if (h, w) != self._shape:
            # 端末リサイズ等で解像度が変わったら時間的状態を作り直す
            self._shape = (h, w)
            self.reset()

        # ① 分析の前処理: 圧縮ノイズを落とした画像を全判定に使う
        med = cv2.medianBlur(rgb_u8, _MEDIAN_K)
        gray = _rgb_to_gray(med)

        # --- 動きマスクとカット判定 ---
        motion = self._motion_mask(gray)
        hist = np.histogram(gray, bins=32, range=(0.0, 256.0))[0].astype(np.float64)
        hist /= max(1.0, float(hist.sum()))
        scene_cut = self._detect_cut(hist)
        self._frame += 1

        # --- ② 領域分割(素材領域) ---
        labels, region_l, rmed, region_n, struct_mask = self._segment(med, gray, h, w)

        # --- ③ 塗り決定(代表色ベタ塗り+陰影) ---
        out = self._paint(med, gray, labels, region_l, region_n, struct_mask)

        # --- ④ 輪郭描画 ---
        out = self._outline(out, labels, region_l, rmed, region_n, struct_mask, gray)

        # --- ⑤ シーンパレット割当 ---
        out = self._apply_palette(out, scene_cut)

        # --- ⑥ 時間安定化: 静止画素は前フレーム出力をビット一致で再利用 ---
        if (
            not scene_cut
            and self._prev_out is not None
            and self._prev_out.shape == out.shape
        ):
            static = ~motion
            out = np.where(static[..., np.newaxis], self._prev_out, out)
        self._prev_out = out.copy()
        self._prev_gray = gray
        self._prev_hist = hist

        ms = (time.perf_counter() - t0) * 1000.0
        self.last_stats = {
            "luma": float(gray.mean()),
            "motion": float(motion.mean()),
            "scene_cut": 1.0 if scene_cut else 0.0,
            "palette": 0.0 if self._pal_rgb is None else float(len(self._pal_rgb)),
            "regions": float(region_n),
            "outline_pct": float((out == OUTLINE_RGB).all(axis=-1).mean() * 100.0),
            "ms": round(ms, 2),
        }
        if self.verbose and (scene_cut or self._frame % 60 == 0):
            s = self.last_stats
            print(
                f"[pixelart] luma={s['luma']:.0f} motion={s['motion']:.2f}"
                f" cut={s['scene_cut']:.0f} pal={s['palette']:.0f}"
                f" regions={s['regions']:.0f} outline={s['outline_pct']:.1f}%"
                f" ms={s['ms']:.1f}",
                file=sys.stderr,
            )
        return out

    # ------------------------------------------------------------------
    # 分析: 動き・カット
    # ------------------------------------------------------------------

    def _motion_mask(self, gray: np.ndarray) -> np.ndarray:
        """前フレームとの輝度差から動きマスク(動いている=True)を作る。"""
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            # 初回フレームは全面「動きあり」扱いで安定化をスキップする
            return np.ones(gray.shape, dtype=bool)
        diff = np.abs(gray - self._prev_gray)
        soft = cv2.blur(diff, (3, 3))
        return soft > _MOTION_DIFF

    def _detect_cut(self, hist: np.ndarray) -> bool:
        """輝度ヒストグラムの全変動(TV距離)でカットを検出する。"""
        if self._prev_hist is None:
            self._since_cut = 0
            return True  # 初回フレームはカット扱い(パレット構築)
        tv = 0.5 * float(np.abs(hist - self._prev_hist).sum())
        cut = tv > float(self._p["cut_threshold"]) and self._since_cut >= _CUT_COOLDOWN
        self._since_cut = 0 if cut else self._since_cut + 1
        return cut

    # ------------------------------------------------------------------
    # ② 領域分割
    # ------------------------------------------------------------------

    def _segment(
        self, med: np.ndarray, gray: np.ndarray, h: int, w: int
    ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """素材領域のラベルマップ・領域平均輝度・領域数・輪郭構造マスク。

        手続き:
          a) 粗い色ビンのヒストグラムから初期クラスタ中心を作り、
             Lloyd反復(決定論的)で代表色へ絞る
          b) 各クラスタの連結成分を求める
          c) 暗い細線構造(目・口・髪1本)を輪郭ラベルとして保護
          d) 孤立小領域を隣接最大領域へ吸収
          e) 隣接する類似色の領域を統合(素材のまとまりにする)
        """
        flat = cv2.cvtColor(med, cv2.COLOR_RGB2Lab).astype(np.float32).reshape(-1, 3)
        k = int(np.clip(round(self._p["palette_max"]), 4, 64))

        # a) 初期中心: L>>4, a>>4, b>>4 の16段ビン頻度から上位を取る。
        #    ビンの平均色はbincountで一括計算し(ノイズ時の数千ビンを
        #    舐めない)、候補は頻度上位64ビンに限定する
        bins = (flat[..., 0].astype(np.int32) >> 4) * 4096 + (
            flat[..., 1].astype(np.int32) >> 4
        ) * 64 + (flat[..., 2].astype(np.int32) >> 4)
        uniq, inv, cnt = np.unique(bins, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        n_bin = len(uniq)
        safe_cnt = np.maximum(cnt.astype(np.float64), 1.0)
        bin_mean = np.zeros((n_bin, 3), dtype=np.float64)
        for ch in range(3):
            bin_mean[:, ch] = (
                np.bincount(inv, weights=flat[:, ch], minlength=n_bin) / safe_cnt
            )
        order = np.argsort(-cnt)[:64]  # 頻度上位64ビンだけを候補にする
        centers: list[np.ndarray] = []
        min_dist2 = 24.0**2  # 初期中心同士の最小距離(u8 Lab)
        for bi in order:
            if len(centers) >= k:
                break
            c = bin_mean[bi]
            if all(float(((c - cc) ** 2).sum()) >= min_dist2 for cc in centers):
                centers.append(c)
        if not centers:
            centers = [flat.mean(axis=0)]
        cen = np.stack(centers)  # (K,3)

        # Lloyd反復(全画素→最近傍中心、中心をメンバ平均で更新)。
        # 距離計算は内積の展開公式でBLAS行列積1回にする(ブロードキャスト
        # の3ch一時配列を作らない)
        x2 = (flat**2).sum(axis=1)
        labels1d = None
        for _ in range(_KMEANS_ITERS):
            c2 = (cen**2).sum(axis=1)
            d2 = x2[:, np.newaxis] - 2.0 * (flat @ cen.T) + c2[np.newaxis, :]
            labels1d = d2.argmin(axis=1)
            # 中心更新はbincountで一括(フレーム内ループなし)
            cnts = np.bincount(labels1d, minlength=len(cen)).astype(np.float64)
            for ch in range(3):
                ssum = np.bincount(
                    labels1d, weights=flat[:, ch], minlength=len(cen)
                )
                cen[:, ch] = ssum / np.maximum(cnts, 1.0)
        labels = labels1d.reshape(h, w)

        # b) 連結成分: ラベルごとにconnectedComponents(統計一括取得)
        n_lab = len(cen)
        comp_id = np.zeros((h, w), dtype=np.int32)
        next_id = 0
        comp_area: list[float] = []
        for lab_j in range(n_lab):
            mask = (labels == lab_j).astype(np.uint8)
            if not mask.any():
                continue
            n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
            if n <= 1:
                continue
            pos = cc > 0
            comp_id[pos] = cc[pos] - 1 + next_id
            comp_area.extend(stats[1:, cv2.CC_STAT_AREA].tolist())
            next_id += n - 1
        n_comp = next_id
        area_arr = np.array(comp_area, dtype=np.float64)

        # 成分ごとの平均色・平均輝度をbincountで一括計算
        ids = comp_id.ravel()
        counts = np.bincount(ids, minlength=n_comp).astype(np.float64)
        comp_gray = np.bincount(ids, weights=gray.ravel(), minlength=n_comp) / counts

        # c) 暗い細線構造の保護: 目・口・髪1本などは輪郭色として描く。
        #    「小さく暗い」または「細い(面積≤周長)暗い」成分が線画。
        #    ただし周囲の成分と輝度差がない(同色の地のノイズ斑点)成分は
        #    構造にしない(黒い塗りの中のノイズが輪郭点になるのを防ぐ)
        contact = self._adjacency(comp_id, h, w, n_comp)
        perim = np.zeros(n_comp, dtype=np.float64)
        neigh_min = np.full(n_comp, 255.0, dtype=np.float64)
        for (a, b), n in contact.items():
            perim[a] += n
            perim[b] += n
            neigh_min[a] = min(neigh_min[a], comp_gray[b])
            neigh_min[b] = min(neigh_min[b], comp_gray[a])
        contrast = (neigh_min - comp_gray) >= _STRUCT_CONTRAST
        struct_flag = (
            (area_arr <= _DARK_STRUCT_MAX) & (comp_gray < _DARK_STRUCT_L) & contrast
        )
        struct_flag |= (
            (area_arr <= np.maximum(perim, 1.0)) & (comp_gray < 150.0) & contrast
        )
        struct_mask = struct_flag[comp_id]

        # d) 孤立小領域の吸収(小さい順・構造は保護)。
        #    全画面スキャン・辞書再構築を避け、隣接リスト+マッピングで処理
        min_area = max(1, int(round(self._p["min_region_px"])))
        alive = np.ones(n_comp, dtype=bool)
        alive[struct_flag] = False
        small_ids = np.nonzero((area_arr < min_area) & alive)[0]
        small_ids = small_ids[np.argsort(area_arr[small_ids])]
        # 成分ごとの隣接リスト(接触数の降順)
        nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n_comp)]
        for (a, b), n in contact.items():
            nbrs[a].append((n, b))
            nbrs[b].append((n, a))
        for lst in nbrs:
            lst.sort(reverse=True)
        mapping = np.arange(n_comp, dtype=np.int64)
        absorbed = 0
        for sid in small_ids.tolist():
            if not alive[sid]:
                continue
            best = -1
            for _n, b in nbrs[sid]:
                if alive[b]:
                    best = b
                    break
            if best < 0:
                continue
            mapping[sid] = best
            alive[sid] = False
            absorbed += 1
        if absorbed:
            # チェーン(best後Of吸収)を解決して一括リマップ
            for _ in range(8):
                nxt = mapping[mapping]
                if (nxt == mapping).all():
                    break
                mapping = nxt
            comp_id = mapping[comp_id].astype(np.int32)
            alive = np.zeros(n_comp, dtype=bool)
            alive[np.unique(comp_id)] = True

        # e) 隣接類似色の統合(素材のまとまり)。パス毎に一括リマップ
        merge_tol2 = float(self._p["merge_tol"]) ** 2
        lab_ch = cv2.cvtColor(med, cv2.COLOR_RGB2Lab).astype(np.float32)
        for _ in range(_MERGE_PASSES):
            live_ids = np.nonzero(alive)[0]
            if len(live_ids) <= 1:
                break
            # 現在の成分の平均Labをbincountで再計算
            ids = comp_id.ravel()
            counts = np.bincount(ids, minlength=n_comp).astype(np.float64)
            safe_counts = np.maximum(counts, 1.0)
            means = np.zeros((n_comp, 3), dtype=np.float64)
            for ch in range(3):
                means[:, ch] = (
                    np.bincount(
                        ids,
                        weights=lab_ch[..., ch].ravel(),
                        minlength=n_comp,
                    )
                    / safe_counts
                )
            contact = self._adjacency(comp_id, h, w, n_comp)
            if not contact:
                break
            items = np.array(list(contact.keys()), dtype=np.int64)
            both_alive = alive[items[:, 0]] & alive[items[:, 1]]
            items = items[both_alive]
            if len(items) == 0:
                break
            # ペア距離は一括計算(P×3のnumpy呼び出しは行わない)
            dists = ((means[items[:, 0]] - means[items[:, 1]]) ** 2).sum(axis=1)
            under = np.nonzero(dists < merge_tol2)[0]
            if len(under) == 0:
                break
            under = under[np.argsort(dists[under])]
            # union-findはpythonリストで(要素アクセスが速い)
            parent = list(range(n_comp))
            count_l = counts.tolist()

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            merged = False
            for ui in under:
                a, b = int(items[ui, 0]), int(items[ui, 1])
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                if count_l[ra] >= count_l[rb]:
                    parent[rb] = ra
                    count_l[ra] += count_l[rb]
                else:
                    parent[ra] = rb
                    count_l[rb] += count_l[ra]
                merged = True
            if not merged:
                break
            # チェーンを解決して一括リマップ
            remap = np.array([find(i) for i in range(n_comp)], dtype=np.int32)
            for _ in range(8):
                nxt = remap[remap]
                if (nxt == remap).all():
                    break
                remap = nxt
            comp_id = remap[comp_id]
            alive = np.zeros(n_comp, dtype=bool)
            alive[np.unique(comp_id)] = True

        # 最終ラベルの詰め直し+領域平均輝度+領域内中央値輝度
        uniq_ids, labels = np.unique(comp_id, return_inverse=True)
        labels = labels.reshape(h, w).astype(np.int32)
        n_regions = len(uniq_ids)
        ids2 = labels.ravel()
        counts2 = np.bincount(ids2, minlength=n_regions).astype(np.float64)
        region_l = (
            np.bincount(ids2, weights=gray.ravel(), minlength=n_regions) / counts2
        )
        # 領域内の輝度中央値(64段ヒストグラムから・ベクトル化)
        bin6 = gray.ravel().astype(np.int32) >> 2
        hist = np.bincount(
            ids2 * 64 + bin6, minlength=n_regions * 64
        ).reshape(n_regions, 64).astype(np.float64)
        cum = np.cumsum(hist, axis=1)
        half = np.maximum(counts2, 1.0) * 0.5
        med_bin = np.argmax(cum >= half[:, np.newaxis], axis=1)
        rmed = (med_bin.astype(np.float32) * 4.0) + 2.0
        return labels, region_l.astype(np.float32), rmed, n_regions, struct_mask

    @staticmethod
    def _adjacency(
        comp_id: np.ndarray, h: int, w: int, n_comp: int
    ) -> dict[tuple[int, int], int]:
        """成分間の4近傍接触回数を数える(idは小さい順に(a,b))。"""
        contact: dict[tuple[int, int], int] = {}
        a = comp_id
        parts = []
        for axis in (1, 0):
            if axis == 1:
                x, y = a[:, :-1], a[:, 1:]
            else:
                x, y = a[:-1, :], a[1:, :]
            diff = x != y
            parts.append((x[diff].astype(np.int64), y[diff].astype(np.int64)))
        lohi = []
        for xv, yv in parts:
            lohi.append((np.minimum(xv, yv), np.maximum(xv, yv)))
        keys = np.concatenate(
            [lo * 100000 + hi for lo, hi in lohi]
        )
        uniq, cnts = np.unique(keys, return_counts=True)
        for key, n in zip(uniq.tolist(), cnts.tolist()):
            pair = (int(key // 100000), int(key % 100000))
            contact[pair] = contact.get(pair, 0) + int(n)
        return contact

    # ------------------------------------------------------------------
    # ③ 塗り決定(ベタ塗り+陰影)
    # ------------------------------------------------------------------

    def _paint(
        self,
        med: np.ndarray,
        gray: np.ndarray,
        labels: np.ndarray,
        region_l: np.ndarray,
        n_regions: int,
        struct_mask: np.ndarray,
    ) -> np.ndarray:
        """領域ごとの代表色でベタ塗りし、影・ハイライトの硬い段差を付ける。

        陰影の閾値は領域内輝度分布の平均とstdから決める(決定論的・O(N))。
        平坦な領域(std < _SHADE_STD_MIN)はベタのまま陰影を付けない。
        """
        h, w = labels.shape
        ids = labels.ravel()
        counts = np.bincount(ids, minlength=n_regions).astype(np.float64)

        # 代表色(領域内平均RGB)をbincountで一括計算
        base = np.zeros((n_regions, 3), dtype=np.float64)
        for ch in range(3):
            base[:, ch] = (
                np.bincount(ids, weights=med[..., ch].ravel(), minlength=n_regions)
                / counts
            )
        base_u8 = np.clip(np.round(base), 0, 255).astype(np.uint8)

        # 領域内輝度の平均・std
        gmean = np.bincount(ids, weights=gray.ravel(), minlength=n_regions) / counts
        gsq = np.bincount(
            ids, weights=(gray.ravel() ** 2), minlength=n_regions
        ) / counts
        gstd = np.sqrt(np.maximum(gsq - gmean**2, 0.0))

        # ベタ塗り(領域ループなしの一括参照)
        out = base_u8[labels].copy()

        # 影: 輝度分布が広い領域のみ。影色は基本色の輝度×shadow_lumaで
        # 色相を寒色側へシフト(黒・灰色には落とさない)
        shadow_min = float(self._p["shadow_min_area"])
        hl_min = float(self._p["highlight_min_area"])
        shadow_ok = (counts >= shadow_min) & (gstd >= _SHADE_STD_MIN)
        if shadow_ok.any():
            thr_s = gmean - _SHADOW_K * gstd
            smask = shadow_ok[labels] & (gray < thr_s[labels])
            if smask.any():
                shadow_cols = np.zeros((n_regions, 3), dtype=np.uint8)
                for i in np.nonzero(shadow_ok)[0]:
                    shadow_cols[i] = _shade_rgb(
                        base_u8[i],
                        float(self._p["shadow_luma"]),
                        _SHADOW_S_MUL,
                        _BLUE_HUE,
                    )
                simg = shadow_cols[labels]
                out[smask] = simg[smask]

                # ハイライト: より広い領域のみ。影と重ならない上側の帯
                hl_ok = shadow_ok & (counts >= hl_min)
                if hl_ok.any():
                    thr_h = gmean + _HL_K * gstd
                    hmask = hl_ok[labels] & (gray >= thr_h[labels])
                    if hmask.any():
                        hl_cols = np.zeros((n_regions, 3), dtype=np.uint8)
                        for i in np.nonzero(hl_ok)[0]:
                            hl_cols[i] = _shade_rgb(
                                base_u8[i], _HL_V_MUL, _HL_S_MUL, None
                            )
                        himg = hl_cols[labels]
                        out[hmask] = himg[hmask]

        # 輪郭構造(目・口など)は統一暗色で描く
        out[struct_mask] = OUTLINE_RGB
        return out

    # ------------------------------------------------------------------
    # ④ 輪郭描画
    # ------------------------------------------------------------------

    def _outline(
        self,
        out: np.ndarray,
        labels: np.ndarray,
        region_l: np.ndarray,
        rmed: np.ndarray,
        n_regions: int,
        struct_mask: np.ndarray,
        gray: np.ndarray,
    ) -> np.ndarray:
        """素材領域の境界に統一暗色の1ドット線を引く。

        各境界ペアに対して必ず高々1画素だけ輪郭にする(2ドット重複線の
        構造的排除)。線を引く境界ペアは次の2種:
          1) シルエット: 片方の領域が十分暗くもう片方が十分明るく輝度差も
             大きい(=被写体と背景の境界) → 暗い側の縁ドット
          2) 線画: その境界の画素の平均輝度が両側の塗りの中央値より
             明確に暗い(=ダウンScaleで細くなった線画が帯として残っている)
             → 暗い側の縁ドット
        陰影の段差(影・ハイライト・グラデ帯・アンチエイリアス混色)は
        どちらの条件も満たさないので線が引かれず、硬い段差として残る。
        """
        h, w = labels.shape
        mask = struct_mask.copy()
        n = int(n_regions)

        for axis in (1, 0):
            if axis == 1:
                a_lab, b_lab = labels[:, :-1], labels[:, 1:]
                a_g, b_g = gray[:, :-1], gray[:, 1:]
                a_s, b_s = struct_mask[:, :-1], struct_mask[:, 1:]
                a_l, b_l = region_l[a_lab], region_l[b_lab]
            else:
                a_lab, b_lab = labels[:-1, :], labels[1:, :]
                a_g, b_g = gray[:-1, :], gray[1:, :]
                a_s, b_s = struct_mask[:-1, :], struct_mask[1:, :]
                a_l, b_l = region_l[a_lab], region_l[b_lab]
            diff = a_lab != b_lab
            # 既に輪郭構造がある箇所は重複線を作らない
            diff &= ~(a_s | b_s)
            if not diff.any():
                continue
            # 境界ペアごとの平均輝度をbincountで一括計算
            pk = (a_lab.astype(np.int64) * n + b_lab)[diff]
            cnts = np.bincount(pk, minlength=n * n).astype(np.float64)
            sums = np.bincount(
                pk, weights=((a_g + b_g) * 0.5)[diff], minlength=n * n
            )
            bmean = sums / np.maximum(cnts, 1.0)
            # ペアの境界帯が両側の塗りの中央値より明確に暗い=線画
            rmin = np.minimum(rmed[a_lab], rmed[b_lab])
            pair_line = bmean[pk] < (rmin[diff] - _PAIRLINE_DL)
            pair_line_full = np.zeros(diff.shape, dtype=bool)
            pair_line_full[diff] = pair_line
            lo_l = np.minimum(a_l, b_l)
            hi_l = np.maximum(a_l, b_l)
            dark_ok = (
                (lo_l < _LINE_DARK_L)
                & (hi_l > _LINE_MID_L)
                & ((hi_l - lo_l) >= _LINE_MIN_DL)
            )
            # 部分画素解像度の線画(眉・皺・髪の束): 境界画素自身が
            # 自分の領域の中央値より明確に暗ければ線画の名残。
            # シルエット(dark_ok)が優先。両側が名残のときはより暗い画素
            dip_a = a_g < (rmed[a_lab] - _DIP_DL)
            dip_b = b_g < (rmed[b_lab] - _DIP_DL)
            only_a = dip_a & ~dip_b
            only_b = dip_b & ~dip_a
            both = dip_a & dip_b
            px_dark_left = a_g <= b_g
            dark_left = a_l <= b_l
            draw_a = dark_ok & dark_left
            draw_b = dark_ok & ~dark_left
            no_sil = ~dark_ok
            base_a = pair_line_full & dark_left
            base_b = pair_line_full & ~dark_left
            choose_a = draw_a | base_a | (no_sil & ~pair_line_full & (only_a | (both & px_dark_left)))
            choose_b = draw_b | base_b | (no_sil & ~pair_line_full & (only_b | (both & ~px_dark_left)))
            choose_a &= diff
            choose_b &= diff
            if axis == 1:
                mask[:, :-1] |= choose_a
                mask[:, 1:] |= choose_b
            else:
                mask[:-1, :] |= choose_a
                mask[1:, :] |= choose_b

        # 構造以外の境界由来の輪郭から孤立点を除去する。
        # ダウンScaleで消えた線画は境界に沿った「連続ラン」として現れ、
        # アンチエイリアス混色は散点として現れる。散点は塗りを濁すだけの
        # ノイズなので落とす(構造=目・口など意図的なドットは保護)
        boundary = mask & ~struct_mask
        nb8 = np.zeros((h, w), dtype=np.uint8)
        bm = boundary.astype(np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb8 += np.roll(np.roll(bm, dy, 0), dx, 1)
        mask = struct_mask | (boundary & (nb8 >= 1))

        # 途切れ補完: 左右(上下)が輪郭で挟まれ、両側と異なる領域の画素
        lab = labels
        m = mask
        up = np.zeros_like(m)
        down = np.zeros_like(m)
        left = np.zeros_like(m)
        right = np.zeros_like(m)
        up[1:, :] = m[:-1, :]
        down[:-1, :] = m[1:, :]
        left[:, 1:] = m[:, :-1]
        right[:, :-1] = m[:, 1:]
        lu = np.zeros_like(lab)
        ld = np.zeros_like(lab)
        ll = np.zeros_like(lab)
        lr = np.zeros_like(lab)
        lu[1:, :] = lab[:-1, :]
        ld[:-1, :] = lab[1:, :]
        ll[:, 1:] = lab[:, :-1]
        lr[:, :-1] = lab[:, 1:]
        v_gap = up & down & (lab != lu) & (lab != ld)
        h_gap = left & right & (lab != ll) & (lab != lr)
        mask |= v_gap | h_gap

        # 単一穴の埋め(太い線内部に残る1画素の塗り)。上下左右が輪郭の
        # 画素は線の内部とみなし輪郭で塗る
        m2 = mask
        u2 = np.zeros_like(m2); d2m = np.zeros_like(m2)
        l2 = np.zeros_like(m2); r2 = np.zeros_like(m2)
        u2[1:, :] = m2[:-1, :]; d2m[:-1, :] = m2[1:, :]
        l2[:, 1:] = m2[:, :-1]; r2[:, :-1] = m2[:, 1:]
        mask |= ~m2 & (u2 & d2m & l2 & r2)

        # 全輪郭を1ドット幅へ細線化してから描く(仕様: 線幅は必ず1ドット)
        struct_thin = self._thin_lines(mask)
        out[struct_thin] = OUTLINE_RGB
        return out

    @staticmethod
    def _thin_lines(mask: np.ndarray) -> np.ndarray:
        """2ドット幅の暗線構造を1ドット幅へ細線化する(Zhang-Suen)。

        構造(目・口・髪の線)は元の線幅が2ドットでも出力は1ドット幅に
        揃える(仕様: 線幅は必ず1ドット)。連結性は保たれる。
        """
        img = mask.copy()
        changed = True
        while changed:
            changed = False
            for step in (0, 1):
                deletions: list[tuple[int, int]] = []
                ys, xs = np.nonzero(img)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    p2 = int(img[y - 1, x]) if y > 0 else 0
                    p3 = int(img[y - 1, x + 1]) if y > 0 and x + 1 < img.shape[1] else 0
                    p4 = int(img[y, x + 1]) if x + 1 < img.shape[1] else 0
                    p5 = int(img[y + 1, x + 1]) if y + 1 < img.shape[0] and x + 1 < img.shape[1] else 0
                    p6 = int(img[y + 1, x]) if y + 1 < img.shape[0] else 0
                    p7 = int(img[y + 1, x - 1]) if y + 1 < img.shape[0] and x > 0 else 0
                    p8 = int(img[y, x - 1]) if x > 0 else 0
                    p9 = int(img[y - 1, x - 1]) if y > 0 and x > 0 else 0
                    b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                    if not (2 <= b <= 6):
                        continue
                    seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
                    transitions = sum(
                        1 for i in range(8) if seq[i] == 0 and seq[i + 1] == 1
                    )
                    if transitions != 1:
                        continue
                    if step == 0:
                        if p2 * p4 * p6 != 0 or p4 * p6 * p8 != 0:
                            continue
                    else:
                        if p2 * p4 * p8 != 0 or p2 * p6 * p8 != 0:
                            continue
                    deletions.append((y, x))
                if deletions:
                    changed = True
                    for y, x in deletions:
                        img[y, x] = False
        return img

    # ------------------------------------------------------------------
    # ⑤ シーンパレット
    # ------------------------------------------------------------------

    def _build_palette(self, out: np.ndarray, outline: np.ndarray) -> None:
        """最終塗り画像からシーンパレット(≤palette_max色)を構築する。

        代表色はビンの実平均色(ビン中心値で丸めないため元の塗り色を保つ)。
        """
        k = int(np.clip(round(self._p["palette_max"]), 4, 64))
        colors = out[~outline]
        if colors.size == 0:
            colors = out.reshape(-1, 3)
        keys = (
            (colors[..., 0].astype(np.int32) >> 3) * 1024
            + (colors[..., 1].astype(np.int32) >> 3) * 32
            + (colors[..., 2].astype(np.int32) >> 3)
        )
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        order = np.argsort(-cnt)
        pal: list[np.ndarray] = []
        min_d2 = 32.0**2  # 代表色同士の最小距離(RGB)
        for bi in order:
            if len(pal) >= k:
                break
            c = colors[inv == bi].mean(axis=0)
            if all(float(((c - p) ** 2).sum()) >= min_d2 for p in pal):
                pal.append(c)
        if not pal:
            pal = [colors.mean(axis=0)]
        self._pal_rgb = np.clip(np.round(np.stack(pal)), 0, 255)
        lab_u8 = cv2.cvtColor(
            self._pal_rgb.astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_RGB2Lab
        )[0].astype(np.float32)
        self._pal_lab = lab_u8
        self._pal_use = np.zeros(len(pal), dtype=np.int64)

    def _apply_palette(self, out: np.ndarray, scene_cut: bool) -> np.ndarray:
        """シーンパレット内の最近傍色へ割当て、新規色を時間的に吸収する。

        塗り色は高々数十種類なので、距離計算はユニーク色に対してのみ
        行い、画素への割当はインデックス参照で行う。
        """
        h, w = out.shape[:2]
        outline = (out == OUTLINE_RGB).all(axis=-1)
        if scene_cut or self._pal_rgb is None:
            self._build_palette(out, outline)
            self._novel_cnt = np.zeros((h, w), dtype=np.int16)

        flat_rgb = out.reshape(-1, 3).astype(np.int32)
        keys = (flat_rgb[:, 0] << 16) | (flat_rgb[:, 1] << 8) | flat_rgb[:, 2]
        uniq_keys, inverse = np.unique(keys, return_inverse=True)
        uniq_cols = np.stack(
            [
                (uniq_keys >> 16) & 255,
                (uniq_keys >> 8) & 255,
                uniq_keys & 255,
            ],
            axis=1,
        ).astype(np.uint8)
        uniq_lab = cv2.cvtColor(
            uniq_cols.reshape(1, -1, 3), cv2.COLOR_RGB2Lab
        )[0].astype(np.float32)
        pal_lab = self._pal_lab  # type: ignore[index]
        d2u = ((uniq_lab[:, np.newaxis, :] - pal_lab[np.newaxis, :, :]) ** 2).sum(axis=2)
        idx_u = d2u.argmin(axis=1)
        mind_u = d2u.min(axis=1)
        idx = idx_u[inverse].reshape(h, w)
        mind = mind_u[inverse].reshape(h, w)
        self._pal_use = np.bincount(  # type: ignore[assignment]
            idx.ravel(), minlength=len(pal_lab)
        )

        result = out.copy()
        fill = ~outline
        flat_res = result.reshape(-1, 3)
        flat_res[fill.ravel()] = np.clip(
            np.round(self._pal_rgb[idx.ravel()[fill.ravel()]]), 0, 255  # type: ignore[index]
        ).astype(np.uint8)

        # 新規色の吸収: パレットから遠い色がnovel_framesフレーム連続で
        # 出現した場所の支配色をパレットへ追加する
        novel_frames = int(round(float(self._p["novel_frames"])))
        if novel_frames >= 1 and self._novel_cnt is not None:
            far = (mind > _NOVEL_TOL * _NOVEL_TOL) & (~outline)
            cnt = self._novel_cnt
            cnt = np.where(far, cnt + 1, 0).astype(np.int16)
            self._novel_cnt = cnt
            cand = cnt >= novel_frames
            if cand.any():
                full = len(self._pal_rgb) >= int(  # type: ignore[index]
                    round(float(self._p["palette_max"]))
                )
                if full:
                    self._evict_and_absorb(out, cand, result)
                else:
                    self._absorb(out, cand)
        return result

    @staticmethod
    def _novel_candidate(out: np.ndarray, cand: np.ndarray) -> np.ndarray | None:
        """新規色候補のうち最大面積のもの(既存パレットと十分離れている色)。"""
        colors = out[cand]
        keys = (
            (colors[..., 0].astype(np.int32) >> 4) * 256
            + (colors[..., 1].astype(np.int32) >> 4) * 16
            + (colors[..., 2].astype(np.int32) >> 4)
        )
        uniq, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        order = np.argsort(-cnts)
        for ki in order:
            if int(cnts[ki]) < _NOVEL_MIN_AREA:
                return None
            key = int(uniq[ki])
            c = colors[inv == ki].mean(axis=0)
            return c
        return None

    def _absorb(self, out: np.ndarray, cand: np.ndarray) -> None:
        """パレットに空きがある場合の新規色吸収(1フレーム1色まで)。"""
        c = self._novel_candidate(out, cand)
        if c is None:
            return
        c32 = c.astype(np.float32)
        dist2 = ((self._pal_lab - c32) ** 2).sum(axis=1)  # type: ignore[index]
        if float(dist2.min()) < _NOVEL_MIN_DIST * _NOVEL_MIN_DIST:
            return
        self._pal_rgb = np.vstack([self._pal_rgb, c32[None, :]])  # type: ignore[index]
        lab_u8 = cv2.cvtColor(
            np.clip(np.round(c32), 0, 255).astype(np.uint8).reshape(1, 1, 3),
            cv2.COLOR_RGB2Lab,
        )[0, 0].astype(np.float32)
        self._pal_lab = np.vstack([self._pal_lab, lab_u8[None, :]])  # type: ignore[index]
        self._pal_use = np.append(self._pal_use, 0)  # type: ignore[index]

    def _evict_and_absorb(
        self, out: np.ndarray, cand: np.ndarray, result: np.ndarray
    ) -> None:
        """パレットが満杯のとき: 最も使用数の少ない色を捨てて新規色を追加する。"""
        use = self._pal_use  # type: ignore[index]
        if use is None or len(use) == 0:
            return
        c = self._novel_candidate(out, cand)
        if c is None:
            return
        c32 = c.astype(np.float32)
        dist2 = ((self._pal_lab - c32) ** 2).sum(axis=1)  # type: ignore[index]
        if float(dist2.min()) < _NOVEL_MIN_DIST * _NOVEL_MIN_DIST:
            return
        victim = int(np.argmin(use))
        self._pal_rgb[victim] = c32  # type: ignore[index]
        lab_u8 = cv2.cvtColor(
            np.clip(np.round(c32), 0, 255).astype(np.uint8).reshape(1, 1, 3),
            cv2.COLOR_RGB2Lab,
        )[0, 0].astype(np.float32)
        self._pal_lab[victim] = lab_u8  # type: ignore[index]
        self._pal_use[victim] = 0  # type: ignore[index]
