"""変換前後のフレーム比較評価。

元フレーム(グリッド縮小後)と変換後フレーム(実際の表示色=256色量子化後)を
比較し、報告された3症状を数値で検出する:

- 単色支配: 出力の最大色占有率 vs ソースの最大色占有率、および
  「ソースでは2色以上に分かれていた領域が1色に潰れた」領域(色収縮)の列挙
- 塗り内模様: 領域内の非支配色の割合と孤立異色画素(斑)の数
- 輪郭欠落: ソースの線画(dip検出)に対する出力輪郭のカバー率と
  未カバーの線画の位置

使い方:
    from cui_player.evaluate import evaluate_frame, save_comparison_pngs
    m = evaluate_frame(src_rgb, out_rgb)
    print(format_report(m))
"""

from __future__ import annotations

import cv2
import numpy as np

from .palette import PALETTE_RGB, quantize
from .pixelart import OUTLINE_RGB

# --- 閾値(評価の判定基準) ---
_COLLAPSE_D2 = 30.0**2      # ソース側クラスタ間距離がこれ以上→別の塗り
_COLLAPSE_MIN_FRAC = 0.15   # 各クラスタが領域のこの割合未満なら無視
_COLAPSE_MIN_PX = 10        # 領域の最小面積
_MOTTLE_PCT_WARN = 2.0      # 領域内の非支配色がこの割合を超えたら模様
_LINEART_DIP = 10.0         # ソース線画検出のdip閾値(変換側と同じ基準)
_LINEART_RUN = 2.0          # 同・連続ラン(≤2px=線)
_OUTLINE_DILATE = 1         # 輪郭カバー判定の許容ズレ(px)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).astype(np.float32)


def _source_lineart(gray: np.ndarray) -> np.ndarray:
    """ソースの線画マスク(強いdip=本物の線画のみを対象にする)。

    変換側の検出閾値(dip≥10)より強いdip≥20を「本物の線画」とし、
    被検出器のAggressiveな部分は評価の誤検出を増やすだけなので使わない。
    """
    lm = cv2.blur(gray, (5, 5))
    dark = gray < (lm - 20.0)
    if not dark.any():
        return dark
    hrun = 1 + _side_run(dark, 0, 1) + _side_run(dark, 0, -1)
    vrun = 1 + _side_run(dark, 1, 0) + _side_run(dark, -1, 0)
    thin = np.minimum(hrun, vrun) <= _LINEART_RUN
    return dark & thin


def _side_run(dark: np.ndarray, dy: int, dx: int, maxlen: int = 5) -> np.ndarray:
    run = np.zeros(dark.shape, dtype=np.int16)
    cur = dark.copy()
    h, w = dark.shape
    for k in range(1, maxlen + 1):
        shifted = np.zeros_like(dark)
        ys0, ys1 = max(0, dy * k), min(h, h + dy * k)
        xs0, xs1 = max(0, dx * k), min(w, w + dx * k)
        shifted[ys0:ys1, xs0:xs1] = dark[ys0 - dy * k : ys1 - dy * k, xs0 - dx * k : xs1 - dx * k]
        cur = cur & shifted
        run += cur
    return run


def evaluate_frame(src: np.ndarray, out: np.ndarray) -> dict:
    """元フレームと変換後フレームを比較して評価結果を返す。

    Args:
        src: 元フレームのグリッド縮小版(RGB uint8, 160x90など)
        out: 変換後フレーム(RGB uint8, 同サイズ)

    Returns:
        評価指標の辞書。キーは format_report の出力を参照。
    """
    src = np.ascontiguousarray(src, dtype=np.uint8)
    out = np.ascontiguousarray(out, dtype=np.uint8)
    h, w = src.shape[:2]

    # 実際の表示色(256色量子化後)で評価する
    out_disp = PALETTE_RGB[quantize(out)].astype(np.uint8)
    # 輪郭マスクは量子化前の出力から取る(量子化で輪郭色のRGB値は変わる)
    outline = (out == OUTLINE_RGB).all(-1)

    lab_s = _lab(src)
    lab_o = _lab(out_disp)

    m: dict = {}
    m["shape"] = (h, w)

    # --- A. 全体の色忠実度(ΔE) ---
    de = np.linalg.norm(lab_s - lab_o, axis=-1) / 2.55  # ΔE76 相当
    m["de_mean"] = round(float(de.mean()), 2)
    m["de_p95"] = round(float(np.quantile(de, 0.95)), 2)
    m["de_over15_pct"] = round(float((de > 15.0).mean() * 100.0), 2)

    # --- B. 単色支配 ---
    flat_o = out_disp.reshape(-1, 3)
    keep_o = ~(flat_o == OUTLINE_RGB).all(-1)
    cols_o, cnts_o = np.unique(flat_o[keep_o], axis=0, return_counts=True)
    order = np.argsort(-cnts_o)
    m["out_color_count"] = int(len(cols_o))
    m["out_top_color"] = [int(v) for v in cols_o[order[0]]]
    m["out_top_frac"] = round(float(cnts_o[order[0]] / max(1, int(keep_o.sum())) * 100.0), 1)

    key_s = (
        (src.reshape(-1, 3)[..., 0].astype(np.int32) >> 3) * 1024
        + (src.reshape(-1, 3)[..., 1].astype(np.int32) >> 3) * 32
        + (src.reshape(-1, 3)[..., 2].astype(np.int32) >> 3)
    )
    cnts_s = np.bincount(key_s, minlength=32768)
    m["src_top_frac"] = round(float(cnts_s.max() / src.shape[0] / src.shape[1] * 100.0), 1)

    # --- C. 領域別の色収縮(ソースは複数色なのに出力が1色) ---
    collapse: list[dict] = []
    regions = _output_regions(out_disp, outline)
    for bbox, region_mask, out_color in regions:
        x0, y0, x1, y1 = bbox
        rm = region_mask[y0:y1, x0:x1]
        area = int(rm.sum())
        if area < _COLAPSE_MIN_PX:
            continue
        src_px = src[y0:y1, x0:x1][rm]
        src_lab = lab_s[y0:y1, x0:x1][rm]
        # ソース側を2クラスタに分けて距離を見る(Lloyd 2反復・決定論的)
        c = _kmeans2(src_lab)
        if c is None:
            continue
        d = float(np.linalg.norm(c[0] - c[1]) / 2.55)
        if d < 30.0 / 2.55:  # 2クラスタの距離がΔE12未満なら同一塗り
            continue
        # 暗い塗り(輪郭色に近い)は「明るい塗りの上の暗い線」の正常描画
        # なので、ソースに明部が含まれていても色収縮ではない
        if max(out_color) < 60:
            continue
        # 各クラスタの占有率
        d0 = ((src_lab - c[0]) ** 2).sum(-1)
        d1 = ((src_lab - c[1]) ** 2).sum(-1)
        a0 = float((d0 <= d1).mean())
        frac_min = min(a0, 1.0 - a0)
        if frac_min < _COLLAPSE_MIN_FRAC:
            continue
        cy, cx = _mask_center(rm, y0, x0)
        collapse.append(
            {
                "pos": (int(cx), int(cy)),
                "area": area,
                "out_color": [int(v) for v in out_color],
                "src_colors": [
                    [int(v) for v in _lab_to_rgb8(c[0])],
                    [int(v) for v in _lab_to_rgb8(c[1])],
                ],
                "split": round(d, 1),
                "frac": round(frac_min, 2),
            }
        )
    collapse.sort(key=lambda r: -r["area"])
    m["collapse_count"] = len(collapse)
    m["collapse"] = collapse[:8]

    # --- D. 塗り内模様(非支配色の割合・斑) ---
    mottle: list[dict] = []
    speck_total = 0
    for bbox, region_mask, out_color in regions:
        x0, y0, x1, y1 = bbox
        rm = region_mask[y0:y1, x0:x1]
        area = int(rm.sum())
        if area < _COLAPSE_MIN_PX:
            continue
        out_px = out_disp[y0:y1, x0:x1][rm]
        same = (out_px == np.asarray(out_color)).all(-1)
        other_pct = float((~same).mean() * 100.0)
        speck = _speckle_count(out_disp, region_mask, y0, x0, out_color)
        speck_total += speck
        if other_pct > _MOTTLE_PCT_WARN:
            cy, cx = _mask_center(rm, y0, x0)
            mottle.append(
                {
                    "pos": (int(cx), int(cy)),
                    "area": area,
                    "other_pct": round(other_pct, 1),
                    "speck": speck,
                }
            )
    mottle.sort(key=lambda r: -r["other_pct"])
    m["mottle_count"] = len(mottle)
    m["mottle"] = mottle[:8]
    m["speck_total"] = speck_total

    # --- E. 輪郭のカバー率(ソース線画 vs 出力輪郭) ---
    gray_s = _rgb_to_gray(src)
    lineart = _source_lineart(gray_s)
    covered = cv2.dilate(
        outline.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        iterations=_OUTLINE_DILATE,
    ).astype(bool)
    n_la = int(lineart.sum())
    if n_la > 0:
        recall = float((lineart & covered).sum() / n_la * 100.0)
    else:
        recall = 100.0
    missing = lineart & ~covered
    miss_yx = np.argwhere(missing)
    miss_clusters = _cluster_points(miss_yx, radius=6, top=8)
    m["lineart_px"] = n_la
    m["outline_recall"] = round(recall, 1)
    m["missing_count"] = int(missing.sum())
    m["missing_clusters"] = miss_clusters

    return m


def _kmeans2(src_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """2クラスタk-means(決定論的)。遠い2点を初期中心にする。"""
    n = len(src_lab)
    if n < 8:
        return None
    # 最遠点対を大まかに: 中心から最遠点、その点から最遠点
    c0i = int(np.argmax(((src_lab - src_lab.mean(axis=0)) ** 2).sum(1)))
    c1i = int(np.argmax(((src_lab - src_lab[c0i]) ** 2).sum(1)))
    cen = np.stack([src_lab[c0i], src_lab[c1i]])
    for _ in range(2):
        d = ((src_lab[:, np.newaxis, :] - cen[np.newaxis, :, :]) ** 2).sum(2)
        lab = d.argmin(1)
        for j in (0, 1):
            mm = lab == j
            if mm.any():
                cen[j] = src_lab[mm].mean(0)
    return cen


def _output_regions(out_disp: np.ndarray, outline: np.ndarray):
    """出力の塗り(非輪郭)を同色の連結成分に分解する。"""
    fill = out_disp.copy()
    flat = fill.reshape(-1, 3)
    flat[outline.ravel()] = 255, 255, 255  # 輪郭は別色扱いで分断
    regions = []
    # 同色ごとの連結成分
    key = (
        (fill[..., 0].astype(np.int32) >> 1) * 16384
        + (fill[..., 1].astype(np.int32) >> 1) * 128
        + (fill[..., 2].astype(np.int32) >> 1)
    )
    uniq = np.unique(key)
    for k in uniq:
        mask = key == k
        n, cc, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        for cid in range(1, n):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < _COLAPSE_MIN_PX:
                continue
            m = cc == cid
            x, y, ww, hh = (
                int(stats[cid, cv2.CC_STAT_LEFT]),
                int(stats[cid, cv2.CC_STAT_TOP]),
                int(stats[cid, cv2.CC_STAT_WIDTH]),
                int(stats[cid, cv2.CC_STAT_HEIGHT]),
            )
            color = out_disp[m].mean(axis=0)
            regions.append(((x, y, x + ww, y + hh), m, color))
    return regions


def _mask_center(mask: np.ndarray, y0: int, x0: int) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    return int(ys.mean()) + y0, int(xs.mean()) + x0


def _lab_to_rgb8(lab: np.ndarray) -> np.ndarray:
    lab8 = np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)[0, 0]


def _speckle_count(
    out_disp: np.ndarray,
    region_mask: np.ndarray,
    y0: int,
    x0: int,
    out_color,
) -> int:
    """領域内で周囲8近傍がすべて同一色・自身だけ異色の画素(斑)の数。"""
    h, w = out_disp.shape[:2]
    color = np.asarray(out_color, dtype=np.uint8)
    same = (out_disp == color).all(-1)
    non_color = region_mask & ~same
    if not non_color.any():
        return 0
    # 周囲8近傍がすべて同一塗り色
    surround_same = np.ones((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(same)
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            shifted[ys0:ys1, xs0:xs1] = same[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
            surround_same &= shifted
    return int((non_color & surround_same).sum())


def _cluster_points(
    yx: np.ndarray, radius: int = 6, top: int = 8
) -> list[dict]:
    """点群を粗くクラスタリングし、上位の位置と面積を返す。"""
    if len(yx) == 0:
        return []
    pts = yx.astype(np.int32).copy()
    clusters: list[dict] = []
    while len(pts) > 0 and len(clusters) < top:
        seed = pts[0]
        d2 = ((pts - seed) ** 2).sum(1)
        near = d2 <= radius * radius
        members = pts[near]
        clusters.append(
            {
                "pos": [int(members[:, 1].mean()), int(members[:, 0].mean())],
                "count": int(near.sum()),
            }
        )
        pts = pts[~near]
    return clusters


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return r * 0.299 + g * 0.587 + b * 0.114


def format_report(m: dict) -> str:
    """評価結果の人間可読レポートを返す。"""
    lines = []
    lines.append("=== 変換評価レポート ===")
    lines.append(
        f"ΔE平均={m['de_mean']}  ΔE(p95)={m['de_p95']}  ΔE>15割合={m['de_over15_pct']}%"
    )
    lines.append(
        f"最大色占有率: ソース={m['src_top_frac']}% / 出力={m['out_top_frac']}%"
        f" (出力の最大色={m['out_top_color']}, 出力色数={m['out_color_count']})"
    )
    lines.append(f"色収縮(2色以上が1色に潰れた領域): {m['collapse_count']}件")
    for r in m["collapse"]:
        lines.append(
            f"  pos={r['pos']} area={r['area']} split=ΔE{r['split']}"
            f" out={r['out_color']} src={r['src_colors']} frac={r['frac']}"
        )
    lines.append(f"塗り内模様(非支配色>2%の領域): {m['mottle_count']}件 / 斑総数={m['speck_total']}")
    for r in m["mottle"]:
        lines.append(
            f"  pos={r['pos']} area={r['area']} 非支配色={r['other_pct']}% 斑={r['speck']}"
        )
    lines.append(
        f"輪郭カバー率(ソース線画に対する): {m['outline_recall']}%"
        f" (線画{m['lineart_px']}px / 未カバー{m['missing_count']}px)"
    )
    for c in m["missing_clusters"]:
        lines.append(f"  未カバー線画 pos={c['pos']} count={c['count']}")
    return "\n".join(lines)


def save_comparison_pngs(
    src: np.ndarray,
    out: np.ndarray,
    out_dir: str,
    tag: str,
    scale: int = 4,
) -> list[str]:
    """比較用PNGを保存し、パスのリストを返す。

    - source: 元フレーム(グリッド縮小版)をscale倍に拡大
    - pixelart: 変換後(実際の表示色)をscale倍に拡大
    - side_by_side: 左に元・右に変換後
    - outline_overlay: 元フレーム上に変換後の輪郭を赤で重ねたもの
    - missing_lineart: 元フレーム上に未カバーの線画を赤で重ねたもの
    """
    import os
    import re

    os.makedirs(out_dir, exist_ok=True)
    safe = re.sub(r"[^\w\-]+", "_", tag)[:60] or "frame"
    out_disp = PALETTE_RGB[quantize(np.ascontiguousarray(out))].astype(np.uint8)
    src = np.ascontiguousarray(src, dtype=np.uint8)

    src_big = cv2.resize(src, (src.shape[1] * scale, src.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    out_big = cv2.resize(out_disp, (out_disp.shape[1] * scale, out_disp.shape[0] * scale), interpolation=cv2.INTER_NEAREST)

    paths = []

    def _write(img_rgb: np.ndarray, name: str) -> None:
        p = os.path.join(out_dir, f"eval_{safe}_{name}.png")
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if ok:
            with open(p, "wb") as f:
                f.write(buf.tobytes())
            paths.append(p)

    _write(src_big, "source")
    _write(out_big, "pixelart")

    gap = np.full((src_big.shape[0], 8, 3), 40, dtype=np.uint8)
    side = np.concatenate([src_big, gap, out_big], axis=1)
    _write(side, "side_by_side")

    overlay = src_big.copy()
    outline = (out == OUTLINE_RGB).all(-1)
    obig = cv2.resize(
        outline.astype(np.uint8) * 255,
        (overlay.shape[1], overlay.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    overlay[obig > 0] = (255, 60, 60)
    _write(overlay, "outline_overlay")

    gray_s = _rgb_to_gray(src)
    lineart = _source_lineart(gray_s)
    covered = cv2.dilate(
        outline.astype(np.uint8), np.ones((3, 3), np.uint8)
    ).astype(bool)
    miss = lineart & ~covered
    miss_big = cv2.resize(
        miss.astype(np.uint8) * 255,
        (overlay.shape[1], overlay.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    overlay2 = src_big.copy()
    overlay2[miss_big > 0] = (255, 200, 60)
    _write(overlay2, "missing_lineart")

    return paths
