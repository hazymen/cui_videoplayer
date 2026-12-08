"""8bitイラスト風変換の受入基準(H1-H7)検証スクリプト。

合成アニメ風フレーム(平坦塗り+陰影+輪郭構造)を使い、確定仕様の
受入基準を自動計測する。実行: .venv\\Scripts\\python.exe tests\\verify_8bit.py
"""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cui_player.pixelart import OUTLINE_RGB, PixelArtProcessor  # noqa: E402

GW, GH = 160, 90
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    status = "✅" if ok else "❌"
    print(f"{status} {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def make_source_frame(with_noise: bool = False, seed: int = 0) -> np.ndarray:
    """1280x720の合成アニメ風フレーム(RGB)を作る。

    空・地面・建物・窓・木・雲・キャラ(髪/顔/影/目/ハイライト)の
    平坦塗り+細線構造で構成する(OP相当のディテール密度)。
    """
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:480] = (135, 206, 235)  # 空(水色)
    img[480:] = (139, 115, 85)   # 地面(茶)
    # 雲
    cv2.ellipse(img, (200, 120), (140, 60), 0, 0, 360, (240, 245, 250), -1)
    cv2.ellipse(img, (1080, 90), (110, 45), 0, 0, 360, (240, 245, 250), -1)
    cv2.ellipse(img, (860, 190), (80, 35), 0, 0, 360, (245, 248, 252), -1)
    # 建物(灰色)と窓(明るい黄緑のガラス)
    cv2.rectangle(img, (40, 260), (360, 480), (160, 165, 175), -1)
    for wy in range(290, 460, 60):
        for wx in range(70, 340, 70):
            cv2.rectangle(img, (wx, wy), (wx + 40, wy + 30), (200, 230, 200), -1)
    # 木(緑の円+幹)
    cv2.circle(img, (1100, 430), 90, (60, 120, 60), -1)
    cv2.circle(img, (1170, 380), 60, (70, 135, 70), -1)
    cv2.rectangle(img, (1085, 480), (1110, 560), (90, 60, 40), -1)
    # キャラ: 髪(暗い紺)
    cv2.ellipse(img, (640, 300), (180, 200), 0, 0, 360, (40, 40, 90), -1)
    # 顔(肌色)
    cv2.ellipse(img, (640, 340), (110, 120), 0, 0, 360, (255, 220, 180), -1)
    # 影(顔の右半分: 輝度×0.55相当の暗い肌色)
    cv2.ellipse(img, (690, 340), (55, 120), 0, -90, 90, (150, 120, 100), -1)
    # 髪のハイライト
    cv2.ellipse(img, (600, 180), (60, 40), 20, 0, 360, (90, 90, 150), -1)
    # 目(暗色の小構造)
    cv2.circle(img, (610, 330), 10, (30, 30, 40), -1)
    cv2.circle(img, (680, 330), 10, (30, 30, 40), -1)
    # 口(細線)
    cv2.line(img, (625, 400), (660, 400), (120, 80, 70), 2)
    # 服(赤)
    cv2.ellipse(img, (640, 560), (140, 110), 0, 0, 360, (180, 60, 60), -1)
    # 主線(アニメの線画): キャラ・木・建物の輪郭に暗いストローク
    dark = (35, 30, 40)
    cv2.ellipse(img, (640, 300), (180, 200), 0, 0, 360, dark, 5)
    cv2.ellipse(img, (640, 340), (110, 120), 0, 0, 360, dark, 4)
    cv2.ellipse(img, (640, 560), (140, 110), 0, 0, 360, dark, 5)
    cv2.circle(img, (1100, 430), 90, dark, 4)
    cv2.rectangle(img, (40, 260), (360, 480), dark, 4)
    # 髪の束(毛流れの線)
    for dy in (-40, 0, 40):
        cv2.ellipse(
            img, (640 + dy, 120), (90, 130), 0, 200, 300, dark, 4
        )
    # 眉・鼻の線
    cv2.line(img, (590, 305), (625, 298), dark, 3)
    cv2.line(img, (665, 298), (700, 305), dark, 3)
    cv2.line(img, (640, 350), (640, 375), dark, 3)
    # 服の皺
    cv2.line(img, (560, 520), (590, 600), dark, 4)
    cv2.line(img, (700, 510), (680, 600), dark, 4)
    # 電柱と電線(OPの定番シーン)
    cv2.rectangle(img, (900, 200), (930, 560), (110, 100, 95), -1)
    cv2.line(img, (915, 230), (1280, 180), (110, 100, 95), 3)
    cv2.line(img, (915, 260), (1280, 220), (110, 100, 95), 3)
    cv2.line(img, (915, 250), (0, 300), (110, 100, 95), 3)
    if with_noise:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 3, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def to_grid(src: np.ndarray) -> np.ndarray:
    """本番レンダラーと同じ1段INTER_AREAでグリッドへ縮小する。"""
    return cv2.resize(src, (GW, GH), interpolation=cv2.INTER_AREA)


def outline_metrics(out: np.ndarray) -> dict[str, float]:
    """輪郭マスクの密度・太線・単一穴・孤立点を計測する。

    2x2塊は「元の線幅が太い暗線構造」の痕跡も含むため参考値とし、
    重複線の本体判定は「3x3の中の単一穴(太線内部の残り塗り)」で行う。
    孤立点は、意図的なドット(=8近傍が同一色の塗りに囲まれた点)を除いて
    数える(目・口などの点描は線ではなくドットとして正しい)。
    """
    mask = (out == OUTLINE_RGB).all(axis=-1)
    density = float(mask.mean() * 100.0)
    m = mask.astype(np.uint8)
    blocks = (
        m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    )
    thick = float(blocks.sum())
    # 単一穴: 上下左右がすべて輪郭の非輪郭画素(太線内部の残り塗り)
    up = np.zeros_like(m)
    down = np.zeros_like(m)
    left = np.zeros_like(m)
    right = np.zeros_like(m)
    up[1:, :] = m[:-1, :]
    down[:-1, :] = m[1:, :]
    left[:, 1:] = m[:, :-1]
    right[:, :-1] = m[:, 1:]
    holes = int((~mask & (up & down & left & right)).sum())
    # 8近傍に輪郭が1つもない孤立点
    nb = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb |= np.roll(np.roll(m, dy, 0), dx, 1)
    iso = m & (nb == 0)
    # 意図的ドットの除外: 8近傍がすべて同一色の塗り
    dot = np.zeros(iso.shape, dtype=bool)
    same = np.ones(iso.shape, dtype=bool)
    ref = np.zeros((*iso.shape, 3), dtype=np.int32)
    ys, xs = np.nonzero(iso)
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1 = max(0, y - 1), min(out.shape[0], y + 2)
        x0, x1 = max(0, x - 1), min(out.shape[1], x + 2)
        neigh = out[y0:y1, x0:x1].reshape(-1, 3)
        keep = ~((neigh == OUTLINE_RGB).all(axis=-1))
        n_keep = int(keep.sum())
        if n_keep == 0:
            dot[y, x] = True
            continue
        colors = neigh[keep]
        same[y, x] = bool((colors == colors[0]).all())
        if same[y, x]:
            dot[y, x] = True
    isolated = int((iso & ~dot).sum())
    return {
        "density": density,
        "thick2x2": thick,
        "holes": holes,
        "isolated": isolated,
        "dots": int(iso.sum()) - isolated,
        "outline_px": int(m.sum()),
    }


def main() -> int:
    src = make_source_frame()
    grid = to_grid(src)
    proc = PixelArtProcessor(params={"grid_w": float(GW), "grid_h": float(GH)})

    # --- 基本動作: 形状・決定論性 ---
    out1 = proc.process(grid.copy())
    out2 = proc.process(grid.copy())
    check("形状保持", out1.shape == grid.shape, f"{out1.shape}")
    det = float((out1 != out2).mean() * 100.0)
    check("決定論性(同一入力→同一出力)", det == 0.0, f"差分={det:.2f}%")

    # --- H2/H3/H4: 輪郭の品質 ---
    m = outline_metrics(out1)
    check(
        "H2 輪郭密度 3-10%",
        3.0 <= m["density"] <= 10.0,
        f"密度={m['density']:.2f}% ({m['outline_px']}px)",
    )
    thick_pct = m["thick2x2"] / max(1, m["outline_px"]) * 100.0
    check("H3 重複線なし(単一穴≈0・2x2塊≤2%)", m["holes"] == 0 and thick_pct <= 2.0,
          f"単一穴={m['holes']} 2x2塊={m['thick2x2']} ({thick_pct:.2f}%)")
    iso_pct = m["isolated"] / max(1, m["outline_px"]) * 100.0
    check("H4 孤立輪郭点 ≤0.5%", iso_pct <= 0.5, f"孤立点={m['isolated']} ({iso_pct:.2f}%, 意図的ドット={m['dots']})")

    # --- H5: 領域内のユニーク色数 ≤3 ---
    # 既知の領域(顔の明部/影/空/地面/髪)の中央付近の塗りを確認する
    probes = {
        "顔(明部)": (640, 340),
        "顔(影)": (700, 340),
        "空": (1000, 100),
        "地面": (1000, 600),
        "髪": (640, 200),
    }
    sx = 1280 / GW
    sy = 720 / GH
    bad = []
    for name, (px, py) in probes.items():
        gx, gy = int(px / sx), int(py / sy)
        patch = out1[max(0, gy - 2) : gy + 3, max(0, gx - 2) : gx + 3]
        # 輪郭を除いた塗り色の種類
        flat = patch.reshape(-1, 3)
        keep = ~(flat == OUTLINE_RGB).all(axis=-1)
        ncol = len(np.unique(flat[keep], axis=0)) if keep.any() else 0
        if ncol > 3:
            bad.append(f"{name}={ncol}")
    check("H5 領域内ユニーク色 ≤3", not bad, ", ".join(bad) or "全領域OK")

    # --- H6: シーン色数 ≤24(+輪郭色) ---
    flat = out1.reshape(-1, 3)
    keep = ~(flat == OUTLINE_RGB).all(axis=-1)
    ncol = len(np.unique(flat[keep], axis=0)) if keep.any() else 0
    check("H6 シーン色数 ≤24", ncol <= 24, f"使用色数={ncol}")

    # --- H1: 静止シーンの安定性(ノイズσ3) ---
    proc2 = PixelArtProcessor(params={"grid_w": float(GW), "grid_h": float(GH)})
    first = None
    max_change = 0.0
    for i in range(10):
        g = to_grid(make_source_frame(with_noise=True, seed=i))
        o = proc2.process(g)
        if first is not None:
            max_change = max(max_change, float((o != first).mean() * 100.0))
        else:
            first = o
    check("H1 静止シーン変化率 ≤1%(ノイズσ3)", max_change <= 1.0, f"最大変化率={max_change:.2f}%")

    # --- 動きシーン: 移動オブジェクトが更新されること(残像なし) ---
    proc3 = PixelArtProcessor(params={"grid_w": float(GW), "grid_h": float(GH)})
    src_a = make_source_frame()
    out_a = proc3.process(to_grid(src_a))
    # 雲を右へ動かす
    src_b = make_source_frame()
    cv2.ellipse(src_b, (260, 120), (140, 60), 0, 0, 360, (240, 245, 250), -1)
    cv2.rectangle(src_b, (60, 60), (340, 180), (135, 206, 235), -1)
    out_b = proc3.process(to_grid(src_b))
    moved = float((out_a != out_b).mean() * 100.0)
    check("動き領域の更新", moved > 0.0, f"変化率={moved:.2f}%")

    # --- H7: 性能(160x90で≤60ms) ---
    proc4 = PixelArtProcessor(params={"grid_w": float(GW), "grid_h": float(GH)})
    noisy = to_grid(make_source_frame(with_noise=True, seed=99))
    proc4.process(noisy)
    times = []
    for i in range(30):
        g = to_grid(make_source_frame(with_noise=True, seed=100 + i))
        t0 = time.perf_counter()
        proc4.process(g)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    check("H7 変換処理 ≤60ms@160x90", mean_ms <= 60.0, f"平均={mean_ms:.1f}ms")

    # --- カット検出: 別シーンでパレット再構築 ---
    src_c = make_source_frame()
    src_c[:] = (200, 60, 60)  # 全面赤のカット
    out_c = proc4.process(to_grid(src_c))
    check(
        "カット検出(全面赤シーン)",
        proc4.last_stats.get("scene_cut", 0.0) == 1.0,
        f"scene_cut={proc4.last_stats.get('scene_cut')}",
    )
    red_ok = float(((out_c == np.array([200, 60, 60], dtype=np.uint8)).all(axis=-1)).mean() * 100.0)
    check("カット後のパレット再構築", red_ok > 80.0, f"赤占有率={red_ok:.1f}%")

    print()
    if FAILURES:
        print(f"失敗: {len(FAILURES)}項目: {', '.join(FAILURES)}")
        return 1
    print("全項目合格")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
