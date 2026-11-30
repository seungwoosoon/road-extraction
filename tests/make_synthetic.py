"""파이프라인 검증용 합성 데이터.

- DeepGlobe 흉내: *_sat.jpg / *_mask.png, 256 px
- 좌표 있는 정사영상: EPSG:5186, 0.25 m (학습 GSD 0.5 m와 다르게) + 도로별 참값(차로 수·폭)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import LineString
from shapely.ops import unary_union

LANE_W = 3.25


def background(h, w, rng: np.random.Generator, palette):
    base = np.array(palette, np.float32)
    noise = rng.normal(0, 1, (h // 8 + 1, w // 8 + 1, 1)).repeat(8, 0).repeat(8, 1)[:h, :w]
    img = base + noise * 18 + rng.normal(0, 8, (h, w, 3))
    return img


def draw_roads(img, transform, roads, rng, buildings=0, marks=True):
    """roads: [(center LineString, n_lanes)] → 아스팔트 + 차선, 그리고 도로와 비슷한 색의 건물(헷갈리게)."""
    h, w = img.shape[:2]
    surf = unary_union([c.buffer(n * LANE_W / 2, cap_style="flat") for c, n in roads])
    road = rasterize([(surf, 1)], out_shape=(h, w), transform=transform, dtype="uint8").astype(bool)
    for _ in range(buildings):  # 회색 지붕·주차장 — 도로와 색이 비슷한 방해물
        x0, y0 = transform * (rng.uniform(0, w), rng.uniform(0, h))
        bw, bh = rng.uniform(8, 30), rng.uniform(8, 30)
        from shapely.geometry import box
        b = box(x0, y0 - bh, x0 + bw, y0)
        m = rasterize([(b, 1)], out_shape=(h, w), transform=transform, dtype="uint8").astype(bool) & ~road
        img[m] = np.array([105, 105, 110]) + rng.normal(0, 10, (m.sum(), 3))
    img[road] = np.array([72, 72, 76]) + rng.normal(0, 7, (road.sum(), 3))
    if marks:
        lines = []
        for c, n in roads:
            for i in range(1, n):
                lines.append(c.offset_curve((i - n / 2) * LANE_W).buffer(0.08))
        if lines:
            mk = rasterize([(unary_union(lines), 1)], out_shape=(h, w), transform=transform,
                           dtype="uint8", all_touched=True).astype(bool) & road
            img[mk] = 225
    return np.clip(img, 0, 255).astype(np.uint8), road


def make_deepglobe(out: Path, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    gsd, size = 0.5, 256
    t = from_origin(0, size * gsd, gsd, gsd)
    for k in range(n):
        roads = []
        for _ in range(rng.integers(1, 4)):
            ang = rng.uniform(0, np.pi)
            cx, cy = rng.uniform(20, 108, 2)
            dx, dy = np.cos(ang) * 200, np.sin(ang) * 200
            roads.append((LineString([(cx - dx, cy - dy), (cx + dx, cy + dy)]), int(rng.integers(1, 6))))
        pal = [rng.uniform(60, 120), rng.uniform(90, 140), rng.uniform(50, 100)]
        img, road = draw_roads(background(size, size, rng, pal), t, roads, rng, buildings=int(rng.integers(0, 6)))
        Image.fromarray(img).save(out / f"{k}_sat.jpg", quality=92)
        Image.fromarray(road.astype(np.uint8) * 255).save(out / f"{k}_mask.png")


def make_korea(out: Path, seed: int = 1):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    gsd, W, H = 0.25, 2400, 2000                    # 600 m × 500 m
    x0, y0 = 168000.0, 545000.0                       # 인천 부근 EPSG:5186 좌표
    t = from_origin(x0, y0 + H * gsd, gsd, gsd)
    roads = {
        "A": (LineString([(x0 - 10, y0 + 380), (x0 + 610, y0 + 370)]), 4),
        "B": (LineString([(x0 + 150, y0 - 10), (x0 + 160, y0 + 510)]), 2),
        "C": (LineString([(x0 + 300, y0 - 10), (x0 + 480, y0 + 200), (x0 + 610, y0 + 260)]), 6),
        "D": (LineString([(x0 + 160, y0 + 120), (x0 + 330, y0 + 120)]), 2),
    }
    img, road = draw_roads(background(H, W, rng, [95, 120, 80]), t, list(roads.values()), rng, buildings=120)
    with rasterio.open(out / "ortho_5186.tif", "w", driver="GTiff", width=W, height=H, count=3, dtype="uint8",
                       crs="EPSG:5186", transform=t, compress="deflate") as dst:
        dst.write(np.transpose(img, (2, 0, 1)))

    truth = {k: dict(lanes=n, width_m=n * LANE_W) for k, (_, n) in roads.items()}
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2))
    gpd.GeoDataFrame([dict(name=k, lanes=n, geometry=c) for k, (c, n) in roads.items()],
                     crs="EPSG:5186").to_file(out / "true_centerline.shp", encoding="utf-8")
    # 참값 도로 면(모든 도로, 0.25 m 격자) — 오라클 검사용
    with rasterio.open(out / "true_road_5186.tif", "w", driver="GTiff", width=W, height=H, count=1,
                       dtype="uint8", crs="EPSG:5186", transform=t) as dst:
        dst.write(road.astype(np.uint8)[None])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/_synthetic")
    ap.add_argument("--n-dg", type=int, default=96)
    a = ap.parse_args()
    root = Path(a.out)
    make_deepglobe(root / "deepglobe" / "train", a.n_dg)
    make_korea(root / "korea")
    print("synthetic data →", root)
