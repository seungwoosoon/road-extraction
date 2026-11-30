"""모델 없이 검증할 수 있는 부분: 해상도(GSD)·좌표 처리, 골격 그래프, 폭·차로 수, 지표.
`python tests/test_pipeline.py` (합성 데이터가 없으면 먼저 만든다)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
from roadseg.geo import open_at_gsd  # noqa: E402
from roadseg.metrics import RoadMetrics  # noqa: E402
from roadseg.vectorize import centerlines  # noqa: E402

SYN = ROOT / "tests" / "_synthetic" / "korea"
if not (SYN / "truth.json").exists():  # 합성 데이터가 없으면 먼저 만든다
    sys.path.insert(0, str(ROOT / "tests"))
    from make_synthetic import make_korea  # noqa: E402
    make_korea(SYN)


def test_cross_junction_shares_one_node():
    """'+' 모양 도로 → 교차점에서 만나는 중심선 4개, 모두 같은 좌표를 공유해야 경로 그래프가 된다."""
    m = np.zeros((201, 201), bool)
    m[95:106, :] = True
    m[:, 95:106] = True
    g = centerlines(m, from_origin(0, 201, 1, 1), "EPSG:5186", gsd=1.0, prune_m=5)
    assert len(g) == 4, len(g)
    ends = [tuple(np.round(c, 6)) for ln in g.geometry for c in (ln.coords[0], ln.coords[-1])]
    shared = max(set(ends), key=ends.count)
    assert ends.count(shared) == 4
    assert all(abs(w - 11) <= 1.0 for w in g["width_m"]), g["width_m"].tolist()


def test_gsd_and_lane_estimate():
    """정답 도로 면(EPSG:5186, 0.25 m)을 학습 GSD 0.5 m로 바꿔 벡터화 → 2·4·6차로 도로의 차로 수가 맞는지.
    해상도 변환이나 좌표 처리가 틀리면 폭이 2배로 나오거나 선이 엉뚱한 곳에 생긴다."""
    truth = json.loads((SYN / "truth.json").read_text())
    true_lines = gpd.read_file(SYN / "true_centerline.shp")
    with open_at_gsd(str(SYN / "true_road_5186.tif"), 0.5, Resampling.nearest) as v:
        mask = v.read(1).astype(bool)
        tr, crs = v.transform, v.crs
    g = centerlines(mask, tr, crs, gsd=0.5)
    for name, info in truth.items():
        tl = true_lines.loc[true_lines["name"] == name, "geometry"].iloc[0]
        near = g[g.geometry.apply(lambda ln: tl.distance(ln.interpolate(0.5, normalized=True)) < 3)]
        assert len(near), f"{name} 중심선 없음"
        lanes = np.average(near["lanes_est"], weights=near.length)
        assert abs(lanes - info["lanes"]) < 0.5, (name, lanes, info["lanes"])


def test_metrics_perfect_and_shifted():
    gt = np.zeros((100, 100), bool)
    gt[45:55, :] = True
    m = RoadMetrics(relax_px=3, buffer_px=3)
    m.update(gt, gt)
    r = m.compute()
    assert r["iou"] == 1 and r["cl_quality"] == 1
    m = RoadMetrics(relax_px=3, buffer_px=3)
    m.update(np.roll(gt, 2, axis=0), gt)  # 2 px 어긋남: IoU는 떨어지지만 완화·중심선 지표는 유지
    r = m.compute()
    assert r["iou"] < 0.7 and r["relaxed_f1"] > 0.99 and r["cl_quality"] > 0.99, r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
