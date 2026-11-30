"""정사영상 한 장 → 도로 확률 / 도로 면 폴리곤 / 중심선(폭·차로 수) 파일.

  python scripts/predict.py --ckpt runs/unet/best.pt --image ortho.tif --out out/inha

출력 (out/):
  prob.tif            도로 확률 0~255, 학습 GSD 격자
  mask.tif            정리된 도로 마스크 0/1
  roads_polygon.shp   도로 면 (area_m2)
  centerline.shp      도로 중심선 (length_m, width_m, lanes_est) — 교차점 좌표 공유
  summary.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadseg.geo import write_like  # noqa: E402
from roadseg.infer import predict_geotiff  # noqa: E402
from roadseg.models import load_checkpoint  # noqa: E402
from roadseg.vectorize import centerlines, clean_mask, mask_to_polygons  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True, help="정사영상 GeoTIFF (투영좌표계 권장, 예: EPSG:5186)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gsd", type=float, help="추론 GSD(m). 기본: 체크포인트의 학습 GSD")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--block", type=int, default=4096, help="한 번에 메모리에 올릴 블록 크기(px)")
    ap.add_argument("--tta", action="store_true", help="뒤집기 4방향 평균(느리지만 안정적)")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-area", type=float, default=200.0, help="이보다 작은 도로 조각 제거(m²)")
    ap.add_argument("--prune", type=float, default=15.0, help="이보다 짧은 막다른 가지 제거(m)")
    ap.add_argument("--lane-width", type=float, default=3.25, help="차로 수 추정에 쓸 차로 폭(m)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load_checkpoint(a.ckpt, a.device)
    gsd = a.gsd or ck.get("gsd", 0.5)

    t0 = time.time()
    grid = predict_geotiff(model, a.image, str(out / "prob.tif"), gsd, a.tile, a.overlap, a.bs, a.device, a.tta,
                           block=a.block)
    t_inf = time.time() - t0

    with rasterio.open(out / "prob.tif") as src:
        prob = src.read(1).astype(np.float32) / 255
        transform, crs = src.transform, src.crs
    mask = clean_mask(prob >= a.thr, gsd, a.min_area)
    write_like(str(out / "mask.tif"), mask.astype(np.uint8), transform, crs)

    polys = mask_to_polygons(mask, transform, crs, gsd)
    lines = centerlines(mask, transform, crs, gsd, prune_m=a.prune, lane_width_m=a.lane_width)
    polys.to_file(out / "roads_polygon.shp", encoding="utf-8")
    lines.to_file(out / "centerline.shp", encoding="utf-8")
    t_all = time.time() - t0

    area_km2 = grid["width"] * grid["height"] * gsd ** 2 / 1e6
    summary = dict(
        image=a.image, ckpt=a.ckpt, model=ck["model_name"], gsd=gsd, crs=str(crs), area_km2=round(area_km2, 3),
        road_area_ratio=round(float(mask.mean()), 4), road_length_km=round(float(lines.length.sum()) / 1000, 2),
        n_segments=int(len(lines)), lanes_hist={int(k): int(v) for k, v in lines["lanes_est"].value_counts().sort_index().items()}
        if len(lines) else {},
        sec_inference=round(t_inf, 1), sec_total=round(t_all, 1), tta=a.tta, thr=a.thr,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
