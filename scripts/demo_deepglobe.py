"""DeepGlobe 검증 영상 몇 장 → 모델별 예측 + 중심선(차로 수 색) 그림.

  python scripts/demo_deepglobe.py --deepglobe data/deepglobe \
      --ckpt "U-Net=runs/unet_r34/best.pt" "SegFormer=runs/segformer_b2/best.pt" --n 6 --out figs

학습 때와 같은 시드로 나눈 검증 세트에서만 고른다(학습에 안 쓴 영상).
DeepGlobe는 좌표 없는 JPG라 0.5 m 격자의 지역 좌표로 벡터화한다.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadseg.data import deepglobe_ids, split_ids  # noqa: E402
from roadseg.infer import predict_array  # noqa: E402
from roadseg.metrics import RoadMetrics  # noqa: E402
from roadseg.models import load_checkpoint  # noqa: E402
from roadseg.vectorize import centerlines, clean_mask  # noqa: E402

LANE_COLORS = {1: (255, 255, 0), 2: (0, 255, 255), 3: (0, 140, 255), 4: (255, 0, 255), 5: (255, 120, 0)}
LEGEND = "centerline color = estimated lanes: 1 yellow / 2 cyan / 3 blue / 4 magenta / 5 orange / 6+ white"


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _overlay(rgb, mask, color, alpha=0.45):
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1 - alpha) + np.array(color) * alpha
    return out.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepglobe", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="이름=best.pt (여러 개면 나란히 비교)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ids", nargs="*", help="특정 이미지 id만")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--panel", type=int, default=360, help="패널 한 칸 크기(px)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    models = []
    for item in a.ckpt:
        name, path = item.split("=", 1)
        m, ck = load_checkpoint(path, a.device)
        models.append((name, m, ck))
    targs = models[0][2]["args"]
    gsd = models[0][2].get("gsd", 0.5)

    ids = deepglobe_ids(a.deepglobe)
    if targs.get("max_images"):
        ids = sorted(ids)[: targs["max_images"]]
    _, val = split_ids(ids, targs.get("val_ratio", 0.1), targs.get("seed", 0))
    if a.ids:
        val = [s for s in val if Path(s).name in set(a.ids)]
    else:
        val = random.Random(a.seed).sample(val, min(a.n, len(val)))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P, font, small = a.panel, _font(15), _font(12)
    rows = []
    for stem in val:
        img = np.asarray(Image.open(stem + "_sat.jpg").convert("RGB"))
        gt = np.asarray(Image.open(stem + "_mask.png").convert("L")) > 127
        h, w = gt.shape
        panels = [("image", img), ("label", _overlay(img, gt, (0, 255, 0)))]
        lines = None
        for name, model, _ in models:
            prob = predict_array(model, img, tile=1024 if max(h, w) >= 1024 else 512, overlap=0,
                                 batch=1, device=a.device)
            pred = prob >= a.thr
            mt = RoadMetrics(relax_px=2.0 / gsd, buffer_px=2.0 / gsd)
            mt.update(pred, gt)
            r = mt.compute()
            panels.append((f"{name}  IoU {r['iou']:.2f}  CLQ {r['cl_quality']:.2f}", _overlay(img, pred, (255, 40, 40))))
            mask = clean_mask(pred, gsd, min_area_m2=100)
            lines = centerlines(mask, from_origin(0, h * gsd, gsd, gsd), None, gsd)
        # 마지막 모델 패널에 중심선
        ims = [Image.fromarray(p).resize((P, P), Image.BILINEAR) for _, p in panels]
        d, s = ImageDraw.Draw(ims[-1]), P / w
        for geom, lanes in zip(lines.geometry, lines["lanes_est"]):
            xy = np.asarray(geom.coords)
            cols, rws = xy[:, 0] / gsd, (h * gsd - xy[:, 1]) / gsd
            d.line(list(zip(cols * s, rws * s)), fill=LANE_COLORS.get(int(lanes), (255, 255, 255)), width=3)
        rows.append((Path(stem).name, [t for t, _ in panels], ims))

    pad, title = 8, 22
    W = pad + len(rows[0][2]) * (P + pad)
    H = pad + len(rows) * (P + title + pad) + 24
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    for i, (sid, titles, ims) in enumerate(rows):
        y = pad + i * (P + title + pad)
        for j, (t, im) in enumerate(zip(titles, ims)):
            x = pad + j * (P + pad)
            canvas.paste(im, (x, y + title))
            dr.text((x, y + 3), t if j else f"{t}  #{sid}", fill=(0, 0, 0), font=font)
    dr.text((pad, H - 20), LEGEND, fill=(60, 60, 60), font=small)
    path = out / "deepglobe_val_examples.png"
    canvas.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
