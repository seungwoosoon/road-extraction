"""큰 정사영상 추론: 학습 GSD로 리샘플 → 블록 단위로 읽기 → 블록 안에서 겹치는 슬라이딩 윈도우.

- 블록(기본 4096 px) 단위로 처리해 수십 km² 영상도 메모리가 일정하다.
- 블록 경계엔 halo(=overlap)만큼 주변을 더 읽어서 경계에서 도로가 끊기지 않게 한다.
- 타일 가장자리는 문맥이 부족해 덜 믿는다(사인 가중치), 겹친 부분은 가중 평균.
"""
from __future__ import annotations

import math

import numpy as np
import rasterio
import torch
from rasterio.windows import Window

from .data import to_tensor
from .geo import global_stretch, open_at_gsd, read_rgb


def _tile_weight(t: int) -> np.ndarray:
    w = np.sin(np.linspace(0, math.pi, t + 2)[1:-1])
    return np.maximum(np.outer(w, w), 0.05).astype(np.float32)


def _tta(model, x: torch.Tensor, tta: bool) -> torch.Tensor:
    if not tta:
        return torch.sigmoid(model(x))
    out = 0
    for dims in ([], [3], [2], [2, 3]):  # 원본, 좌우, 상하, 둘 다
        xi = torch.flip(x, dims) if dims else x
        yi = torch.sigmoid(model(xi))
        out = out + (torch.flip(yi, dims) if dims else yi)
    return out / 4


@torch.no_grad()
def predict_array(model, img: np.ndarray, tile: int = 1024, overlap: int = 256, batch: int = 4,
                  device: str = "cpu", tta: bool = False, amp: bool = True) -> np.ndarray:
    """(H,W,3) uint8 → (H,W) 도로 확률."""
    if tile % 32:
        raise ValueError("tile은 32의 배수여야 합니다")
    h, w = img.shape[:2]
    stride = tile - overlap
    hp = tile if h <= tile else math.ceil((h - tile) / stride) * stride + tile
    wp = tile if w <= tile else math.ceil((w - tile) / stride) * stride + tile
    mode = "reflect" if (hp - h < h and wp - w < w) else "constant"
    img = np.pad(img, ((0, hp - h), (0, wp - w), (0, 0)), mode=mode)

    acc = np.zeros((hp, wp), np.float32)
    wsum = np.zeros((hp, wp), np.float32)
    wt = _tile_weight(tile)
    coords = [(y, x) for y in range(0, hp - tile + 1, stride) for x in range(0, wp - tile + 1, stride)]
    use_amp = amp and device.startswith("cuda")
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        x = torch.stack([to_tensor(img[y:y + tile, x:x + tile]) for y, x in chunk]).to(device)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            p = _tta(model, x, tta).float().cpu().numpy()[:, 0]
        for (y, x0), pi in zip(chunk, p):
            acc[y:y + tile, x0:x0 + tile] += pi * wt
            wsum[y:y + tile, x0:x0 + tile] += wt
    return (acc / np.maximum(wsum, 1e-6))[:h, :w]


def predict_geotiff(model, src_path: str, out_path: str, gsd: float, tile: int = 1024,
                    overlap: int = 256, batch: int = 4, device: str = "cpu", tta: bool = False,
                    block: int = 4096, log=print) -> dict:
    """정사영상 → 도로 확률 GeoTIFF(uint8, 0~255, 학습 GSD 격자). 반환: 격자 정보."""
    with open_at_gsd(src_path, gsd) as vrt:
        stretch = global_stretch(vrt)
        H, W = vrt.height, vrt.width
        profile = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=vrt.crs,
                       transform=vrt.transform, compress="deflate")
        if min(H, W) >= 512:
            profile.update(tiled=True, blockxsize=512, blockysize=512)
        blocks = [(by, bx) for by in range(0, H, block) for bx in range(0, W, block)]
        log(f"[predict] {W}x{H}px @ {gsd} m ({W * gsd / 1000:.2f} x {H * gsd / 1000:.2f} km), "
            f"블록 {len(blocks)}개")
        with rasterio.open(out_path, "w", **profile) as dst:
            for k, (by, bx) in enumerate(blocks, 1):
                bh, bw = min(block, H - by), min(block, W - bx)
                y0, x0 = max(0, by - overlap), max(0, bx - overlap)
                y1, x1 = min(H, by + bh + overlap), min(W, bx + bw + overlap)
                img, valid = read_rgb(vrt, Window(x0, y0, x1 - x0, y1 - y0), stretch)
                out = np.zeros((bh, bw), np.uint8)
                if valid.any():
                    prob = predict_array(model, img, tile, overlap, batch, device, tta)
                    prob[~valid] = 0
                    out = np.round(prob[by - y0:by - y0 + bh, bx - x0:bx - x0 + bw] * 255).astype(np.uint8)
                dst.write(out, 1, window=Window(bx, by, bw, bh))
                log(f"  block {k}/{len(blocks)}")
        return dict(width=W, height=H, transform=vrt.transform, crs=vrt.crs, gsd=gsd)
