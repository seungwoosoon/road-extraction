"""GeoTIFF 입출력. 핵심은 '학습 GSD로 맞추기':
학습 데이터(DeepGlobe)는 0.5 m인데 국내 항공 정사영상은 0.25 m(또는 0.51 m)라서,
같은 도로가 픽셀로는 두 배 넓게 보인다. 추론 전에 학습 GSD로 다시 샘플링해야 모델이 본 크기와 같아진다.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform


def _utm_crs(src) -> rasterio.crs.CRS:
    """지리좌표계(도 단위) 영상이면 중심의 UTM 좌표계로 보낸다. GSD를 m로 다루기 위해."""
    from pyproj import CRS
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
    from rasterio.warp import transform_bounds

    w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    info = query_utm_crs_info(datum_name="WGS 84",
                              area_of_interest=AreaOfInterest(w, s, e, n))[0]
    return rasterio.crs.CRS.from_wkt(CRS.from_epsg(info.code).to_wkt())


@contextmanager
def open_at_gsd(path: str, gsd: float, resampling: Resampling = Resampling.bilinear):
    """영상을 gsd(m) 격자로 다시 샘플링한 가상 래스터로 연다. 실제로 읽는 건 요청한 창(window)만."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path}: 좌표계가 없습니다. 정사영상(GeoTIFF)이 맞는지 확인하세요.")
        dst_crs = _utm_crs(src) if src.crs.is_geographic else src.crs
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=gsd)
        # 주의: nodata=0을 강제하면 GDAL이 실제 값 0을 1로 바꿔버린다(마스크 래스터가 전부 1이 됨).
        # 원본에 nodata가 있을 때만 넘기고, 재투영으로 바깥이 생기면 alpha 밴드로 유효 영역을 표시한다.
        kw = {}
        if src.nodata is not None:
            kw.update(src_nodata=src.nodata, nodata=src.nodata)
        elif dst_crs != src.crs:
            kw.update(add_alpha=True)
        with WarpedVRT(src, crs=dst_crs, transform=transform, width=width, height=height,
                       resampling=resampling, **kw) as vrt:
            yield vrt


def global_stretch(ds) -> tuple[float, float] | None:
    """8bit가 아닌 영상은 전체를 축소해서 읽고 2~98% 구간을 한 번만 정한다(창마다 정하면 경계가 생긴다)."""
    if ds.dtypes[0] == "uint8":
        return None
    scale = max(1, max(ds.width, ds.height) // 2048)
    small = ds.read(1, out_shape=(ds.height // scale or 1, ds.width // scale or 1))
    vals = small[small > 0]
    return (float(np.percentile(vals, 2)), float(np.percentile(vals, 98))) if vals.size else (0.0, 1.0)


def read_rgb(ds, window=None, stretch=None) -> tuple[np.ndarray, np.ndarray]:
    """(H,W,3) uint8 영상과 유효 픽셀 마스크를 읽는다. 창은 영상 안쪽이어야 한다(가장자리 패딩은 호출 쪽에서).
    4밴드(RGBN)면 앞 3밴드만 쓴다."""
    bands = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
    arr = ds.read(bands, window=window)
    if arr.dtype != np.uint8:  # 16bit 정사영상 등: global_stretch 구간으로 8bit 변환
        lo, hi = stretch or (0.0, float(np.iinfo(arr.dtype).max if arr.dtype.kind in "ui" else 1.0))
        arr = np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    valid = ds.read_masks(1, window=window) > 0
    return np.transpose(arr, (1, 2, 0)), valid


def write_like(path: str, array: np.ndarray, transform, crs, nodata=None, dtype=None) -> None:
    """2D 또는 (C,H,W) 배열을 압축 GeoTIFF로 저장."""
    arr = array if array.ndim == 3 else array[None]
    profile = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                   dtype=dtype or arr.dtype, crs=crs, transform=transform, nodata=nodata,
                   compress="deflate")
    if min(arr.shape[1:]) >= 512:
        profile.update(tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(profile["dtype"]))
