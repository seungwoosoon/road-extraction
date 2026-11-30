"""도로 확률 래스터 → 지도 객체.

1) 도로 면 폴리곤 (roads_polygon)
2) 도로 중심선 그래프 (centerline): 골격화 → 픽셀 그래프 → 짧은 가지 제거 → 교차로 사이 선분으로 병합.
   교차로에서 만나는 선들은 같은 좌표를 공유하므로 pgRouting 같은 경로 탐색에 바로 넣을 수 있다.
3) 선분마다 도로 폭(m)과 추정 차로 수: 중심선 위 거리변환값 × 2 = 폭, 폭 / 차로 폭(기본 3.25 m).
"""
from __future__ import annotations

from collections import Counter

import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, shape
from shapely.ops import linemerge
from skimage.morphology import skeletonize

_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ------------------------------------------------------------------ mask cleanup
def _drop_small(binary: np.ndarray, min_px: int) -> np.ndarray:
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    if n == 0:
        return binary
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def clean_mask(mask: np.ndarray, gsd: float, min_area_m2: float = 200.0, hole_m2: float = 30.0) -> np.ndarray:
    """작은 오탐 조각 제거, 차량·그림자로 생긴 작은 구멍 메우기."""
    m = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    m = ~_drop_small(~m, max(1, int(hole_m2 / gsd ** 2)))  # 작은 구멍 = 작은 배경 조각
    return _drop_small(m, max(1, int(min_area_m2 / gsd ** 2)))


# ------------------------------------------------------------------ polygons
def mask_to_polygons(mask: np.ndarray, transform, crs, gsd: float) -> gpd.GeoDataFrame:
    geoms = [shape(g).simplify(gsd * 0.5, preserve_topology=True)
             for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=8) if v == 1]
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs)
    gdf["area_m2"] = gdf.area.round(1)
    return gdf


# ------------------------------------------------------------------ skeleton graph
def _neighbor_count(sk: np.ndarray) -> np.ndarray:
    h, w = sk.shape
    p = np.pad(sk, 1).astype(np.uint8)
    n = sum(p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr, dc in _OFFS)
    return n * sk


def _remove_corner_pixels(sk: np.ndarray) -> None:
    """계단 모서리 픽셀 제거: 이웃 둘이 서로 붙어 있으면 그 픽셀은 연결에 필요 없다.
    남겨 두면 가짜 교차점(이웃 3개)과 작은 삼각 고리가 생긴다."""
    h, w = sk.shape
    for r, c in np.argwhere(sk & (_neighbor_count(sk) == 2)):
        ns = [(r + dr, c + dc) for dr, dc in _OFFS
              if 0 <= r + dr < h and 0 <= c + dc < w and sk[r + dr, c + dc]]
        if len(ns) == 2 and max(abs(ns[0][0] - ns[1][0]), abs(ns[0][1] - ns[1][1])) == 1:
            sk[r, c] = False


def skeleton_graph(skel: np.ndarray):
    """1픽셀 골격 → (노드 좌표[(r,c)], 간선[(a, b, 경로 픽셀들)]).
    노드 = 끝점(이웃 1개) + 교차점 덩어리(이웃 3개 이상, 붙어 있는 것끼리 하나로)."""
    sk = skel.astype(bool).copy()
    _remove_corner_pixels(sk)
    h, w = sk.shape
    nb = _neighbor_count(sk)
    is_node = sk & (nb != 2)
    junc = sk & (nb >= 3)
    lab, nj = ndimage.label(junc, structure=np.ones((3, 3)))
    node_id = np.full((h, w), -1, np.int64)
    node_id[junc] = lab[junc] - 1
    ends = np.argwhere(sk & (nb <= 1))
    for k, (r, c) in enumerate(ends):
        node_id[r, c] = nj + k
    node_rc = []
    if nj:
        node_rc += [tuple(map(float, rc)) for rc in ndimage.center_of_mass(junc, lab, range(1, nj + 1))]
    node_rc += [(float(r), float(c)) for r, c in ends]

    def nbrs(r, c):
        for dr, dc in _OFFS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and sk[rr, cc]:
                yield rr, cc

    visited = np.zeros((h, w), bool)
    edges, direct = [], set()
    for r, c in np.argwhere(is_node):
        a = node_id[r, c]
        for q in nbrs(r, c):
            if is_node[q]:
                b = node_id[q]
                key = (min(a, b), max(a, b))
                if a != b and key not in direct:
                    direct.add(key)
                    edges.append((a, b, [(r, c), q]))
                continue
            if visited[q]:
                continue
            path, prev, cur, end = [(r, c), q], (r, c), q, None
            visited[q] = True
            while True:
                nxt = None
                for s in nbrs(*cur):
                    if s == prev:
                        continue
                    if is_node[s]:
                        if node_id[s] == a and len(path) <= 2:
                            continue  # 출발 교차점 덩어리에 다시 닿은 것
                        nxt = s
                        break
                    if not visited[s]:
                        nxt = s
                if nxt is None:
                    break
                path.append(nxt)
                if is_node[nxt]:
                    end = node_id[nxt]
                    break
                visited[nxt] = True
                prev, cur = cur, nxt
            if end is not None and not (end == a and len(path) < 4):
                edges.append((a, end, path))

    # 노드가 하나도 없는 순수 고리(로터리 등)
    for r, c in np.argwhere(sk & ~is_node & ~visited):
        if visited[r, c]:
            continue
        path, prev, cur = [(r, c)], None, (r, c)
        visited[r, c] = True
        while True:
            nxt = next((s for s in nbrs(*cur) if s != prev and not visited[s]), None)
            if nxt is None:
                break
            visited[nxt] = True
            path.append(nxt)
            prev, cur = cur, nxt
        nid = len(node_rc)
        node_rc.append((float(r), float(c)))
        edges.append((nid, nid, path + [(r, c)]))
    return node_rc, edges


def _length(pts) -> float:
    a = np.asarray(pts, float)
    return float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0


def centerlines(mask: np.ndarray, transform, crs, gsd: float, prune_m: float = 15.0,
                min_len_m: float = 10.0, lane_width_m: float = 3.25) -> gpd.GeoDataFrame:
    """도로 마스크 → 중심선 GeoDataFrame(length_m, width_m, lanes_est)."""
    dist = ndimage.distance_transform_edt(mask)
    node_rc, edges = skeleton_graph(skeletonize(mask))

    # 픽셀 공간 선분, 양 끝은 노드 중심으로 맞춘다(같은 교차점의 선들이 좌표를 공유하도록)
    segs = []
    for a, b, path in edges:
        pts = [node_rc[a]] + [tuple(map(float, p)) for p in path[1:-1]] + [node_rc[b]]
        pts = [(c + 0.5, r + 0.5) for r, c in pts]  # (x=열, y=행), 픽셀 중심
        segs.append((a, b, pts, _length(pts) * gsd))

    # 짧은 가지(한쪽 끝이 막다른 점) 제거 — 골격화가 도로 모서리마다 만드는 잔가지
    deg = Counter()
    for a, b, _, _ in segs:
        deg[a] += 1
        deg[b] += 1
    keep = []
    for a, b, pts, L in segs:
        dead_a, dead_b = deg[a] == 1, deg[b] == 1
        if dead_a and dead_b and L < min_len_m:
            continue
        if (dead_a != dead_b) and L < prune_m:
            continue
        keep.append(pts)
    if not keep:
        return gpd.GeoDataFrame(columns=["length_m", "width_m", "lanes_est", "geometry"],
                                geometry="geometry", crs=crs)

    merged = linemerge(MultiLineString(keep))
    lines = list(merged.geoms) if hasattr(merged, "geoms") else [merged]

    rows, geoms = [], []
    h, w = mask.shape
    for ln in lines:
        xy = np.asarray(ln.coords)
        rr = np.clip(np.floor(xy[:, 1]).astype(int), 0, h - 1)
        cc = np.clip(np.floor(xy[:, 0]).astype(int), 0, w - 1)
        inner = slice(1, -1) if len(xy) > 4 else slice(None)  # 교차점 부근은 폭이 부풀려지므로 제외
        d = dist[rr[inner], cc[inner]]
        d = d[d > 0]
        width_m = max(0.0, (2 * float(np.median(d)) - 1) * gsd) if d.size else 0.0
        mx, my = transform * (xy[:, 0], xy[:, 1])
        g = LineString(np.column_stack([mx, my])).simplify(gsd, preserve_topology=False)
        geoms.append(g)
        rows.append(dict(length_m=round(g.length, 1), width_m=round(width_m, 2),
                         lanes_est=int(max(1, round(width_m / lane_width_m)))))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
