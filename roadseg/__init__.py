"""항공 정사영상 도로 추출 — 정밀지도가 없는 구간의 차로 단위 내비게이션을 위한 도로 면·중심선·차로 수 추정."""
import os as _os
import sys as _sys


def _drop_foreign_proj() -> None:
    """PostGIS·QGIS 설치기가 시스템 환경변수 PROJ_LIB/PROJ_DATA를 자기 proj.db로 잡아 두면
    rasterio·pyproj가 버전이 안 맞는 DB를 읽다가 'EPSG code is unknown'으로 죽는다.
    현재 파이썬 밖을 가리키면 이 프로세스에서만 지운다(→ 패키지에 들어 있는 proj.db 사용). rasterio보다 먼저 import될 것."""
    prefix = _os.path.normcase(_os.path.abspath(_sys.prefix))
    for key in ("PROJ_LIB", "PROJ_DATA"):
        val = _os.environ.get(key)
        if val and not _os.path.normcase(_os.path.abspath(val)).startswith(prefix):
            del _os.environ[key]


_drop_foreign_proj()

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IGNORE = 255  # 라벨에서 '모름' (정밀지도 범위 밖)
