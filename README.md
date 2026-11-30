# 위성영상 도로 추출 — CNN vs Transformer 비교

위성영상에서 도로를 픽셀 단위로 분할하고, 결과를 **도로 중심선 그래프(길이·폭·추정 차로 수)** 로 바꾼다.
같은 크기의 U-Net(CNN)과 SegFormer(Transformer)를 같은 조건에서 학습해 비교했다.

## 왜

[차로 단위 내비게이션(캡스톤)](https://github.com/seungwoosoon/lane-navigation)은 국토지리정보원 정밀도로지도가 있어야 동작한다.
정밀지도가 없는 곳에서도 최소한 **도로가 어디 있고 어떻게 이어지는지**를 영상에서 뽑을 수 있는지 확인하고 싶었다.
결과물은 정밀지도(차로·차선 단위, cm 정확도)가 아니라 **도로 단위의 도로망**이다.

## 설정

| | |
|---|---|
| 데이터 | DeepGlobe Road — 태국·인도네시아·인도 위성영상, 0.5 m, 1024×1024, 6,226장 → 학습 5,604 / 검증 622 (시드 고정) |
| 모델 | **U-Net (ResNet34)** 24.4M vs **SegFormer (MiT-B2)** 24.7M — 파라미터 수를 맞춰 구조 차이만 비교, 둘 다 ImageNet 사전학습 가중치 |
| 학습 | 10에폭, 배치 4, 384 크롭, AdamW + 코사인 학습률, 혼합 정밀도 — RTX 3050 Laptop(4 GB) |
| 손실 | BCE + Dice — 도로는 픽셀의 몇 %뿐이라 BCE만 쓰면 '전부 배경'으로 쏠림 |
| 증강 | 90° 회전·뒤집기, 밝기·대비·채도, 0.75~1.33배 크기 변화 |
| 지표 | 픽셀 IoU·F1, **완화 F1**(2 m 허용 — 경계 1~2 px 차이 보정), **중심선 완전성·정확성·품질**(도로 선을 얼마나 찾았나) |

## 결과 (검증 622장, 최고 에폭 기준)

| 모델 | IoU | F1 | 완화 F1 | 중심선 완전성 | 중심선 정확성 | 중심선 품질 |
|---|---|---|---|---|---|---|
| U-Net (ResNet34) | 0.586 | 0.739 | 0.865 | 0.730 | 0.812 | 0.624 |
| SegFormer (MiT-B2) | **0.609** | **0.757** | **0.888** | **0.764** | **0.834** | **0.663** |

- 같은 크기에서 SegFormer가 모든 지표에서 앞섰고, 차이는 **중심선 완전성(+0.035)·품질(+0.039)** 에서 가장 컸다.
  한 층에서 이미지 전체를 보는 어텐션이 가려지거나 끊긴 도로를 잇는 데 유리하다는 기대와 맞는 방향이다.
- SegFormer는 첫 에폭부터 IoU 0.52로 빨리 올라갔다(U-Net 0.38).
- 참고: 주최 측 기준 모델은 100에폭에 IoU 0.545, 대회 1위 D-LinkNet(ResNet34)은 검증 0.647(이미지별 IoU 평균, 더 긴 학습). 채점 방식이 달라 직접 비교는 아니다.
- 시드 1회 실험이라 0.02~0.04 차이엔 운이 섞여 있을 수 있다.

![학습 곡선](figs/curves.png)

![검증 영상 예시 — 영상 / 정답 / U-Net / SegFormer(중심선 색 = 추정 차로 수)](figs/deepglobe_val_examples.png)

- 나무가 덮은 마을(#344028)에서 SegFormer가 가려진 길을 더 길게 이어 찾았다(중심선 품질 0.61 → 0.68).
- 두 모델 모두 중심선이 중간중간 끊기는 곳이 있다(#566139). 도로망으로 쓰려면 이 끊김이 가장 큰 숙제다.
- 영상엔 보이는데 정답에 없는 흙길을 모델이 찾은 경우가 있다(#566139, #61348). 이런 건 오탐으로 깎여 점수가 실제보다 낮게 나온다.

## 분할 → 도로망

```
위성영상 ─▶ [모델] 픽셀별 도로 확률 ─▶ 0.5 이상 = 도로 ─▶ 작은 조각 제거·구멍 메우기
  ─▶ 골격화(가운데 1 px 선) ─▶ 교차점·끝점 = 노드, 그 사이 선 = 간선 ─▶ 짧은 잔가지 제거
  ─▶ 구간마다 길이·폭(중심선에서 경계까지 거리 × 2)·추정 차로 수(폭 ÷ 3.25 m) ─▶ Shapefile
```

교차점에서 만나는 선들이 같은 좌표를 공유하므로 pgRouting 같은 경로 탐색에 그대로 넣을 수 있다.
좌표 있는 GeoTIFF를 넣으면 학습 해상도(0.5 m)로 리샘플한 뒤 큰 영상도 블록 단위로 처리한다.

## 부딪힌 문제

| 원인 | 해결 |
|---|---|
| 에폭 평균 손실이 0.74에서 멈춤. Dice를 샘플마다 계산해서, 도로 없는 조각은 예측을 거의 0으로 해도 Dice 손실이 0.9 이상으로 고정 → 손실 바닥 + '도로를 덜 칠하라'는 쏠림 | Dice를 배치 전체로 모아 계산 → 2에폭 IoU 0.458 → 0.487 |
| 검증(622장)이 학습보다 오래 걸림 — 중심선 지표의 골격화·거리변환이 CPU에서 영상마다 돌기 때문 | 매 에폭은 픽셀 지표만, 학습이 끝나면 최고 체크포인트로 전체 지표 1회 |
| 해상도 변환용 가상 래스터에 `nodata=0`을 주면 GDAL이 실제 값 0을 1로 바꿔 **마스크가 전부 도로**가 됨 | 원본에 nodata가 있을 때만 넘기고, 재투영으로 바깥이 생기면 alpha 밴드 사용. 합성 데이터 테스트로 발견 |
| PostGIS 설치기가 잡아 둔 시스템 환경변수 `PROJ_LIB`(옛 proj.db)를 rasterio가 읽어 `EPSG code is unknown` | 현재 파이썬 밖을 가리키는 `PROJ_LIB/PROJ_DATA`는 이 프로세스에서만 무시하고 패키지 내장 proj.db 사용 |
| 골격의 계단 모서리 픽셀이 가짜 교차점·작은 고리를 만듦 | 이웃 두 개가 서로 붙어 있는 모서리 픽셀 제거 후 그래프 추적 |

## 실행

CUDA 버전 torch가 깔린 환경에서 (`requirements.txt`는 torch를 건드리지 않는다):

```bash
pip install -r requirements.txt
python tests/test_pipeline.py      # PASS 3줄
python scripts/run_deepglobe.py --deepglobe data/deepglobe --epochs 10 --bs 4 --crop 384
```

`run_deepglobe.py`가 U-Net → SegFormer 학습, `runs/results_deepglobe.csv`, `runs/figs/`(학습 곡선·예시 그림)까지 만든다.
중간에 꺼져도 같은 명령을 다시 실행하면 이어서 학습한다. GPU가 없으면 `notebooks/colab_deepglobe.ipynb`.

좌표 있는 영상에 적용: `python scripts/predict.py --ckpt runs/segformer_b2/best.pt --image ortho.tif --out out/ortho`
→ `roads_polygon.shp`(도로 면), `centerline.shp`(중심선 + 길이·폭·추정 차로 수).

## 구조

```
roadseg/
  models.py     U-Net(ResNet34), SegFormer(MiT-B2)
  data.py       DeepGlobe 데이터셋, 증강
  losses.py     BCE + 배치 Dice
  metrics.py    픽셀·완화·중심선 지표
  infer.py      큰 영상 블록 × 슬라이딩 윈도우 추론
  vectorize.py  마스크 정리 → 도로 면 폴리곤, 골격 그래프 → 중심선·폭·차로 수
  geo.py        GeoTIFF를 학습 해상도로 리샘플해 창 단위로 읽기
scripts/        run_deepglobe(한 번에 실행) / train / demo_deepglobe / predict
tests/          합성 데이터, 단위 테스트, 끝까지 돌려 보는 테스트
notebooks/      colab_deepglobe.ipynb
```

## 한계

- 결과물은 도로 단위 도로망이다. 차선·정지선 같은 정밀지도 요소는 0.5 m 위성영상으로는 보이지 않는다.
- 차로 수는 폭으로만 추정한 값이고, DeepGlobe 라벨엔 차로 정보가 없어 실제 데이터로는 검증하지 못했다(합성 데이터로만 확인).
- 해외 위성영상으로만 학습·평가했다. 국내 항공영상에서는 성능이 다를 수 있다.
- 체크포인트를 검증 점수로 골라 검증 점수가 약간 낙관적이다(DeepGlobe valid/test는 정답 비공개).
- DeepGlobe는 연구·비상업 용도 데이터셋이다.
