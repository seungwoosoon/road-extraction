# 위성영상 도로 추출 — CNN vs Transformer 

위성영상에서 도로를 찾아내고, 결과를 도로망(중심선 + 길이·폭)으로 바꾼다.
크기가 같은 U-Net(CNN)과 SegFormer(Transformer)를 같은 조건으로 학습해 비교했다.

## AI 활용

코드는 AI(Claude)와 함께 작성했다.
무엇을 비교할지(같은 크기의 CNN vs Transformer) 정하고, 학습을 돌리고, 결과를 확인·해석하는 건 직접 했다.
'부딪힌 문제'는 직접 돌리면서 발견했고, AI와 원인을 찾아 고쳤다.

## problem

[차로 단위 내비게이션(캡스톤)](https://github.com/seungwoosoon/lane-navigation)은 정밀도로지도가 있어야 동작한다.
정밀지도가 없는 곳에서도 영상만으로 **도로가 어디 있고 어떻게 이어지는지** 뽑을 수 있는지 확인하고 싶었다.
결과물은 차선 단위 정밀지도가 아니라 도로 단위 도로망이다.

## 데이터·학습

- **데이터:** DeepGlobe Road (해외 위성영상, 0.5 m 해상도) 6,226장 → 학습 5,604 / 검증 622
- **모델:** U-Net 24.4M vs SegFormer 24.7M. 파라미터 수를 맞춰 구조 차이만 비교
- **학습:** 10에폭, 노트북 GPU (RTX 3050 4GB)
- **손실:** BCE + Dice. 도로는 영상의 몇 %뿐이라 BCE만 쓰면 전부 배경으로 예측하는 쪽으로 쏠림

## 결과 (검증 622장)

| 모델 | IoU | F1 | 중심선 완전성 | 중심선 정확성 |
|---|---|---|---|---|
| U-Net | 0.586 | 0.739 | 0.730 | 0.812 |
| SegFormer | **0.609** | **0.757** | **0.764** | **0.834** |

- **IoU·F1:** 도로 픽셀을 얼마나 맞게 칠했나
- **중심선 완전성:** 실제 도로 중 찾아낸 비율
- **중심선 정확성:** 찾은 도로 중 진짜 도로인 비율

SegFormer가 모든 지표에서 앞섰고, 특히 완전성(놓친 도로가 적음)에서 차이가 컸다.
나무에 가려진 길을 더 길게 이어서 찾았는데, 영상 전체를 한 번에 보는 Transformer 구조 덕분으로 보인다.
단, 한 번씩만 학습한 결과라 0.02~0.03 정도 차이엔 운이 섞여 있을 수 있다.

![학습 곡선](figs/curves.png)

![검증 영상 예시 — 영상 / 정답 / U-Net / SegFormer](figs/deepglobe_val_examples.png)

- 두 모델 모두 도로 선이 중간에 끊기는 곳이 있다. 도로망으로 쓰려면 이게 가장 큰 숙제다.
- 영상엔 보이는데 정답 라벨에 없는 흙길을 찾아서 오답 처리된 경우도 있다.

## 도로망 만들기

```
영상 → 모델(도로 확률) → 도로 마스크 → 가운데 1픽셀 선만 남김
     → 교차점 기준으로 구간 나눔 → 구간별 길이·폭·추정 차로 수 → Shapefile
```

차로 수는 도로 폭 ÷ 3.25 m로 추정한 값이다.
교차점 좌표를 공유하므로 pgRouting 경로 탐색에 바로 넣을 수 있다.

## 부딪힌 문제

- **손실이 0.74에서 안 내려감:** 도로 없는 조각에서 Dice 손실이 높게 고정되는 게 원인이었다. Dice를 배치 전체로 모아 계산하게 바꿨다 (2에폭 IoU 0.458 → 0.487).
- **마스크가 전부 도로로 나옴:** 해상도를 바꾸는 과정에서 GDAL이 값 0을 1로 바꾸고 있었다. 합성 데이터 테스트로 찾아서 고쳤다.
- **`EPSG code is unknown` 에러:** PostGIS가 깔아 둔 좌표계 설정과 충돌했다. 이 프로그램 안에서만 그 설정을 무시하게 했다.

## 실행

```bash
pip install -r requirements.txt   # torch는 CUDA 버전에 맞게 따로 설치
python tests/test_pipeline.py     # 테스트 (PASS 3줄)

# 학습 → 평가 → 그림 (중간에 꺼져도 다시 실행하면 이어서 학습)
python scripts/run_deepglobe.py --deepglobe data/deepglobe --epochs 10 --bs 4 --crop 384

# 좌표 있는 내 영상에 적용 → roads_polygon.shp(도로 면), centerline.shp(중심선)
python scripts/predict.py --ckpt runs/segformer_b2/best.pt --image ortho.tif --out out/ortho
```

GPU가 없으면 `notebooks/colab_deepglobe.ipynb`를 쓴다.

## 구조

```
roadseg/     모델, 데이터, 손실, 지표, 추론, 도로망 변환
scripts/     실행 스크립트
tests/       합성 데이터 테스트
notebooks/   Colab용
```

## 한계

- 0.5 m 위성영상이라 차선·정지선은 안 보인다. 도로 단위까지만 뽑는다.
- 차로 수 추정은 실제 데이터로 검증하지 못했다.
- 해외 영상으로만 학습·평가했다. 국내 항공영상에선 다를 수 있다.
- DeepGlobe는 비상업 연구용 데이터셋이다.
