#!/usr/bin/env bash
# 합성 데이터로 전 과정을 CPU에서 돌려 보는 테스트. 숫자 자체는 의미 없음 — 끝까지 도는지만 본다.
set -euo pipefail
cd "$(dirname "$0")/.."
S=tests/_synthetic
R=tests/_run
EPOCHS=${EPOCHS:-3}
rm -rf "$R" && mkdir -p "$R"
[ -d "$S/deepglobe" ] || python tests/make_synthetic.py --out "$S"

echo "== 1. 학습 + 결과 표 + 예시 그림 (DeepGlobe 형식)"
python scripts/run_deepglobe.py --deepglobe "$S/deepglobe" --models unet_r18 --epochs "$EPOCHS" \
  --bs 8 --crop 256 --workers 0 --allow-cpu --no-pretrained --out "$R/runs" | grep -E "^\[|^model|^unet"

echo "== 2. 좌표 있는 정사영상(0.25 m)에 적용 → 도로 면·중심선 Shapefile"
python scripts/predict.py --ckpt "$R/runs/unet_r18/best.pt" --image "$S/korea/ortho_5186.tif" --out "$R/pred" \
  --tile 256 --overlap 64 --block 512 --bs 8 > /dev/null
python -c "import json;d=json.load(open('$R/pred/summary.json'));print({k:d[k] for k in ['crs','gsd','road_length_km','n_segments','lanes_hist']})"
ls "$R/pred"
echo "OK"
