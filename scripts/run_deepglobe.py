"""로컬 GPU에서 한 번에: U-Net·SegFormer 학습 → 결과 표 → 학습 곡선 → 예시 그림.
중간에 꺼져도 같은 명령을 다시 실행하면 끝난 모델은 건너뛰고, 하다 만 모델은 이어서 학습한다.

  python scripts/run_deepglobe.py --deepglobe data/deepglobe --epochs 15 --bs 8
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepglobe", required=True, help="압축 푼 DeepGlobe 폴더 (train/ 이 들어 있는 곳)")
    ap.add_argument("--models", nargs="+", default=["unet_r34", "segformer_b2"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="실효 배치 = bs × accum")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-images", type=int, default=0, help="빠른 시험용(0=전체)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="ImageNet 가중치 없이(테스트용)")
    a = ap.parse_args()

    py = sys.executable
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"[gpu] {p.name}, {p.total_memory / 2**30:.1f} GB, torch {torch.__version__}, CUDA {torch.version.cuda}")
    elif not a.allow_cpu:
        raise SystemExit("[gpu] CUDA를 못 찾았습니다. CV 수업용 가상환경이 활성화됐는지 확인하세요 "
                         "(python -c \"import torch; print(torch.cuda.is_available())\").")
    if not list(Path(a.deepglobe).rglob("*_sat.jpg"))[:1]:
        raise SystemExit(f"{a.deepglobe} 에서 *_sat.jpg를 못 찾았습니다. 압축 푼 폴더를 지정하세요.")

    out = ROOT / a.out
    for m in a.models:
        d = out / m
        last = d / "last.pt"
        cmd = [py, "scripts/train.py", "--deepglobe", a.deepglobe, "--model", m, "--epochs", str(a.epochs),
               "--bs", str(a.bs), "--accum", str(a.accum), "--crop", str(a.crop), "--workers", str(a.workers), "--out", str(d)]
        if torch.cuda.is_available():
            cmd.append("--amp")
        if a.max_images:
            cmd += ["--max-images", str(a.max_images)]
        if a.no_pretrained:
            cmd.append("--no-pretrained")
        if last.exists():
            done = torch.load(last, map_location="cpu", weights_only=False)["epoch"]
            if done >= a.epochs - 1:
                print(f"[skip] {m}: {a.epochs}에폭 완료")
                continue
            print(f"[resume] {m}: epoch {done + 1}부터")
            cmd += ["--resume", str(last)]
        run(cmd)

    # 결과 표
    rows = []
    for m in a.models:
        f = out / m / "best_metrics.json"
        if f.exists():
            r = json.loads(f.read_text())
            rows.append((m, r))
    keys = ["epoch", "iou", "f1", "relaxed_f1", "cl_completeness", "cl_correctness", "cl_quality"]
    lines = ["model," + ",".join(keys)] + [m + "," + ",".join(f"{r[k]:.4f}" if k != "epoch" else str(r[k]) for k in keys)
                                           for m, r in rows]
    (out / "results_deepglobe.csv").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # 학습 곡선
    try:
        import csv

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        for m in a.models:
            h = list(csv.DictReader(open(out / m / "history.csv")))
            ep = [int(r["epoch"]) for r in h]
            ax[0].plot(ep, [float(r["loss"]) for r in h], label=m)
            ax[1].plot(ep, [float(r["iou"]) for r in h], label=m)
        ax[0].set_title("train loss")
        ax[1].set_title("val IoU")
        ax[1].legend()
        (out / "figs").mkdir(exist_ok=True)
        fig.savefig(out / "figs" / "curves.png", dpi=120, bbox_inches="tight")
        print("saved", out / "figs" / "curves.png")
    except Exception as e:  # matplotlib 없음 등
        print("[curves] 건너뜀:", e)

    # 예시 그림
    names = {"unet_r34": "U-Net", "segformer_b2": "SegFormer"}
    ck = [f"{names.get(m, m)}={out / m / 'best.pt'}" for m in a.models if (out / m / "best.pt").exists()]
    if ck:
        run([py, "scripts/demo_deepglobe.py", "--deepglobe", a.deepglobe, "--ckpt", *ck, "--n", "6",
             "--out", str(out / "figs")])
    print(f"\n[done] {out / 'results_deepglobe.csv'}, {out / 'figs'}")


if __name__ == "__main__":
    main()
