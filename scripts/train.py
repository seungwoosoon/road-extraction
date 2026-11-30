"""DeepGlobe 학습.

  python scripts/train.py --deepglobe data/deepglobe --model segformer_b2 --epochs 10 --bs 4 --crop 384 --amp --out runs/segformer_b2
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import roadseg  # noqa: E402,F401  — PROJ 환경변수 정리(rasterio보다 먼저)

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadseg import IGNORE  # noqa: E402
from roadseg.data import DeepGlobeRoads, deepglobe_ids, split_ids  # noqa: E402
from roadseg.losses import BceDiceLoss  # noqa: E402
from roadseg.metrics import RoadMetrics  # noqa: E402
from roadseg.models import build_model  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepglobe", required=True, help="DeepGlobe road 폴더 (*_sat.jpg, *_mask.png)")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--max-images", type=int, default=0, help="빠른 실험용 이미지 수 제한(0=전체)")
    ap.add_argument("--model", default="unet_r34")
    ap.add_argument("--resume", help="중단된 학습 이어서")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--gsd", type=float, default=0.5, help="학습 데이터 GSD(m). DeepGlobe=0.5")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="배치 N개의 기울기를 모아 한 번 업데이트(실효 배치 = bs × accum)")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None, help="기본: unet 3e-4, segformer 1e-4")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1, help="warmup 에폭")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--relax-m", type=float, default=2.0, help="완화 지표·중심선 버퍼(m)")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--full-val", action="store_true",
                    help="매 에폭 중심선 지표까지 계산(느림). 기본은 픽셀 지표만, 끝나고 best로 전체 지표 1회")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, relax_px, amp, full=True):
    model.eval()
    m = RoadMetrics(relax_px=relax_px, buffer_px=relax_px, full=full)
    for x, y in loader:
        with torch.autocast(device_type="cuda", enabled=amp and device.startswith("cuda")):
            p = torch.sigmoid(model(x.to(device))).float().cpu().numpy()[:, 0]
        y = y.numpy()[:, 0]
        for pi, yi in zip(p, y):
            m.update(pi > 0.5, yi == 1, yi != IGNORE)
    return m.compute()


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- data
    ids = deepglobe_ids(a.deepglobe)
    if a.max_images:
        ids = sorted(ids)[: a.max_images]
    tr_ids, va_ids = split_ids(ids, a.val_ratio, a.seed)
    train_ds = DeepGlobeRoads(tr_ids, crop=a.crop, train=True)
    val_ds = DeepGlobeRoads(va_ids, train=False)
    print(f"[data] DeepGlobe train {len(tr_ids)} / val {len(va_ids)}")
    train_dl = DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=a.workers,
                          pin_memory=a.device.startswith("cuda"), drop_last=True, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=max(1, a.bs // 4), shuffle=False, num_workers=a.workers)

    # ---------------- model
    start_epoch, best = 0, -1.0
    model = build_model(a.model, pretrained=not a.no_pretrained).to(a.device)
    lr = a.lr or (1e-4 if a.model.startswith("segformer") else 3e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    steps_per_epoch = len(train_dl)
    opt_steps = math.ceil(steps_per_epoch / a.accum)  # 에폭당 실제 업데이트 횟수
    total, warm = a.epochs * opt_steps, a.warmup * opt_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = a.amp and a.device.startswith("cuda")
    try:  # torch 2.3+
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # 예전 torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if a.resume:
        ck = torch.load(a.resume, map_location=a.device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck.get("best", -1.0)
        print(f"[resume] epoch {start_epoch}")
    loss_fn = BceDiceLoss()
    relax_px = a.relax_m / a.gsd
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {a.model} {n_params:.1f}M params, lr {lr}, device {a.device}, "
          f"batch {a.bs} x accum {a.accum} = {a.bs * a.accum}")

    log_path = out / "history.csv"
    new_log = not log_path.exists() or not a.resume
    logf = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["epoch", "loss", "lr", "sec", "iou", "f1", "relaxed_f1", "cl_quality"])

    def save(path, epoch, metrics, full=False):
        ck = dict(model_name=a.model, state_dict=model.state_dict(), epoch=epoch, best=best, gsd=a.gsd,
                  metrics=metrics, args=vars(a))
        if full:  # 이어서 학습하려면 옵티마이저 상태까지 (용량 3배)
            ck.update(opt=opt.state_dict(), sched=sched.state_dict())
        torch.save(ck, path)

    for epoch in range(start_epoch, a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(a.device, non_blocking=True), y.to(a.device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                loss = loss_fn(model(x), y)
            scaler.scale(loss / a.accum).backward()  # 기울기를 accum개 모은 뒤 한 번에 업데이트
            if (i + 1) % a.accum == 0 or i + 1 == steps_per_epoch:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run += loss.item()
            if i % 50 == 0:
                print(f"  ep {epoch} it {i}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        loss_ep, sec = run / max(1, steps_per_epoch), time.time() - t0
        metrics = {}
        if (epoch + 1) % a.val_every == 0 or epoch == a.epochs - 1:
            metrics = evaluate(model, val_dl, a.device, relax_px, a.amp, full=a.full_val)
            if metrics["iou"] > best:
                best = metrics["iou"]
                save(out / "best.pt", epoch, metrics)
                (out / "best_metrics.json").write_text(json.dumps(dict(epoch=epoch, **metrics), indent=2))
        print(f"[epoch {epoch}] loss {loss_ep:.4f} {sec:.0f}s " +
              " ".join(f"{k} {v:.4f}" for k, v in metrics.items()
                       if k in ("iou", "f1", "precision", "recall", "relaxed_f1", "cl_quality") and v == v),
              flush=True)
        writer.writerow([epoch, f"{loss_ep:.5f}", f"{sched.get_last_lr()[0]:.2e}", f"{sec:.0f}",
                         *(f"{metrics.get(k, float('nan')):.4f}" for k in ("iou", "f1", "relaxed_f1", "cl_quality"))])
        logf.flush()
        save(out / "last.pt", epoch, metrics, full=True)
    logf.close()

    # 최고 체크포인트로 전체 지표(완화 F1·중심선) 한 번 계산
    if (out / "best.pt").exists():
        ck = torch.load(out / "best.pt", map_location=a.device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print("[final] best.pt 전체 지표 계산 중 (중심선 지표는 CPU라 몇 분 걸림)", flush=True)
        full = evaluate(model, val_dl, a.device, relax_px, a.amp, full=True)
        (out / "best_metrics.json").write_text(json.dumps(dict(epoch=ck["epoch"], **full), indent=2))
        print("[final] " + " ".join(f"{k} {v:.4f}" for k, v in full.items()), flush=True)
    print(f"[done] best val IoU {best:.4f} → {out / 'best.pt'}")


if __name__ == "__main__":
    main()
