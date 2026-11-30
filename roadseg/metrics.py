"""도로 추출 평가 지표.

- 픽셀: Precision / Recall / F1 / IoU
- 완화(relaxed) P/R/F1 (Mnih & Hinton, 2010): 정답에서 rho 이내면 맞은 것으로 본다.
  도로 경계는 라벨러마다 1~2 px씩 다르게 그리기 때문에 픽셀 지표만 보면 실제보다 나빠 보인다.
- 중심선 완전성·정확성·품질 (Wiedemann, 1998): 내비게이션에 필요한 건 '면'보다 '연결된 선'이라
  예측·정답을 각각 골격화한 뒤 버퍼 안에 들어오는 비율로 본다.

여러 영상은 영상별 평균이 아니라 분자·분모를 합산(micro)해서 계산한다.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def _dist_to(mask: np.ndarray) -> np.ndarray:
    """각 픽셀에서 mask=True 픽셀까지의 거리(px). mask가 비어 있으면 무한대."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return ndimage.distance_transform_edt(~mask).astype(np.float32)


class RoadMetrics:
    def __init__(self, relax_px: float = 4.0, buffer_px: float = 4.0, full: bool = True):
        """full=False면 픽셀 지표만(빠름). 거리변환·골격화가 1024² 영상마다 CPU로 돌아서 검증이 학습보다 오래 걸린다."""
        self.relax_px = relax_px
        self.buffer_px = buffer_px
        self.full = full
        self.c = dict(tp=0, fp=0, fn=0,
                      r_pred_ok=0, r_pred=0, r_gt_ok=0, r_gt=0,
                      cl_gt_ok=0, cl_gt=0, cl_pred_ok=0, cl_pred=0)

    def update(self, pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> None:
        pred = pred.astype(bool)
        gt = gt.astype(bool)
        valid = np.ones_like(gt) if valid is None else valid.astype(bool)
        p, g = pred & valid, gt & valid
        c = self.c
        c["tp"] += int((p & g).sum())
        c["fp"] += int((p & ~g).sum())
        c["fn"] += int((~p & g).sum())
        if not self.full:
            return

        d_gt, d_pred = _dist_to(gt), _dist_to(pred)
        c["r_pred_ok"] += int((p & (d_gt <= self.relax_px)).sum())
        c["r_pred"] += int(p.sum())
        c["r_gt_ok"] += int((g & (d_pred <= self.relax_px)).sum())
        c["r_gt"] += int(g.sum())

        sp, sg = skeletonize(pred), skeletonize(gt)
        dsp, dsg = _dist_to(sp), _dist_to(sg)
        sp_v, sg_v = sp & valid, sg & valid
        c["cl_gt_ok"] += int((sg_v & (dsp <= self.buffer_px)).sum())
        c["cl_gt"] += int(sg_v.sum())
        c["cl_pred_ok"] += int((sp_v & (dsg <= self.buffer_px)).sum())
        c["cl_pred"] += int(sp_v.sum())

    def compute(self) -> dict:
        c = self.c
        div = lambda a, b: a / b if b else float("nan")
        prec, rec = div(c["tp"], c["tp"] + c["fp"]), div(c["tp"], c["tp"] + c["fn"])
        rp, rr = div(c["r_pred_ok"], c["r_pred"]), div(c["r_gt_ok"], c["r_gt"])
        comp, corr = div(c["cl_gt_ok"], c["cl_gt"]), div(c["cl_pred_ok"], c["cl_pred"])
        f1 = lambda a, b: div(2 * a * b, a + b)
        return {
            "precision": prec, "recall": rec, "f1": f1(prec, rec),
            "iou": div(c["tp"], c["tp"] + c["fp"] + c["fn"]),
            "relaxed_precision": rp, "relaxed_recall": rr, "relaxed_f1": f1(rp, rr),
            "cl_completeness": comp, "cl_correctness": corr,
            "cl_quality": div(comp * corr, comp + corr - comp * corr),
        }
