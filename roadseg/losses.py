"""BCE + Dice. 도로는 화면의 몇 %밖에 안 되는 가는 객체라 BCE만 쓰면 '전부 배경'으로 쏠린다.
라벨 255(정밀지도 범위 밖)는 손실에서 뺀다.

Dice는 배치 전체를 하나로 모아 계산한다. 샘플마다 따로 계산하면 도로가 없는 조각에서
(정답 도로 0 px) 예측 확률을 전부 0으로 만들기 전까지 Dice가 거의 1로 고정돼
손실에 바닥이 생기고, 모델을 '도로를 덜 칠하는' 쪽으로 강하게 민다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import IGNORE


class BceDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B,1,H,W) float, target: (B,1,H,W) uint8/long {0,1,255}
        valid = (target != IGNORE).float()
        t = (target == 1).float()
        n_valid = valid.sum().clamp(min=1.0)

        bce = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
        bce = (bce * valid).sum() / n_valid

        p = torch.sigmoid(logits.float()) * valid
        tv = t * valid
        inter = (p * tv).sum()
        denom = p.sum() + tv.sum()
        dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return bce + self.dice_weight * dice

