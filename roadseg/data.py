"""데이터셋.

DeepGlobe Road: 태국·인도네시아·인도 위성영상, 0.5 m, 1024×1024, id_sat.jpg / id_mask.png
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32) * 255
_STD = np.array(IMAGENET_STD, dtype=np.float32) * 255


def item_rng() -> random.Random:
    """DataLoader 워커마다·에폭마다 다른 난수. (데이터셋에 rng를 들고 있으면 워커들이 같은 증강을 반복한다)"""
    return random.Random(int(torch.randint(0, 2**31 - 1, (1,))))


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """(H,W,3) uint8 → 정규화된 (3,H,W) float."""
    x = (img.astype(np.float32) - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


# ---------------------------------------------------------------- augmentation
def _photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """밝기·대비·채도·감마. 촬영 시기·센서마다 색이 다른 것에 대비."""
    x = img.astype(np.float32) / 255.0
    x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * rng.uniform(0.8, 1.2) + mean
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * rng.uniform(0.7, 1.3) + gray
    x = np.clip(x, 0, 1) ** rng.uniform(0.8, 1.25)
    return (x * 255).astype(np.uint8)


def _geometric(img: np.ndarray, lab: np.ndarray, rng: random.Random):
    """정사영상은 위·아래 개념이 없으니 90° 회전·뒤집기 8가지를 모두 쓴다."""
    k = rng.randrange(4)
    img, lab = np.rot90(img, k), np.rot90(lab, k)
    if rng.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    return img, lab


def _random_scaled_crop(img: np.ndarray, lab: np.ndarray, crop: int, scale_range, rng: random.Random):
    """크기를 0.75~1.33배로 흔들어 자른다 → 영상마다 조금씩 다른 GSD에 강해지게."""
    h, w = lab.shape
    s = rng.uniform(*scale_range) if scale_range else 1.0
    src = min(int(round(crop / s)), h, w)
    y, x = rng.randint(0, h - src), rng.randint(0, w - src)
    img, lab = img[y:y + src, x:x + src], lab[y:y + src, x:x + src]
    if src != crop:
        img = np.asarray(Image.fromarray(img).resize((crop, crop), Image.BILINEAR))
        lab = np.asarray(Image.fromarray(lab).resize((crop, crop), Image.NEAREST))
    return img, lab


# ---------------------------------------------------------------- DeepGlobe
def deepglobe_ids(root: str) -> list[str]:
    """root 아래(train/ 포함)에서 마스크가 있는 id만 모은다."""
    root = Path(root)
    sats = sorted(root.rglob("*_sat.jpg"))
    return [str(p)[: -len("_sat.jpg")] for p in sats if Path(str(p)[: -len("_sat.jpg")] + "_mask.png").exists()]


def split_ids(ids: list[str], val_ratio: float = 0.1, seed: int = 0):
    """DeepGlobe는 valid/test 마스크가 공개돼 있지 않아 train을 나눠 검증한다(고정 시드)."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(len(ids) * val_ratio))
    return ids[n_val:], ids[:n_val]


class DeepGlobeRoads(Dataset):
    def __init__(self, stems: list[str], crop: int = 512, train: bool = True,
                 scale_range=(0.75, 1.33)):
        self.stems, self.crop, self.train, self.scale_range = stems, crop, train, scale_range

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.stems[i] + "_sat.jpg").convert("RGB"))
        lab = (np.asarray(Image.open(self.stems[i] + "_mask.png").convert("L")) > 127).astype(np.uint8)
        if self.train:
            rng = item_rng()
            img, lab = _random_scaled_crop(img, lab, self.crop, self.scale_range, rng)
            img, lab = _geometric(img, lab, rng)
            img = _photometric(np.ascontiguousarray(img), rng)
        return to_tensor(img), torch.from_numpy(np.array(lab, dtype=np.uint8))[None]

