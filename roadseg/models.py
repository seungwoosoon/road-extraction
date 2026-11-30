"""CNN(U-Net) vs ViT(SegFormer) — 파라미터 수를 약 2,400만 개로 맞춰 비교한다."""
import torch
import segmentation_models_pytorch as smp

MODELS = {
    # name: (architecture, encoder)
    "unet_r34": ("Unet", "resnet34"),        # CNN, 24.4M
    "segformer_b2": ("Segformer", "mit_b2"),  # ViT(Mix Transformer), 24.7M
    "unet_r18": ("Unet", "resnet18"),        # 테스트용 소형
}


def build_model(name: str, pretrained: bool = True) -> torch.nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    arch, encoder = MODELS[name]
    cls = getattr(smp, arch)
    return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, classes=1)


def load_checkpoint(path: str, device: str = "cpu"):
    """체크포인트에서 모델과 메타데이터(학습 GSD 등)를 함께 복원한다."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
