"""Detectores de imagen generada por IA (CPU).

CommFor384: ViT-S/16 a 384 px de Community Forensics (Park y Owens, CVPR 2025),
pesos oficiales `OwensLab/commfor-model-384` (MIT). Preprocesamiento idéntico al
modo "test" del repositorio oficial (`dataloader.get_transform`): Resize del lado
corto a 440 (bilineal con antialias), CenterCrop 384, [0,1], normalización de
ImageNet. Salida: 1 logit; sigmoid = probabilidad de que la imagen sea generada.

Nota: el ONNX de `onnx-community/...` usa otra normalización (la de CLIP); no se usa.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
# DFLAB_MODELOS_DIR permite ubicar los pesos fuera del repositorio (p. ej. en un contenedor).
MODELOS = Path(os.environ.get("DFLAB_MODELOS_DIR") or ROOT / "models")


class CommFor384:
    name = "commfor384"
    resize, crop = 440, 384
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __init__(self, weights: Path | None = None, threads: int | None = None):
        import timm
        from safetensors.torch import load_file
        from torchvision.transforms import v2 as T

        if threads:
            torch.set_num_threads(threads)
        weights = weights or MODELOS / "commfor-384/model.safetensors"
        self.vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
        sd = {k.removeprefix("vit."): v for k, v in load_file(str(weights)).items()}
        self.vit.load_state_dict(sd, strict=True)  # el prefijo "vit." solo está en los pesos oficiales
        self.vit.eval()
        self._tf = T.Compose([
            T.PILToTensor(),
            T.Resize(self.resize, antialias=True),
            T.CenterCrop(self.crop),
            T.ToDtype(torch.float32, scale=True),
        ])

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        x = self._tf(img.convert("RGB"))
        return (x - self.mean) / self.std

    @torch.inference_mode()
    def logits(self, imgs: list[Image.Image], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch):
            x = torch.stack([self.preprocess(im) for im in imgs[i:i + batch]])
            out.append(self.vit(x).squeeze(1).float().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    bias = 0.0  # calibración: p = sigmoid(logit + bias)

    def p_fake(self, imgs: list[Image.Image], batch: int = 16) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.logits(imgs, batch) + self.bias)))


class CommForFrontier(CommFor384):
    """Ajuste independiente (no oficial) de CommFor-384 con 42 generadores de 2025-2026:
    `Thermostatic/community-forensics-frontier-detector-2026-08` (MIT). Misma
    arquitectura y preprocesamiento; calibración por sesgo (intercepto -0.740,
    umbral de decisión p >= 0.65). Su propio informe marca "REVIEW REQUIRED".

    Contaminación: entrenó con Rapidata/Flux-2-pro y Rapidata/Recraft-v3 (pares que
    pueden repetir imágenes de otros modelos de Rapidata) y con generadores modernos
    en general; nano_banana (bitmind) y seedream_4.5 (ash12321) no aparecen en su
    manifiesto. Sus reales incluyen COCO train2017 y LAION.
    """
    name = "commfor_frontier"
    bias = -0.7403357915937764
    threshold = 0.65

    def __init__(self, threads: int | None = None):
        super().__init__(MODELOS / "commfor-frontier-2026-08/model.safetensors", threads)
