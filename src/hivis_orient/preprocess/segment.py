"""Sky / water segmentation.

Primary: SegFormer-B2 fine-tuned on ADE20K (open weights on Hugging Face), run on a few
median images and combined by majority vote. Fallback (no torch/transformers): a
heuristic sky mask (bright, smooth, connected to the top edge) and no water mask.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import cv2
import numpy as np

from ..parallel import on_device

log = logging.getLogger(__name__)

SEGFORMER_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
SKY_LABELS = {"sky"}
WATER_LABELS = {"water", "sea", "river", "lake", "swimming pool", "waterfall", "fountain"}


@lru_cache(maxsize=1)
def _segformer(device: str):
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    proc = AutoImageProcessor.from_pretrained(SEGFORMER_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID).eval().to(device)
    return proc, model


def segformer_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def segformer_labels(rgb: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    return on_device(lambda device: _segformer_labels(rgb, device))


def _segformer_labels(rgb: np.ndarray, device: str) -> tuple[np.ndarray, dict[int, str]]:
    import torch
    proc, model = _segformer(device)
    with torch.no_grad():
        inputs = proc(images=rgb, return_tensors="pt").to(device)
        logits = model(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        lab = up.argmax(dim=1)[0].cpu().numpy()
    return lab, {int(k): v.lower() for k, v in model.config.id2label.items()}


def segment_sky_water(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, str]:
    """Majority-vote sky and water masks over several RGB images of the same view."""
    h, w = images[0].shape[:2]
    if segformer_available():
        try:
            sky_votes = np.zeros((h, w), np.float32)
            water_votes = np.zeros((h, w), np.float32)
            for img in images:
                lab, names = segformer_labels(img)
                sky_ids = [i for i, n in names.items() if n in SKY_LABELS]
                water_ids = [i for i, n in names.items() if n in WATER_LABELS]
                sky_votes += np.isin(lab, sky_ids)
                water_votes += np.isin(lab, water_ids)
            k = len(images) / 2.0
            return clean(sky_votes > k), clean(water_votes > k), "segformer-ade20k"
        except Exception as e:  # noqa: BLE001 - fall back to heuristics
            log.warning("SegFormer failed (%s); using heuristic sky mask", e)
    sky = heuristic_sky(images[len(images) // 2])
    return sky, np.zeros((h, w), bool), "heuristic"


def clean(m: np.ndarray, k: int = 5) -> np.ndarray:
    ker = np.ones((k, k), np.uint8)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return m.astype(bool)


def heuristic_sky(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    grad = cv2.Laplacian(cv2.GaussianBlur(gray, (5, 5), 0), cv2.CV_32F)
    smooth = cv2.GaussianBlur(np.abs(grad), (9, 9), 0) < 4.0
    bright = gray > np.percentile(gray, 60)
    blueish = rgb[..., 2].astype(int) >= rgb[..., 0].astype(int) - 5
    cand = (smooth & bright & blueish).astype(np.uint8)
    n, lab = cv2.connectedComponents(cand)
    top = set(np.unique(lab[: max(2, h // 20)])) - {0}
    sky = np.isin(lab, list(top))
    return clean(sky)
