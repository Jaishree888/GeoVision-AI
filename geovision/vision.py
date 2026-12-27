"""Segmentation inference and deterministic image statistics."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps

CLASSES = ("background", "building", "road", "water", "barren", "forest", "agricultural")
PALETTE = np.array([[0,0,0],[255,0,0],[255,255,0],[0,0,255],
                    [159,129,183],[0,255,0],[255,195,128]], dtype=np.uint8)
IMG_SIZE = 512
NOTEBOOK_CONFIG = dict(backbone="convnext_tiny", num_classes=7, embed_dim=96,
                       depths=[2,3,4,2], d_state=12, d_conv=4, expand=2,
                       window_size=8, dropout=0.2)


@dataclass
class Segmentation:
    image: np.ndarray
    mask: np.ndarray
    confidence: np.ndarray
    demo: bool = False
    provenance: dict | None = None

    def statistics(self):
        counts = np.bincount(self.mask.ravel(), minlength=len(CLASSES))
        return [
            {"class": name, "pixels": int(n), "percent": round(100 * n / self.mask.size, 2),
             "mean_confidence": round(float(self.confidence[self.mask == i].mean()), 4) if n else None}
            for i, (name, n) in enumerate(zip(CLASSES, counts))
        ]

    def evidence(self):
        return {"source": "synthetic demonstration" if self.demo else ("Precomputed CNV-MUNet validation prediction" if self.provenance else "Live CNV-MUNet checkpoint prediction"),
                "provenance": self.provenance,
                "size": list(self.mask.shape), "class_statistics": self.statistics(),
                "mean_max_softmax": round(float(self.confidence.mean()), 4),
                "low_confidence_pixel_percent": round(float((self.confidence < .6).mean() * 100), 2),
                "caveat": "Predicted pixel fractions, not surveyed area; confidence is uncalibrated."}

    def color_mask(self):
        return PALETTE[self.mask]

    def overlay(self):
        return np.round(.55 * self.image + .45 * self.color_mask()).astype(np.uint8)

    def uncertainty_map(self):
        # Fixed scale: dark blue (confidence 0), yellow (confidence 1).
        v = self.confidence[..., None]
        low = np.array([30, 40, 105])
        high = np.array([255, 224, 96])
        return np.round(low * (1 - v) + high * v).astype(np.uint8)


def result_from_probabilities(image, probabilities, demo=False):
    probs = np.asarray(probabilities, dtype=np.float32)
    image = np.asarray(image, dtype=np.uint8)
    if probs.ndim != 3 or probs.shape[0] != len(CLASSES) or image.shape != (*probs.shape[1:], 3):
        raise ValueError("Expected [7,H,W] probabilities and matching [H,W,3] RGB image.")
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(0), 1, atol=1e-4):
        raise ValueError("Invalid probability distribution.")
    return Segmentation(image, probs.argmax(0).astype(np.uint8), probs.max(0), demo)


def demo_result():
    """A clearly labeled artificial example; never calls a trained model."""
    rng = np.random.default_rng(42)
    y, x = np.indices((512, 512))
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[:175, :300] = 5
    mask[330:, 180:] = 6
    mask[((x - 425) ** 2 / 95**2 + (y - 100) ** 2 / 70**2) < 1] = 3
    mask[220:315, 320:490] = 4
    for y0 in (185, 270, 365):
        for x0 in (28, 104, 180):
            mask[y0:y0+48, x0:x0+55] = 1
    mask[248:267, :] = 2
    mask[:, 250:272] = 2
    mask[325:340, :] = 2
    texture = np.array([[103,120,106],[180,163,143],[93,99,101],[53,103,136],
                        [178,149,112],[62,111,77],[151,157,77]])[mask]
    image = np.clip(texture + rng.normal(0, 5, (*mask.shape, 1)), 0, 255).astype(np.uint8)
    boundary = np.zeros_like(mask, dtype=bool)
    boundary[1:] |= mask[1:] != mask[:-1]
    boundary[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    confidence = np.where(boundary, .44, .72 + rng.random(mask.shape) * .25)
    probs = np.broadcast_to((1-confidence)/6, (7,*mask.shape)).copy()
    np.put_along_axis(probs, mask[None,...], confidence[None,...], axis=0)
    return result_from_probabilities(image, probs, demo=True)



def load_example(path):
    """Load exported actual model outputs, with no CUDA or pickle execution."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"image", "mask", "confidence"}:
            raise ValueError("Example must contain RGB image, class mask and max-softmax confidence.")
        image, mask, confidence = (data[k] for k in ("image", "mask", "confidence"))
    if image.shape != (IMG_SIZE, IMG_SIZE, 3) or image.dtype != np.uint8:
        raise ValueError("Invalid example RGB image.")
    if mask.shape != (IMG_SIZE, IMG_SIZE) or mask.dtype.kind not in "ui" or np.any(mask < 0) or np.any(mask >= len(CLASSES)):
        raise ValueError("Invalid example class mask.")
    if confidence.shape != mask.shape or confidence.dtype.kind != "f" or not np.isfinite(confidence).all() or np.any(confidence < 1/7 - 1e-5) or np.any(confidence > 1):
        raise ValueError("Invalid max-softmax confidence map.")
    miou = meta.get("best_validation_miou")
    if not isinstance(miou, (int, float)) or not 0 <= miou <= 1 or meta.get("image_shape") != [IMG_SIZE, IMG_SIZE]:
        raise ValueError("Invalid example metadata.")
    provenance = {"type": "precomputed validation example", "source_image": str(meta["source_image"]),
                  "checkpoint": str(meta["checkpoint"]), "checkpoint_validation_miou": float(miou),
                  "note": "The checkpoint validation mIoU is dataset-wide, not this image's accuracy."}
    return Segmentation(image, mask.astype(np.uint8), confidence.astype(np.float32), provenance=provenance)


def load_config(path=None):
    config = dict(NOTEBOOK_CONFIG)
    if path:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(user, dict) or set(user) - set(config):
            raise ValueError("Configuration contains unsupported model options.")
        config.update(user)
    if config["num_classes"] != 7 or len(config["depths"]) != 4:
        raise ValueError("This app supports only the 7-class, four-scale LoveDA model.")
    return config


def load_model(checkpoint, config_path=None):
    """Strictly match state keys; never silently predict using random weights."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This notebook's mamba_ssm kernels require a compatible CUDA GPU. Use saved prediction examples or Linux/WSL2/Kaggle.")
    from .model import ConvNeXtVisionMambaUNet
    cfg = load_config(config_path)
    model = ConvNeXtVisionMambaUNet(**cfg, backbone_pretrained=False)
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError("Safe checkpoint loading failed. Export a plain state_dict from your trusted training environment; do not load untrusted pickle files.") from exc
    if not isinstance(saved, dict):
        raise ValueError("Expected a state_dict or checkpoint dictionary.")
    state = saved.get("model_state", saved.get("state_dict", saved))
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise ValueError("Invalid model state dictionary.")
    if state and all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError("Checkpoint and model config do not match. Use the exact training config via checkpoints/model_config.json.") from exc
    return model.eval().to("cuda")


def preprocess(image):
    # Same size and ImageNet normalization as notebook validation transform.
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.array(rgb)
    normalized = (arr.astype(np.float32) / 255 - np.array([.485,.456,.406], np.float32)) / np.array([.229,.224,.225], np.float32)
    return arr, normalized.transpose(2,0,1).copy()


def predict(model, image, tta=False):
    import torch
    rgb, normalized = preprocess(image)
    x = torch.from_numpy(normalized).unsqueeze(0).to("cuda")
    with torch.inference_mode():
        p = model(x).float().softmax(1)
        if tta:
            # Match the final LoveDA evaluation: original + horizontal/vertical flip.
            for dim in (2, 3):
                p = p + model(x.flip((dim,))).float().softmax(1).flip((dim,))
            p = p / 3
    return result_from_probabilities(rgb, p[0].cpu().numpy())
