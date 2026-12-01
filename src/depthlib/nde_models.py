"""
Sieci NDE / MDE (Neural / Monocular Depth Estimation) w formacie ONNX.

Każdy model ma własny preprocessing i postprocessing - na podstawie:
  * test_onnx_models.py (prowadzący)          -> UniDepth
  * slam_deep_mapper, branch feature/depth_anything -> Depth Anything V2
  * slam_deep_mapper, branch feature/depth_pro_models -> Depth Pro
  * slam_deep_mapper, branch main (+ Metric3D onnx/test_onnx.py) -> Metric3D

Uwaga z kodu prowadzącego: sesję ONNX tworzymy RAZ, a nie dla każdego zdjęcia.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _static_hw(shape, default: Tuple[int, int]) -> Tuple[int, int]:
    """Odczytuje (H, W) z kształtu wejścia ONNX; dla wymiarów dynamicznych zwraca default."""
    try:
        h, w = shape[2], shape[3]
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            return h, w
    except (IndexError, TypeError):
        pass
    return default


def _imagenet_normalize(rgb: np.ndarray, h: int, w: int, interp=cv2.INTER_CUBIC) -> np.ndarray:
    resized = cv2.resize(rgb, (w, h), interpolation=interp)
    x = resized.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None], dtype=np.float32)


class OnnxDepthModel:
    """Klasa bazowa: wczytanie sesji ONNX i wspólny interfejs predict()."""
    default_hw: Tuple[int, int] = (518, 518)

    def __init__(self, path: Path, providers=("CPUExecutionProvider",), name: str = ""):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Brak pliku modelu: {path}")
        self.name = name or path.stem
        self.path = path
        self.session = ort.InferenceSession(str(path), providers=list(providers))
        self.inputs = self.session.get_inputs()
        self.input_name = self.inputs[0].name
        self.input_hw = _static_hw(self.inputs[0].shape, self.default_hw)
        self.input_dtype = np.float16 if "float16" in self.inputs[0].type else np.float32
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.last_runtime = None

    def describe(self) -> str:
        ins = ", ".join(f"{i.name}{i.shape}:{i.type}" for i in self.inputs)
        outs = ", ".join(f"{o.name}{o.shape}" for o in self.session.get_outputs())
        return (f"{self.name}: wejścia [{ins}] -> wyjścia [{outs}], używane HxW={self.input_hw}, "
        f"liczone na: {self.session.get_providers()[0]}")

    # do nadpisania w klasach pochodnych
    def preprocess(self, rgb: np.ndarray, fx: Optional[float]):
        raise NotImplementedError

    def postprocess(self, outputs, meta, out_hw: Tuple[int, int], fx: Optional[float]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, rgb: np.ndarray, fx: Optional[float] = None) -> np.ndarray:
        """rgb: obraz HxWx3 uint8 (wycięte ROI). Zwraca głębię [m] o rozmiarze HxW."""
        feeds, meta = self.preprocess(rgb, fx)
        feeds = {k: (v.astype(self.input_dtype) if k == self.input_name else v) for k, v in feeds.items()}
        t0 = time.perf_counter()
        outputs = self.session.run(None, feeds)
        self.last_runtime = time.perf_counter() - t0
        depth = self.postprocess(outputs, meta, rgb.shape[:2], fx)
        depth = depth.astype(np.float32)
        depth[~np.isfinite(depth)] = 0
        return depth


def _resize_to(depth: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    depth = np.squeeze(np.asarray(depth, dtype=np.float32))
    return cv2.resize(depth, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)


class UniDepthModel(OnnxDepthModel):
    """UniDepth V2 - jak w test_onnx_models.py: 462x616, normalizacja ImageNet, kanał Z z mapy punktów."""
    default_hw = (462, 616)

    def preprocess(self, rgb, fx):
        h, w = self.input_hw
        feeds = {self.input_name: _imagenet_normalize(rgb, h, w)}
        # jeśli eksport ONNX przyjmuje też macierz kamery K (1x3x3) - podajemy ją przeskalowaną
        for inp in self.inputs[1:]:
            if fx is not None and len(inp.shape) >= 2 and inp.shape[-2:] == [3, 3]:
                sx, sy = w / rgb.shape[1], h / rgb.shape[0]
                K = np.array([[fx * sx, 0, w / 2], [0, fx * sy, h / 2], [0, 0, 1]], dtype=np.float32)
                feeds[inp.name] = K[None]
        return feeds, None

    def postprocess(self, outputs, meta, out_hw, fx):
        out = outputs[0]
        if out.ndim == 4 and out.shape[1] >= 3:
            depth = out[:, 2:3, :, :][0][0]   # kanał Z mapy punktów 3D (jak u prowadzącego)
        else:
            depth = np.squeeze(out)
        return _resize_to(depth, out_hw)


class DepthAnythingModel(OnnxDepthModel):
    """Depth Anything V2 (wersje *indoor* zwracają głębię metryczną w metrach)."""
    default_hw = (518, 518)

    def preprocess(self, rgb, fx):
        h, w = self.input_hw
        return {self.input_name: _imagenet_normalize(rgb, h, w)}, None

    def postprocess(self, outputs, meta, out_hw, fx):
        return _resize_to(outputs[0][0], out_hw)


class DepthProModel(OnnxDepthModel):
    """
    Apple Depth Pro (onnx-community/DepthPro-ONNX, model_fp16.onnx).
    Wyjście sieci to *kanoniczna odwrotność głębi*; głębia metryczna wg ml-depth-pro:
        inverse_depth = canonical_inverse_depth * (W / f_px);   depth = 1 / inverse_depth
    gdzie W - szerokość obrazu wejściowego (ROI), f_px - ogniskowa w pikselach.
    Używamy f_px z kalibracji (dokładniejsze niż FOV przewidywane przez sieć).
    """
    default_hw = (1536, 1536)

    def __init__(self, *args, use_predicted_fov: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_predicted_fov = use_predicted_fov

    def preprocess(self, rgb, fx):
        h, w = self.input_hw
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return {self.input_name: np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])}, None

    def postprocess(self, outputs, meta, out_hw, fx):
        raw = np.squeeze(outputs[0]).astype(np.float32)
        W = out_hw[1]
        f_px = fx
        if (self.use_predicted_fov or f_px is None) and len(outputs) > 1:
            fov_deg = float(np.squeeze(outputs[1]))
            f_px = 0.5 * W / np.tan(0.5 * np.deg2rad(fov_deg))
        if np.nanmedian(raw) > 1.0:
            # eksport już zwraca głębię w metrach
            depth = raw
        else:
            inv = raw * (W / f_px)
            depth = 1.0 / np.clip(inv, 1e-4, 1e4)
        return _resize_to(depth, out_hw)


class Metric3DModel(OnnxDepthModel):
    """
    Metric3D (ConvNeXt / ViT). Preprocessing wg Metric3D/onnx/test_onnx.py:
    skalowanie z zachowaniem proporcji do 544x1216 + padding wartością średnią.
    Sieć zwraca głębię w "kanonicznej" kamerze (f = 1000 px), więc przeliczamy:
        depth = depth_canonical * (fx * scale / 1000)
    """
    default_hw = (544, 1216)
    PAD_VALUE = [123.675, 116.28, 103.53]

    def __init__(self, *args, canonical_focal_scaling: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.canonical_focal_scaling = canonical_focal_scaling

    def preprocess(self, rgb, fx):
        H, W = self.input_hw
        h, w = rgb.shape[:2]
        scale = min(H / h, W / w)
        img = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        h2, w2 = img.shape[:2]
        ph, pw = H - h2, W - w2
        pad = [ph // 2, ph - ph // 2, pw // 2, pw - pw // 2]
        img = cv2.copyMakeBorder(img, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=self.PAD_VALUE)
        x = np.ascontiguousarray(np.transpose(img, (2, 0, 1))[None], dtype=np.float32)
        return {self.input_name: x}, (pad, scale)

    def postprocess(self, outputs, meta, out_hw, fx):
        pad, scale = meta
        H, W = self.input_hw
        d = np.squeeze(outputs[0])
        d = d[pad[0]: H - pad[1], pad[2]: W - pad[3]]
        if self.canonical_focal_scaling and fx is not None:
            d = d * (fx * scale / 1000.0)
        return _resize_to(d, out_hw)


MODEL_CLASSES = {
    "unidepth": UniDepthModel,
    "depth_anything": DepthAnythingModel,
    "depth_pro": DepthProModel,
    "metric3d": Metric3DModel,
}


def load_model(cfg, model_key: str) -> OnnxDepthModel:
    if "CUDAExecutionProvider" in str(cfg.ONNX_PROVIDERS) and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # biblioteki CUDA/cuDNN zainstalowane przez pip
    spec = cfg.MODELS[model_key]
    cls = MODEL_CLASSES[spec["type"]]
    extra = {k: v for k, v in spec.items() if k not in ("type", "file", "label")}
    return cls(Path(cfg.MODELS_DIR) / spec["file"], providers=cfg.ONNX_PROVIDERS, name=model_key, **extra)


def predict_full_image(model: OnnxDepthModel, gray: np.ndarray, roi_rows, roi_cols,
                       fx: Optional[float] = None) -> np.ndarray:
    """
    Pełny workflow z test_onnx_models.py: 1 kanał -> 3 kanały, wycięcie ROI, predykcja,
    wklejenie wyniku do mapy o rozmiarze całego zdjęcia (poza ROI = 0).
    """
    rgb = np.stack((gray, gray, gray), axis=-1) if gray.ndim == 2 else gray
    roi = rgb[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1], :]
    depth_roi = model.predict(roi, fx=fx)
    depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    depth[roi_rows[0]:roi_rows[1], roi_cols[0]:roi_cols[1]] = depth_roi
    return depth
