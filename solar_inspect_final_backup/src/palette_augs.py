"""C13-oriented thermal augmentation transforms for p4_palette_robust.

Designed from Task 1b palette audit (100% grayscale dataset) for an 8-bit White-Hot
Skydroid C13 stream with AGC contrast/gamma drift and H.265-style compression artifacts.
Note: Ultralytics passes BGR uint8 images into custom Albumentations transforms.
"""
import inspect
import cv2
import numpy as np
import albumentations as A


class ThermalGrayscaleAndPalette(A.ImageOnlyTransform):
    """Canonicalize to 3-channel grayscale, with optional random thermal pseudo-color."""

    def __init__(self, palette_prob: float = 0.15, p: float = 1.0):
        super().__init__(p=p)
        self.palette_prob = float(palette_prob)
        self._colormaps = [
            cv2.COLORMAP_INFERNO,
            cv2.COLORMAP_MAGMA,
            cv2.COLORMAP_HOT,
            cv2.COLORMAP_TURBO,
        ]

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        if np.random.random() < self.palette_prob:
            cmap = self._colormaps[int(np.random.randint(0, len(self._colormaps)))]
            return cv2.applyColorMap(gray, cmap)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def get_transform_init_args_names(self):
        return ("palette_prob",)


def _build_image_compression(p: float = 0.50):
    sig = inspect.signature(A.ImageCompression.__init__).parameters
    if "quality_range" in sig:
        return A.ImageCompression(quality_range=(25, 75), p=p)
    return A.ImageCompression(quality_lower=25, quality_upper=75, p=p)


def _build_clahe(p: float = 0.25):
    return A.CLAHE(clip_limit=(1.0, 3.5), tile_grid_size=(8, 8), p=p)


def build_p4_augmentations():
    """Return version-safe Albumentations list for Ultralytics model.train(augmentations=...)."""
    return [
        ThermalGrayscaleAndPalette(palette_prob=0.15, p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.30, p=0.70),
        A.RandomGamma(gamma_limit=(75, 130), p=0.50),
        _build_clahe(p=0.25),
        _build_image_compression(p=0.50),
        A.GaussianBlur(blur_limit=(3, 5), p=0.20),
    ]
