"""Image preprocessing utilities."""

import os
import numpy as np
import cv2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from .config import IMG_SIZE, VALID_EXTS


def load_and_preprocess(img_path: str):
    """
    Load an image from disk, resize to IMG_SIZE, and apply MobileNetV2
    preprocessing (scales pixels to [-1, 1]).

    Returns a float32 numpy array of shape (224, 224, 3), or None if the
    image is corrupt / unreadable.
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        img = preprocess_input(img)
        return img
    except Exception:
        return None


def batch_generator(paths: list, batch_size: int):
    """
    Yield (batch_images, valid_paths) tuples. Corrupt images are skipped
    silently and excluded from the corresponding paths list.
    """
    batch_imgs, batch_paths = [], []
    for path in paths:
        img = load_and_preprocess(path)
        if img is not None:
            batch_imgs.append(img)
            batch_paths.append(path)
        if len(batch_imgs) == batch_size:
            yield np.array(batch_imgs), batch_paths
            batch_imgs, batch_paths = [], []
    if batch_imgs:  # final partial batch
        yield np.array(batch_imgs), batch_paths


def collect_image_paths(root_dir: str) -> list:
    """Walk a directory tree and return all valid image file paths, sorted."""
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in VALID_EXTS:
                paths.append(os.path.join(dirpath, fname))
    return sorted(paths)
