"""Configuration constants for the Visual Search Engine."""

import os

# ── Paths ──────────────────────────────────────────────────────────
# Override these with environment variables or edit directly.
DATASET_PATH = os.environ.get("VSE_DATASET_PATH", "./data/")
SAVE_DIR     = os.environ.get("VSE_SAVE_DIR", "./models/")

FEATURES_FILE = os.path.join(SAVE_DIR, "features.npy")
PATHS_FILE    = os.path.join(SAVE_DIR, "paths.pkl")
INDEX_FILE    = os.path.join(SAVE_DIR, "faiss.index")

# ── Model / pipeline hyper-parameters ──────────────────────────────
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
TOP_K         = 5
EMBEDDING_DIM = 1280  # MobileNetV2 GAP output

# ── Supported image formats ────────────────────────────────────────
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
