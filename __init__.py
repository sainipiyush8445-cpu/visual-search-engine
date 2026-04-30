"""Visual Search Engine — package entry point."""

from .config import (
    DATASET_PATH, SAVE_DIR,
    FEATURES_FILE, PATHS_FILE, INDEX_FILE,
    IMG_SIZE, BATCH_SIZE, TOP_K, EMBEDDING_DIM,
    VALID_EXTS,
)
from .feature_extractor import build_feature_extractor
from .preprocessing import (
    load_and_preprocess, batch_generator, collect_image_paths,
)
from .indexer import (
    extract_features, build_faiss_index,
    save_artifacts, load_artifacts, build_or_load,
)
from .search import search_similar_images
from .visualization import display_results

__all__ = [
    "DATASET_PATH", "SAVE_DIR",
    "FEATURES_FILE", "PATHS_FILE", "INDEX_FILE",
    "IMG_SIZE", "BATCH_SIZE", "TOP_K", "EMBEDDING_DIM", "VALID_EXTS",
    "build_feature_extractor",
    "load_and_preprocess", "batch_generator", "collect_image_paths",
    "extract_features", "build_faiss_index",
    "save_artifacts", "load_artifacts", "build_or_load",
    "search_similar_images",
    "display_results",
]
