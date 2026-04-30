"""Build feature matrix and FAISS index from a folder of images."""

import os
import time
import pickle

import numpy as np
import faiss
from tqdm import tqdm

from .config import (
    FEATURES_FILE, PATHS_FILE, INDEX_FILE, BATCH_SIZE,
)
from .preprocessing import batch_generator, collect_image_paths
from .feature_extractor import build_feature_extractor


def extract_features(image_paths: list, extractor, batch_size: int = BATCH_SIZE):
    """Run images through the extractor and return (features, valid_paths)."""
    all_features, valid_paths = [], []
    t0 = time.time()

    with tqdm(total=len(image_paths), desc="Extracting", unit="img") as pbar:
        for batch_imgs, batch_paths in batch_generator(image_paths, batch_size):
            embeddings = extractor.predict(batch_imgs, verbose=0)
            all_features.append(embeddings)
            valid_paths.extend(batch_paths)
            pbar.update(len(batch_paths))

    features = np.vstack(all_features).astype(np.float32)
    elapsed = time.time() - t0
    print(f"Extracted {features.shape[0]:,} features in {elapsed:.1f}s "
          f"({len(valid_paths)/max(elapsed, 1e-9):.1f} imgs/sec)")
    return features, valid_paths


def build_faiss_index(feature_matrix: np.ndarray):
    """
    Build a FAISS Flat L2 index over L2-normalised features so that
    L2 distance is equivalent to cosine distance.
    Returns (index, normed_features).
    """
    dim = feature_matrix.shape[1]
    norms = np.linalg.norm(feature_matrix, axis=1, keepdims=True)
    normed = (feature_matrix / (norms + 1e-10)).astype(np.float32)

    index = faiss.IndexFlatL2(dim)
    index.add(normed)
    return index, normed


def save_artifacts(features, paths_list, index,
                   features_file=FEATURES_FILE,
                   paths_file=PATHS_FILE,
                   index_file=INDEX_FILE):
    """Persist features, paths, and FAISS index to disk."""
    os.makedirs(os.path.dirname(features_file) or ".", exist_ok=True)
    np.save(features_file, features)
    with open(paths_file, "wb") as f:
        pickle.dump(paths_list, f)
    faiss.write_index(index, index_file)
    print(f"Artifacts saved to {os.path.dirname(features_file) or '.'}")


def load_artifacts(features_file=FEATURES_FILE,
                   paths_file=PATHS_FILE,
                   index_file=INDEX_FILE):
    """Load pre-computed features, paths, and FAISS index from disk."""
    for fpath in (features_file, paths_file, index_file):
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing artifact: {fpath}")

    features = np.load(features_file)
    with open(paths_file, "rb") as f:
        paths_list = pickle.load(f)
    index = faiss.read_index(index_file)

    print(f"Loaded {features.shape[0]:,} features (dim={features.shape[1]})")
    print(f"FAISS index: {index.ntotal:,} vectors  |  paths: {len(paths_list):,}")
    return features, paths_list, index


def build_or_load(dataset_path: str, force_rebuild: bool = False):
    """
    End-to-end: if cached artifacts exist and force_rebuild is False, load them.
    Otherwise scan dataset_path, extract features, build index, and save.
    """
    cache_ready = (
        os.path.exists(FEATURES_FILE)
        and os.path.exists(PATHS_FILE)
        and os.path.exists(INDEX_FILE)
        and not force_rebuild
    )
    if cache_ready:
        return load_artifacts()

    paths = collect_image_paths(dataset_path)
    if not paths:
        raise ValueError(f"No images found under {dataset_path}")

    extractor = build_feature_extractor()
    features, valid_paths = extract_features(paths, extractor)
    index, _ = build_faiss_index(features)
    save_artifacts(features, valid_paths, index)
    return features, valid_paths, index
