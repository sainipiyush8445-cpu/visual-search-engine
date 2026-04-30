"""Query a built FAISS index with a single image."""

import os
import numpy as np
import faiss
from tensorflow.keras import Model

from .preprocessing import load_and_preprocess


def search_similar_images(
    query_path: str,
    model: Model,
    index: faiss.Index,
    paths_list: list,
    top_k: int = 5,
):
    """
    Return the top_k most similar images to the query image.

    Returns
    -------
    result_paths    : list[str]  - top_k similar image paths
    result_dists    : list[float] - corresponding L2 distances (lower = more similar)
    query_embedding : np.ndarray - 1D feature vector for the query
    """
    if not os.path.exists(query_path):
        raise FileNotFoundError(f"Query image not found: {query_path}")

    img = load_and_preprocess(query_path)
    if img is None:
        raise ValueError(f"Could not read/preprocess query image: {query_path}")

    img_batch = np.expand_dims(img, axis=0)
    embedding = model.predict(img_batch, verbose=0)

    norm = np.linalg.norm(embedding)
    query_vec = (embedding / (norm + 1e-10)).astype(np.float32)

    # +1 in case the query itself is in the index — we'll filter it out.
    distances, indices = index.search(query_vec, top_k + 1)
    distances, indices = distances[0], indices[0]

    result_paths, result_dists = [], []
    query_abs = os.path.abspath(query_path)

    for dist, idx in zip(distances, indices):
        if idx < 0 or idx >= len(paths_list):
            continue
        if os.path.abspath(paths_list[idx]) == query_abs:
            continue
        result_paths.append(paths_list[idx])
        result_dists.append(float(dist))
        if len(result_paths) == top_k:
            break

    return result_paths, result_dists, embedding[0]
