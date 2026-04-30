"""
Command-line entry point for the Visual Search Engine.

Examples
--------
# Build (or load) the index from a dataset folder:
    python main.py build --dataset ./data

# Query the index with a single image:
    python main.py query --image ./query.jpg --top-k 5
"""

import argparse
import random
import os

from src.config import DATASET_PATH, TOP_K
from src.indexer import build_or_load
from src.feature_extractor import build_feature_extractor
from src.search import search_similar_images
from src.visualization import display_results


def cmd_build(args):
    build_or_load(args.dataset, force_rebuild=args.force)
    print("Build complete.")


def cmd_query(args):
    _, paths_list, index = build_or_load(args.dataset, force_rebuild=False)
    extractor = build_feature_extractor()

    query_path = args.image or random.choice(paths_list)
    print(f"Query image: {query_path}")

    result_paths, result_dists, _ = search_similar_images(
        query_path, extractor, index, paths_list, top_k=args.top_k,
    )

    print(f"\nTop-{args.top_k} results:")
    for rank, (rpath, rdist) in enumerate(zip(result_paths, result_dists), start=1):
        similarity = max(0.0, 1.0 - rdist / 2.0)
        print(f"  {rank}. [{similarity*100:5.1f}% match]  {os.path.basename(rpath)}")

    if not args.no_display:
        display_results(query_path, result_paths, result_dists, top_k=args.top_k)


def main():
    parser = argparse.ArgumentParser(description="Visual Search Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build or refresh the FAISS index.")
    p_build.add_argument("--dataset", default=DATASET_PATH,
                         help="Path to the image dataset folder.")
    p_build.add_argument("--force", action="store_true",
                         help="Force re-extraction even if cache exists.")
    p_build.set_defaults(func=cmd_build)

    p_query = sub.add_parser("query", help="Search for similar images.")
    p_query.add_argument("--image", default=None,
                         help="Query image path (random from dataset if omitted).")
    p_query.add_argument("--dataset", default=DATASET_PATH,
                         help="Path to the image dataset folder.")
    p_query.add_argument("--top-k", type=int, default=TOP_K,
                         help="Number of similar images to return.")
    p_query.add_argument("--no-display", action="store_true",
                         help="Skip the matplotlib visualisation.")
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
