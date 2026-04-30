# Visual Search Engine

A reverse-image-search engine built with **MobileNetV2** (TensorFlow/Keras) and **FAISS**. Drop in a folder of images, run the indexer once, and query with any image to retrieve the top-K most visually similar images from the dataset.

The original prototype lives in [`notebook.ipynb`](./notebook.ipynb) (designed for Google Colab). The same pipeline has been refactored into a clean Python package under [`src/`](./src/) with a CLI entry point ([`main.py`](./main.py)) so it can run anywhere.

---

## How it works

1. **Feature extraction** — Each image is resized to 224×224, preprocessed with MobileNetV2's `preprocess_input`, and passed through MobileNetV2 (ImageNet weights, classification head removed) followed by global average pooling. Output: a 1280-dim embedding per image.
2. **Indexing** — All embeddings are L2-normalised and stored in a FAISS `IndexFlatL2`. With normalised vectors, L2 distance is equivalent to cosine distance.
3. **Querying** — A query image is embedded the same way, normalised, and FAISS returns the top-K nearest neighbours.
4. **Caching** — Features (`features.npy`), paths (`paths.pkl`), and the index (`faiss.index`) are persisted to `models/` so subsequent runs skip recomputation.

---

## Project structure

```
visual-search-engine/
├── notebook.ipynb            # Original Colab notebook
├── main.py                   # CLI entry point
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, batch size, image size, top-K
│   ├── feature_extractor.py  # MobileNetV2 builder
│   ├── preprocessing.py      # Image loading + batch generator
│   ├── indexer.py            # Feature extraction + FAISS index build/load
│   ├── search.py             # Top-K similarity search
│   └── visualization.py      # Matplotlib query/result viewer
└── models/                   # Generated artifacts (gitignored)
    ├── features.npy
    ├── paths.pkl
    └── faiss.index
```

---

## Setup

```bash
git clone https://github.com/<your-username>/visual-search-engine.git
cd visual-search-engine

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **GPU users:** the requirements file pins `faiss-cpu`. If you have a CUDA-enabled GPU, you can swap it for `faiss-gpu` to speed up search on very large datasets.

---

## Usage

### 1. Organise your dataset

Put your images under any folder structure you like — the indexer walks the tree recursively. For example:

```
data/
├── Aardvark/
│   ├── img001.jpg
│   └── img002.png
├── Mouse/
│   └── ...
└── ...
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`, `.tif`.

### 2. Build the index

```bash
python main.py build --dataset ./data
```

This extracts features for every image and saves three files into `models/`. Re-run with `--force` to rebuild from scratch.

### 3. Query

```bash
# Query with a specific image:
python main.py query --image path/to/query.jpg --top-k 5 --dataset ./data

# Or pick a random image from the dataset:
python main.py query --dataset ./data
```

A matplotlib window will pop up showing the query alongside the top-K results with similarity scores. Use `--no-display` to skip the GUI and just print results.

### 4. Use as a library

```python
from src.indexer import build_or_load
from src.feature_extractor import build_feature_extractor
from src.search import search_similar_images
from src.visualization import display_results

features, paths, index = build_or_load("./data")
extractor = build_feature_extractor()

results, distances, _ = search_similar_images(
    "path/to/query.jpg", extractor, index, paths, top_k=5
)
display_results("path/to/query.jpg", results, distances, top_k=5)
```

---

## Performance notes

Benchmarks from the original notebook on a Colab T4 GPU:

| Dataset size | Feature extraction | Index build | Query latency |
|--------------|--------------------|-------------|----------------|
| 500 images   | ~1–2 min           | <5 s        | <50 ms        |
| 2,000 images | ~4–6 min           | <5 s        | <50 ms        |
| 10,000       | ~15–25 min         | <5 s        | <50 ms        |
| 50,000       | ~60–90 min         | <5 s        | <50 ms        |

**Scaling beyond ~50k images:**
- Swap `IndexFlatL2` for `IndexIVFFlat` or `IndexHNSWFlat` (10–100× faster, tiny accuracy drop).
- Add PCA to reduce 1280 → 256 dims.
- Increase `BATCH_SIZE` to 64/128 to saturate GPU memory.
- Replace MobileNetV2 with EfficientNetV2-S for higher accuracy at similar latency.
- Fine-tune the backbone on your domain for better domain-specific similarity.

---

## License

MIT — see `LICENSE` if you add one.
