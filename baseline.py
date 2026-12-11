from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd
import time

N_BINS = 32

def rgb_histogram(image):
    image = np.asarray(image.convert("RGB"))
    histograms = []

    for channel in range(3):
        hist, _ = np.histogram(
            image[:, :, channel],
            bins=N_BINS,
            range=(0, 256)
        )
        histograms.append(hist)

    features = np.concatenate(histograms).astype(np.float32)
    features /= np.linalg.norm(features)

    return features


def build_histograms():
    start = time.perf_counter()

    catalog = pd.read_csv("data/catalog.csv")
    embeddings = []

    for path in tqdm(catalog["image_path"]):
        with Image.open(path) as image:
            features = rgb_histogram(image)
            embeddings.append(features)

    embeddings = np.stack(embeddings)

    output_dir = Path("embeddings")
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / "rgb_histogram.npy", embeddings)
    np.save(output_dir / "rgb_product_ids.npy",
            catalog["id"].to_numpy())

    assert len(embeddings) == len(catalog)
    assert np.isfinite(embeddings).all()
    assert np.allclose(
        np.linalg.norm(embeddings, axis=1), 1
    )

    elapsed = time.perf_counter() - start

    print("Catalog size:", len(catalog))
    print("Embedding shape:", embeddings.shape)
    print("Total time:", round(elapsed, 2), "seconds")
    print("RGB histograms successfully saved.")


if __name__ == "__main__":
    build_histograms()