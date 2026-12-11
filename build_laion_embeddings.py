
from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor
from tqdm import tqdm
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import time

MODEL_NAME = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
BATCH_SIZE = 16


class LaionEncoder:

    def __init__(self):
        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.processor = CLIPImageProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = CLIPModel.from_pretrained(
            MODEL_NAME,
            use_safetensors=True
        ).to(self.device)

        self.model.eval()

    def encode(self, images):
        inputs = self.processor(
            images=images,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.get_image_features(**inputs)

            features = (
                outputs if isinstance(outputs, torch.Tensor)
                else outputs.pooler_output
            )

            features = F.normalize(features, p=2, dim=1)

        return features.cpu().numpy().astype(np.float32)


def build_embeddings():
    catalog = pd.read_csv("data/catalog.csv")
    ids = catalog["id"].to_numpy()

    assert np.array_equal(
        ids,
        np.load("embeddings/product_ids.npy")
    )

    assert np.array_equal(
        ids,
        np.load("embeddings/rgb_product_ids.npy")
    )

    start = time.perf_counter()
    encoder = LaionEncoder()

    print("Device:", encoder.device)
    print("Model:", MODEL_NAME)

    load_time = time.perf_counter() - start
    start = time.perf_counter()

    embeddings = []

    for i in tqdm(range(0, len(catalog), BATCH_SIZE)):
        batch = catalog.iloc[i:i + BATCH_SIZE]
        images = []

        for path in batch["image_path"]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))

        embeddings.append(encoder.encode(images))

    embeddings = np.concatenate(embeddings, axis=0)

    assert embeddings.shape == (len(catalog), 512)
    assert np.isfinite(embeddings).all()

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1,
        atol=1e-5
    )

    output_dir = Path("embeddings")
    output_dir.mkdir(exist_ok=True)

    np.save(
        output_dir / "laion_clip.npy",
        embeddings
    )

    np.save(
        output_dir / "laion_product_ids.npy",
        ids
    )

    encoding_time = time.perf_counter() - start

    print("\nCatalog size:", len(catalog))
    print("Embedding shape:", embeddings.shape)
    print("Model loading time:", round(load_time, 2))
    print("Index building time:", round(encoding_time, 2))
    print("LAION CLIP embeddings successfully saved.")


if __name__ == "__main__":
    build_embeddings()
