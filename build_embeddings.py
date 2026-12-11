from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor
from tqdm import tqdm
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import time

MODEL_NAME = "patrickjohncyh/fashion-clip"
BATCH_SIZE = 16

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)

start = time.perf_counter()

processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

catalog = pd.read_csv("data/catalog.csv")
embeddings = []

for i in tqdm(range(0, len(catalog), BATCH_SIZE)):
    batch = catalog.iloc[i:i + BATCH_SIZE]

    images = [
        Image.open(path).convert("RGB")
        for path in batch["image_path"]
    ]

    inputs = processor(
        images=images,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model.get_image_features(**inputs)

        features = (
            outputs if isinstance(outputs, torch.Tensor)
            else outputs.pooler_output
        )

        features = F.normalize(features, p=2, dim=1)

    embeddings.append(features.cpu().numpy())

embeddings = np.concatenate(embeddings, axis=0)

output_dir = Path("embeddings")
output_dir.mkdir(exist_ok=True)

np.save(output_dir / "fashionclip.npy", embeddings)
np.save(output_dir / "product_ids.npy", catalog["id"].to_numpy())

assert len(embeddings) == len(catalog)
assert np.isfinite(embeddings).all()
assert np.allclose(
    np.linalg.norm(embeddings, axis=1), 1, atol=1e-5
)

elapsed = time.perf_counter() - start

print("Catalog size:", len(catalog))
print("Embedding shape:", embeddings.shape)
print("Total time:", round(elapsed, 2), "seconds")
print("Embeddings successfully saved.")