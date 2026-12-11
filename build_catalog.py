from datasets import load_dataset, Image
from pathlib import Path
from PIL import Image as PILImage
from io import BytesIO
from collections import Counter
import hashlib
import pandas as pd

SEED = 42
N_ITEMS = 1000

dataset = load_dataset(
    "ashraq/fashion-product-images-small",
    split="train"
)

print("Original dataset size:", len(dataset))

shoes = dataset.filter(
    lambda x: x["articleType"] in ["Casual Shoes", "Sports Shoes"]
)

shoes = shoes.cast_column("image", Image(decode=False))

print("Sneaker dataset size:", len(shoes))

data_dir = Path("data")
image_dir = data_dir / "images"
image_dir.mkdir(parents=True, exist_ok=True)

records = []
seen_ids = set()
seen_hashes = set()
counts = Counter()

for item in shoes.shuffle(seed=SEED):
    product_id = item["id"]

    if product_id in seen_ids:
        counts["duplicate_id"] += 1
        continue

    try:
        source = item["image"]

        if source["bytes"] is not None:
            image = PILImage.open(BytesIO(source["bytes"]))
        else:
            image = PILImage.open(source["path"])

        image = image.convert("RGB")
    except Exception:
        counts["invalid_image"] += 1
        continue

    image_hash = hashlib.sha256(
        str(image.size).encode() + image.tobytes()
    ).hexdigest()

    if image_hash in seen_hashes:
        counts["duplicate_image"] += 1
        continue

    image_path = image_dir / f"{product_id}.png"
    image.save(image_path)

    records.append({
        "id": product_id,
        "name": item["productDisplayName"],
        "category": item["articleType"],
        "color": item["baseColour"],
        "gender": item["gender"],
        "image_path": str(image_path),
        "image_hash": image_hash
    })

    seen_ids.add(product_id)
    seen_hashes.add(image_hash)

    if len(records) >= N_ITEMS:
        break

catalog = pd.DataFrame(records)
catalog.to_csv(data_dir / "catalog.csv", index=False)

catalog["color"].value_counts(dropna=False).to_csv(
    data_dir / "color_counts.csv"
)

print("\nFinal catalog size:", len(catalog))
print("\nSkipped records during sampling:", dict(counts))
print("\nCategory distribution:")
print(catalog["category"].value_counts())
print("\nColor distribution:")
print(catalog["color"].value_counts(dropna=False))
print("\nCatalog successfully saved.")