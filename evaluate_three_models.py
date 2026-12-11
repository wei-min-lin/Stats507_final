
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from search import SneakerSearch
from build_laion_embeddings import LaionEncoder
from evaluate import transform_images
import numpy as np
import pandas as pd
import time

SEED = 42
N_BOOTSTRAP = 20000
METHODS = ["fashionclip", "laion", "rgb"]

engine = SneakerSearch()
laion = LaionEncoder()

catalog = engine.catalog
ids = catalog["id"].to_numpy()

assert catalog["id"].is_unique

assert np.array_equal(
    ids,
    np.load("embeddings/laion_product_ids.npy")
)

embeddings = {
    "fashionclip": engine.clip_embeddings,
    "laion": np.load("embeddings/laion_clip.npy"),
    "rgb": engine.rgb_embeddings
}

for matrix in embeddings.values():
    assert len(matrix) == len(catalog)
    assert np.isfinite(matrix).all()
    assert np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-5
    )

original = pd.read_csv("results/evaluation.csv")
query_ids = original["product_id"].unique()

queries = (
    catalog.set_index("id")
    .loc[query_ids]
    .reset_index()
)

records = []

for _, item in tqdm(
    queries.iterrows(),
    total=len(queries)
):
    product_id = item["id"]

    with Image.open(item["image_path"]) as image:
        transformed = transform_images(image)

    for transformation, query_image in transformed.items():

        for method in METHODS:

            start = time.perf_counter()

            if method == "laion":
                vector = laion.encode(
                    [query_image]
                )[0]
            else:
                vector = engine.encode_image(
                    query_image, method
                )

            encoding_time = time.perf_counter() - start

            start = time.perf_counter()

            scores = embeddings[method] @ vector

            ranked = catalog[["id"]].copy()
            ranked["similarity"] = scores

            ranked = ranked.sort_values(
                "similarity",
                ascending=False
            )

            rank = int(
                np.flatnonzero(
                    ranked["id"].to_numpy()
                    == product_id
                )[0] + 1
            )

            ranking_time = time.perf_counter() - start

            records.append({
                "product_id": product_id,
                "transformation": transformation,
                "method": method,
                "rank": rank,
                "hit_at_1": int(rank == 1),
                "hit_at_6": int(rank <= 6),
                "reciprocal_rank": 1 / rank,
                "encoding_time": encoding_time,
                "ranking_time": ranking_time
            })

results = pd.DataFrame(records)

assert len(results) == len(query_ids) * 5 * 3

assert not results.duplicated(
    ["product_id", "transformation", "method"]
).any()

output = Path("results/v2")
output.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output / "evaluation_three_models.csv",
    index=False
)

metrics = [
    "hit_at_1",
    "hit_at_6",
    "reciprocal_rank",
    "encoding_time",
    "ranking_time"
]

summary = results.groupby("method")[metrics].mean()

by_transformation = results.groupby(
    ["transformation", "method"]
)[metrics].mean()

summary.to_csv(output / "summary_three_models.csv")

by_transformation.to_csv(
    output / "transformation_three_models.csv"
)

rng = np.random.default_rng(SEED)
comparisons = []

for metric in metrics[:3]:

    grouped = results.groupby(
        ["product_id", "method"]
    )[metric].mean().unstack()

    assert grouped.notna().all().all()

    for first, second in [
        ("fashionclip", "laion"),
        ("laion", "rgb"),
        ("fashionclip", "rgb")
    ]:
        differences = (
            grouped[first] - grouped[second]
        ).to_numpy()

        n = len(differences)

        indices = rng.integers(
            0, n, size=(N_BOOTSTRAP, n)
        )

        bootstrap = differences[indices].mean(axis=1)

        low, high = np.quantile(
            bootstrap, [0.025, 0.975]
        )

        comparisons.append({
            "metric": metric,
            "comparison": f"{first} - {second}",
            "n_units": n,
            "difference": differences.mean(),
            "ci_low": low,
            "ci_high": high
        })

comparison_df = pd.DataFrame(comparisons)

comparison_df.to_csv(
    output / "paired_comparisons.csv",
    index=False
)

print("\nOverall Results")
print(summary.round(4).to_string())

print("\nResults by Transformation")
print(by_transformation.round(4).to_string())

print("\nPaired Bootstrap Comparisons")
print(comparison_df.round(4).to_string(index=False))

print("\nTotal evaluations:", len(results))
print("Three-model evaluation completed.")
