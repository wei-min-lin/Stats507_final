
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps
from search import SneakerSearch
from tqdm import tqdm
import numpy as np
import pandas as pd
import time

SEED = 42
N_QUERIES = 200

def transform_images(image):
    image = image.convert("RGB")

    w, h = image.size

    return {
        "brightness": ImageEnhance.Brightness(image).enhance(0.6),

        "grayscale": ImageOps.grayscale(image).convert("RGB"),

        "rotation": image.rotate(
            20,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor="white"
        ),

        "crop": image.crop((
            int(w * 0.1),
            int(h * 0.1),
            int(w * 0.9),
            int(h * 0.9)
        )),

        "padding": ImageOps.expand(
            image,
            border=10,
            fill="gray"
        )
    }


def evaluate():

    engine = SneakerSearch()

    catalog = engine.catalog

    queries = catalog.sample(
        n=min(N_QUERIES, len(catalog)),
        random_state=SEED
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

            for method in ["fashionclip", "rgb"]:

                start = time.perf_counter()

                vector = engine.encode_image(
                    query_image,
                    method
                )

                encoding_time = time.perf_counter() - start

                start = time.perf_counter()

                results = engine.rank(
                    vector,
                    method=method,
                    top_k=len(catalog)
                )

                ranking_time = time.perf_counter() - start

                rank = np.flatnonzero(
                    results["id"].to_numpy() == product_id
                )[0] + 1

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

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    results.to_csv(
        output_dir / "evaluation.csv",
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

    summary.to_csv(
        output_dir / "summary.csv"
    )

    by_transformation.to_csv(
        output_dir / "transformation_summary.csv"
    )

    print("\nOverall Results")
    print(summary.round(4).to_string())

    print("\nResults by Transformation")
    print(by_transformation.round(4).to_string())

    print("\nTotal evaluations:", len(results))
    print("Evaluation successfully saved.")


if __name__ == "__main__":
    evaluate()
