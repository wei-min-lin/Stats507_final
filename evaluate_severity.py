
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps
from search import SneakerSearch
from build_laion_embeddings import LaionEncoder
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

engine = SneakerSearch()
laion = LaionEncoder()

catalog = engine.catalog
ids = catalog["id"].to_numpy()

assert np.array_equal(
    ids, np.load("embeddings/laion_product_ids.npy")
)

embeddings = {
    "fashionclip": engine.clip_embeddings,
    "laion": np.load("embeddings/laion_clip.npy"),
    "rgb": engine.rgb_embeddings
}

original = pd.read_csv("results/evaluation.csv")

queries = (
    catalog.set_index("id")
    .loc[original["product_id"].unique()]
    .reset_index()
)

levels = {
    "brightness": [1.0, 0.8, 0.6, 0.4, 0.2],
    "rotation": [0, 15, 30, 45, 60],
    "crop": [0, 0.05, 0.1, 0.2, 0.3],
    "padding": [0, 5, 10, 20, 40],
    "grayscale": [0, 0.25, 0.5, 0.75, 1.0]
}


def transform(image, name, level):
    image = image.convert("RGB")
    w, h = image.size

    if name == "brightness":
        return ImageEnhance.Brightness(image).enhance(level)

    if name == "rotation":
        return image.rotate(
            level,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor="white"
        )

    if name == "crop":
        return image.crop((
            int(w * level),
            int(h * level),
            int(w * (1 - level)),
            int(h * (1 - level))
        ))

    if name == "padding":
        return ImageOps.expand(
            image, border=int(level), fill="gray"
        )

    if name == "grayscale":
        gray = ImageOps.grayscale(image).convert("RGB")
        return Image.blend(image, gray, level)

    raise ValueError(name)


records = []

for _, item in tqdm(
    queries.iterrows(), total=len(queries)
):
    product_id = item["id"]

    with Image.open(item["image_path"]) as source:
        image = source.convert("RGB")

    for transformation, settings in levels.items():

        for severity, level in enumerate(settings):

            query = transform(
                image, transformation, level
            )

            for method, matrix in embeddings.items():

                if method == "laion":
                    vector = laion.encode([query])[0]
                else:
                    vector = engine.encode_image(
                        query, method
                    )

                scores = matrix @ vector

                order = np.lexsort((ids, -scores))

                rank = int(
                    np.flatnonzero(
                        ids[order] == product_id
                    )[0] + 1
                )

                records.append({
                    "product_id": product_id,
                    "transformation": transformation,
                    "severity": severity,
                    "level": level,
                    "method": method,
                    "rank": rank,
                    "hit_at_1": int(rank == 1),
                    "hit_at_6": int(rank <= 6),
                    "reciprocal_rank": 1 / rank
                })

results = pd.DataFrame(records)

assert len(results) == len(queries) * 25 * 3

assert not results.duplicated([
    "product_id", "transformation",
    "severity", "method"
]).any()

output = Path("results/v2")
output.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output / "severity_evaluation.csv",
    index=False
)

summary = results.groupby([
    "transformation", "severity", "level", "method"
])[[
    "hit_at_1", "hit_at_6", "reciprocal_rank"
]].mean().reset_index()

summary.to_csv(
    output / "severity_summary.csv",
    index=False
)

figure_dir = Path("figures/v2")
figure_dir.mkdir(parents=True, exist_ok=True)

labels = {
    "fashionclip": "FashionCLIP",
    "laion": "LAION CLIP",
    "rgb": "RGB Histogram"
}

styles = {
    "fashionclip": ("o", "-"),
    "laion": ("s", "--"),
    "rgb": ("^", ":")
}

for transformation in levels:

    subset = summary[
        summary["transformation"] == transformation
    ]

    fig, ax = plt.subplots(figsize=(5, 3.5))

    for method in embeddings:

        part = subset[
            subset["method"] == method
        ].sort_values("severity")

        marker, line = styles[method]

        ax.plot(
            part["severity"],
            part["hit_at_1"] * 100,
            marker=marker,
            linestyle=line,
            label=labels[method]
        )

    ax.set_xticks(range(5))
    ax.set_xticklabels(
        [str(v) for v in levels[transformation]]
    )

    ax.set_xlabel(transformation.capitalize())
    ax.set_ylabel("Hit@1 (%)")
    ax.set_ylim(-3, 103)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figure_dir / f"severity_{transformation}.pdf"
    )

    fig.savefig(
        figure_dir / f"severity_{transformation}.png",
        dpi=300
    )

    plt.close(fig)

print(summary.round(4).to_string(index=False))
print("\nTotal evaluations:", len(results))
print("Severity analysis completed.")
