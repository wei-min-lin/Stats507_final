
from pathlib import Path
from PIL import Image
from search_v2 import SneakerSearchV2
from tqdm import tqdm
import numpy as np
import pandas as pd
import time

engine = SneakerSearchV2()

catalog = engine.catalog

human = pd.read_csv(
    "results/v2/human_evaluation_three_models.csv"
)

queries = sorted(human["query_id"].unique())

assert len(queries) == 43

colors = sorted(
    catalog["color"].dropna().unique().tolist()
)

invalid_color = "__NONEXISTENT_COLOR__"

assert invalid_color not in colors

conditions = [None, "All"] + colors + [invalid_color]

methods = {
    "fashionclip": engine.clip_embeddings,
    "laion": engine.laion_embeddings,
    "rgb": engine.rgb_embeddings
}

top_k_values = [3, 6, 9, 12]

records = []

ids = catalog["id"].to_numpy()

for query_id in tqdm(queries):

    with Image.open(query_id) as source:
        image = source.convert("RGB")

    for method, matrix in methods.items():

        vector = engine.encode_image(image, method)

        reference_scores = matrix @ vector

        score_lookup = dict(
            zip(ids, reference_scores)
        )

        for color in conditions:

            if color is None or color == "All":
                eligible = np.ones(
                    len(catalog), dtype=bool
                )
            else:
                eligible = (
                    catalog["color"] == color
                ).to_numpy()

            available = int(eligible.sum())

            for top_k in top_k_values:

                start = time.perf_counter()

                results = engine.rank(
                    vector,
                    method=method,
                    color=color,
                    top_k=top_k
                )

                elapsed = time.perf_counter() - start

                actual_ids = results["id"].tolist()

                actual_scores = results[
                    "similarity"
                ].to_numpy()

                expected_count = min(
                    available, top_k
                )

                expected_scores = np.sort(
                    reference_scores[eligible]
                )[::-1][:top_k]

                eligible_ids = set(ids[eligible])

                color_ok = set(
                    actual_ids
                ).issubset(eligible_ids)

                count_ok = (
                    len(results) == expected_count
                )

                unique_ok = (
                    len(actual_ids)
                    == len(set(actual_ids))
                )

                ranking_ok = (
                    count_ok and np.allclose(
                        actual_scores,
                        expected_scores,
                        atol=1e-6,
                        rtol=1e-5
                    )
                )

                score_ok = np.allclose(
                    actual_scores,
                    [score_lookup[x] for x in actual_ids],
                    atol=1e-6,
                    rtol=1e-5
                )

                passed = all([
                    color_ok,
                    count_ok,
                    unique_ok,
                    ranking_ok,
                    score_ok
                ])

                records.append({
                    "query_id": query_id,
                    "method": method,
                    "color": (
                        "None" if color is None else color
                    ),
                    "top_k": top_k,
                    "available": available,
                    "returned": len(results),
                    "color_correct": color_ok,
                    "count_correct": count_ok,
                    "unique_correct": unique_ok,
                    "ranking_correct": ranking_ok,
                    "score_consistent": score_ok,
                    "passed": passed,
                    "ranking_ms": elapsed * 1000
                })

results = pd.DataFrame(records)

assert len(results) == (
    len(queries)
    * len(methods)
    * len(conditions)
    * len(top_k_values)
)

metrics = [
    "color_correct",
    "count_correct",
    "unique_correct",
    "ranking_correct",
    "score_consistent",
    "passed"
]

summary = results.groupby("method")[
    metrics
].mean()

summary["n_tests"] = results.groupby(
    "method"
).size()

summary["median_ranking_ms"] = results.groupby(
    "method"
)["ranking_ms"].median()

output = Path("results/v2")
output.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output / "color_filter_evaluation.csv",
    index=False
)

summary.to_csv(
    output / "color_filter_summary.csv"
)

failures = results[~results["passed"]]

failures.to_csv(
    output / "color_filter_failures.csv",
    index=False
)

print("\nCatalog colors:", len(colors))
print("Total tests:", len(results))
print("Passed:", int(results["passed"].sum()))
print("Failed:", len(failures))

print("\nColor Filter Summary")
print(summary.round(4).to_string())

assert failures.empty, "Some color filter tests failed."

print("\nAll color filter tests passed.")
