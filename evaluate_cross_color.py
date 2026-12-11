
from pathlib import Path
from PIL import Image
from search_v2 import SneakerSearchV2
import streamlit as st
import numpy as np
import pandas as pd
import random

st.set_page_config(
    page_title="Cross-Color Evaluation",
    layout="wide"
)

SEED = 42
N_QUERIES = 10
TOP_K = 6

METHODS = ["fashionclip", "laion", "rgb"]

OUTPUT = Path("results/v2")
OUTPUT.mkdir(parents=True, exist_ok=True)

MANIFEST = OUTPUT / "cross_color_manifest.csv"
RATINGS = OUTPUT / "cross_color_ratings.csv"

KEYS = ["query_id", "product_id"]

catalog = pd.read_csv("data/catalog.csv")

assert catalog["id"].is_unique

products = catalog.set_index("id")

known_invalid = [3653, 24459]


def save_csv(df, path):
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)


@st.cache_resource
def load_engine():
    return SneakerSearchV2()


def build_manifest():

    engine = load_engine()

    rng = np.random.default_rng(SEED)

    eligible_queries = catalog[
        catalog["color"].notna()
        & ~catalog["id"].isin(known_invalid)
    ].sort_values("id")

    query_ids = rng.choice(
        eligible_queries["id"].to_numpy(),
        size=N_QUERIES,
        replace=False
    )

    counts = catalog["color"].value_counts()

    eligible_colors = sorted(
        counts[counts >= TOP_K].index.tolist()
    )

    records = []

    progress = st.progress(0)

    for i, query_id in enumerate(query_ids):

        item = products.loc[query_id]

        original_color = item["color"]

        possible_colors = [
            color for color in eligible_colors
            if color != original_color
        ]

        target_color = rng.choice(possible_colors)

        with Image.open(item["image_path"]) as source:
            image = source.convert("RGB")

        for method in METHODS:

            vector = engine.encode_image(
                image, method
            )

            results = engine.rank(
                vector,
                method=method,
                color=target_color,
                top_k=TOP_K
            )

            assert len(results) == TOP_K
            assert results["id"].is_unique
            assert (results["color"] == target_color).all()
            assert query_id not in results["id"].values

            for rank, (_, result) in enumerate(
                results.iterrows(), start=1
            ):

                records.append({
                    "query_id": int(query_id),
                    "original_color": original_color,
                    "target_color": target_color,
                    "method": method,
                    "rank": rank,
                    "product_id": int(result["id"]),
                    "similarity": float(
                        result["similarity"]
                    )
                })

        progress.progress((i + 1) / N_QUERIES)

    progress.empty()

    manifest = pd.DataFrame(records)

    assert len(manifest) == N_QUERIES * 3 * TOP_K

    save_csv(manifest, MANIFEST)

    return manifest


st.title("Cross-Color Sneaker Evaluation")

st.caption(
    "Evaluate shape similarity independently of color."
)

if MANIFEST.exists():

    manifest = pd.read_csv(MANIFEST)

else:

    with st.spinner("Preparing retrieval candidates..."):
        manifest = build_manifest()


assert len(manifest) == N_QUERIES * 3 * TOP_K

assert not manifest.duplicated(
    ["query_id", "method", "rank"]
).any()

assert set(manifest["method"]) == set(METHODS)

assert (
    manifest.groupby(["query_id", "method"]).size()
    == TOP_K
).all()

assert (
    manifest["original_color"]
    != manifest["target_color"]
).all()


pairs = manifest[KEYS].drop_duplicates()

if RATINGS.exists():

    ratings = pd.read_csv(RATINGS)

else:

    ratings = pd.DataFrame({
        "query_id": pd.Series(dtype="int64"),
        "product_id": pd.Series(dtype="int64"),
        "similar": pd.Series(dtype="int64")
    })


assert not ratings.duplicated(KEYS).any()

assert ratings["similar"].isin([0, 1]).all()

assert len(ratings.merge(pairs, on=KEYS)) == len(ratings)


current = pairs.merge(
    ratings,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

pending = current[current["similar"].isna()]

total = len(pairs)
completed = total - len(pending)

a, b, c = st.columns(3)

a.metric("Unique pairs", total)
b.metric("Completed", completed)
c.metric("Remaining", len(pending))

st.progress(completed / total)


if pending.empty:

    results = manifest.merge(
        ratings,
        on=KEYS,
        how="left",
        validate="many_to_one"
    )

    assert results["similar"].notna().all()

    query_scores = results.groupby(
        ["query_id", "original_color",
         "target_color", "method"]
    )["similar"].agg(
        match_at_6="mean",
        similar_count="sum"
    ).reset_index()

    query_scores["any_match"] = (
        query_scores["similar_count"] > 0
    ).astype(int)

    summary = query_scores.groupby("method").agg(
        match_at_6=("match_at_6", "mean"),
        mean_similar_count=("similar_count", "mean"),
        any_match_rate=("any_match", "mean")
    ).reset_index()

    save_csv(
        results,
        OUTPUT / "cross_color_evaluation.csv"
    )

    save_csv(
        query_scores,
        OUTPUT / "cross_color_query_scores.csv"
    )

    save_csv(
        summary,
        OUTPUT / "cross_color_summary.csv"
    )

    st.success("Cross-color evaluation completed!")

    st.dataframe(summary, hide_index=True)

    st.stop()


query_id = int(pending["query_id"].iloc[0])

query_info = manifest[
    manifest["query_id"] == query_id
].iloc[0]

query_number = (
    manifest["query_id"]
    .drop_duplicates()
    .tolist()
    .index(query_id) + 1
)

st.subheader(f"Query {query_number} / {N_QUERIES}")

st.image(
    products.loc[query_id, "image_path"],
    width=280
)

st.caption(
    f"Original color: {query_info['original_color']} | "
    f"Target color: {query_info['target_color']}"
)

st.info(
    "Ignore color. Mark an item as similar only if "
    "the silhouette matches and at least two of "
    "the following match: sole, upper, and fastening."
)

items = pending[
    pending["query_id"] == query_id
]["product_id"].tolist()

random.Random(
    f"{SEED}-{query_id}"
).shuffle(items)

answers = {}

with st.form("cross_color_rating"):

    for i in range(0, len(items), 3):

        columns = st.columns(3)

        for col, product_id in zip(
            columns, items[i:i + 3]
        ):

            with col:

                st.image(
                    products.loc[
                        product_id, "image_path"
                    ],
                    width=180
                )

                answers[product_id] = st.radio(
                    "Shape similarity",
                    ["Similar", "Not similar"],
                    index=None,
                    key=f"{query_id}_{product_id}"
                )

    submitted = st.form_submit_button(
        "Save and continue"
    )


if submitted:

    if any(value is None for value in answers.values()):

        st.warning("Please rate every image.")

    else:

        new_ratings = pd.DataFrame([
            {
                "query_id": query_id,
                "product_id": product_id,
                "similar": int(value == "Similar")
            }
            for product_id, value in answers.items()
        ])

        updated = pd.concat(
            [ratings, new_ratings],
            ignore_index=True
        )

        save_csv(updated, RATINGS)

        st.rerun()
