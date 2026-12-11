
from pathlib import Path
from PIL import Image
from build_laion_embeddings import LaionEncoder
import streamlit as st
import numpy as np
import pandas as pd
import random

st.set_page_config(
    page_title="Supplementary Human Evaluation",
    layout="wide"
)

SEED = 42

OUTPUT = Path("results/v2")
OUTPUT.mkdir(parents=True, exist_ok=True)

MANIFEST = OUTPUT / "laion_candidates.csv"
RATINGS = OUTPUT / "laion_supplementary_ratings.csv"

KEYS = ["query_id", "product_id"]

catalog = pd.read_csv("data/catalog.csv")
old = pd.read_csv("results/human_evaluation.csv")

assert catalog["id"].is_unique
assert not old.duplicated(
    ["query_id", "method", "rank"]
).any()

assert set(old["method"]) == {"fashionclip", "rgb"}
assert set(old["similar"]).issubset({0, 1})

counts = old.groupby(["query_id", "method"]).size()
assert (counts == 6).all()
assert len(counts) == 43 * 2

assert old.groupby(KEYS)["similar"].nunique().max() == 1

queries = sorted(old["query_id"].unique())

assert len(queries) == 43

old_ratings = old[
    KEYS + ["similar"]
].drop_duplicates(KEYS)

image_paths = catalog.set_index("id")["image_path"].to_dict()


def atomic_save(df, path):
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)


@st.cache_resource
def load_encoder():
    return LaionEncoder()


def build_candidates():

    encoder = load_encoder()

    embeddings = np.load("embeddings/laion_clip.npy")
    ids = np.load("embeddings/laion_product_ids.npy")

    assert np.array_equal(
        ids, catalog["id"].to_numpy()
    )

    assert embeddings.shape == (len(catalog), 512)

    records = []

    progress = st.progress(0)

    for i, query_id in enumerate(queries):

        with Image.open(query_id) as image:
            vector = encoder.encode(
                [image.convert("RGB")]
            )[0]

        scores = embeddings @ vector
        order = np.lexsort((ids, -scores))[:6]

        for rank, index in enumerate(order, start=1):

            records.append({
                "query_id": query_id,
                "source": Path(query_id).parent.name,
                "method": "laion",
                "rank": rank,
                "product_id": int(ids[index]),
                "similarity": float(scores[index])
            })

        progress.progress((i + 1) / len(queries))

    candidates = pd.DataFrame(records)

    atomic_save(candidates, MANIFEST)

    progress.empty()

    return candidates


st.title("Sneaker Similarity Evaluation")

if MANIFEST.exists():
    candidates = pd.read_csv(MANIFEST)
else:
    with st.spinner("Preparing evaluation images..."):
        candidates = build_candidates()

assert len(candidates) == 43 * 6
assert set(candidates["query_id"]) == set(queries)
assert not candidates.duplicated(KEYS).any()

assert (
    candidates.groupby("query_id").size() == 6
).all()

initial = candidates.merge(
    old_ratings,
    on=KEYS,
    how="left"
)

reused = int(initial["similar"].notna().sum())
required = len(initial) - reused

if RATINGS.exists():
    new_ratings = pd.read_csv(RATINGS)
else:
    new_ratings = pd.DataFrame(
        columns=KEYS + ["similar"]
    )

all_ratings = pd.concat(
    [old_ratings, new_ratings],
    ignore_index=True
)

assert all_ratings.groupby(KEYS)["similar"].nunique().max() == 1

all_ratings = all_ratings.drop_duplicates(KEYS)

current = candidates.merge(
    all_ratings,
    on=KEYS,
    how="left"
)

pending = current[current["similar"].isna()]

completed = required - len(pending)

a, b, c = st.columns(3)

a.metric("Previous ratings reused", reused)
b.metric("New ratings required", required)
c.metric("Remaining", len(pending))

st.progress(
    completed / required if required else 1.0
)

if pending.empty:

    current["similar"] = current["similar"].astype(int)

    combined = pd.concat(
        [old, current],
        ignore_index=True
    )

    assert len(combined) == 43 * 6 * 3

    query_scores = combined.groupby(
        ["query_id", "source", "method"]
    )["similar"].mean().reset_index()

    query_scores = query_scores.rename(
        columns={"similar": "match_at_6"}
    )

    summary = query_scores.groupby(
        "method"
    )["match_at_6"].mean().reset_index()

    atomic_save(
        current,
        OUTPUT / "human_laion.csv"
    )

    atomic_save(
        combined,
        OUTPUT / "human_evaluation_three_models.csv"
    )

    atomic_save(
        query_scores,
        OUTPUT / "human_query_scores_three_models.csv"
    )

    atomic_save(
        summary,
        OUTPUT / "human_summary_three_models.csv"
    )

    overlap = []

    for query_id in queries:

        fc = set(old.loc[
            (old["query_id"] == query_id) &
            (old["method"] == "fashionclip"),
            "product_id"
        ])

        lc = set(candidates.loc[
            candidates["query_id"] == query_id,
            "product_id"
        ])

        overlap.append({
            "query_id": query_id,
            "overlap_count": len(fc & lc),
            "overlap_at_6": len(fc & lc) / 6
        })

    atomic_save(
        pd.DataFrame(overlap),
        OUTPUT / "human_top6_overlap.csv"
    )

    st.success("All supplementary ratings completed.")

    st.dataframe(summary, hide_index=True)

    st.stop()


query_id = pending["query_id"].iloc[0]

st.subheader("Query Image")

st.image(query_id, width=300)

st.info(
    "Judge the overall silhouette, sole, upper "
    "structure and fastening. Ignore color. "
    "The silhouette must be similar, and at least "
    "two of the other three features must match."
)

items = pending[
    pending["query_id"] == query_id
]["product_id"].tolist()

random.Random(
    f"{SEED}-{query_id}"
).shuffle(items)

ratings = {}

with st.form("rating_form"):

    for i in range(0, len(items), 3):

        cols = st.columns(3)

        for col, product_id in zip(
            cols, items[i:i + 3]
        ):

            with col:

                st.image(
                    image_paths[product_id],
                    width=180
                )

                ratings[product_id] = st.radio(
                    "Shape similarity",
                    ["Similar", "Not similar"],
                    index=None,
                    key=f"{query_id}_{product_id}"
                )

    submitted = st.form_submit_button(
        "Save and continue"
    )

if submitted:

    if any(v is None for v in ratings.values()):

        st.warning("Please rate every image.")

    else:

        records = [{
            "query_id": query_id,
            "product_id": product_id,
            "similar": int(value == "Similar")
        } for product_id, value in ratings.items()]

        updated = pd.concat(
            [new_ratings, pd.DataFrame(records)],
            ignore_index=True
        )

        atomic_save(updated, RATINGS)

        st.rerun()
