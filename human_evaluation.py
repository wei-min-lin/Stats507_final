
from pathlib import Path
from PIL import Image
from search import SneakerSearch
import streamlit as st
import pandas as pd
import random

st.set_page_config(
    page_title="Sneaker Evaluation",
    layout="wide"
)

SEED = 42
QUERY_DIR = Path("data/queries")
OUTPUT = Path("results/human_evaluation.csv")

OUTPUT.parent.mkdir(exist_ok=True)

@st.cache_resource
def load_engine():
    return SneakerSearch()

engine = load_engine()

queries = sorted([
    p for p in QUERY_DIR.rglob("*")
    if p.suffix.lower() in [
        ".jpg", ".jpeg", ".png", ".webp"
    ]
])

st.title("Sneaker Similarity Evaluation")

if not queries:
    st.warning("No query images found.")
    st.stop()

if OUTPUT.exists():
    previous = pd.read_csv(OUTPUT)
    completed = set(previous["query_id"])
else:
    previous = pd.DataFrame()
    completed = set()

remaining = [
    p for p in queries
    if p.as_posix() not in completed
]

n_completed = len(queries) - len(remaining)

st.progress(n_completed / len(queries))
st.write(f"Completed: {n_completed}/{len(queries)}")

if not remaining:
    st.success("All evaluations completed.")

    query_scores = previous.groupby(
        ["query_id", "source", "method"]
    )["similar"].mean().reset_index()

    query_scores = query_scores.rename(
        columns={"similar": "match_at_6"}
    )

    summary = query_scores.groupby(
        "method"
    )["match_at_6"].mean()

    by_source = query_scores.groupby(
        ["source", "method"]
    )["match_at_6"].mean()

    query_scores.to_csv(
        "results/human_query_scores.csv",
        index=False
    )

    summary.to_csv(
        "results/human_summary.csv"
    )

    by_source.to_csv(
        "results/human_source_summary.csv"
    )

    st.subheader("Overall Results")
    st.dataframe(summary)

    st.subheader("Results by Query Source")
    st.dataframe(by_source)

    st.stop()

query_path = remaining[0]
query_id = query_path.as_posix()

with Image.open(query_path) as image:
    query_image = image.convert("RGB")

st.subheader("Query Image")
st.image(query_image, width=300)

st.caption(
    "Judge shoe shape, sole, upper structure "
    "and fastening. Ignore color."
)

results = []
candidates = {}

for method in ["fashionclip", "rgb"]:
    ranked = engine.search(
        query_image,
        method=method,
        top_k=6
    )

    for rank, (_, item) in enumerate(
        ranked.iterrows(), start=1
    ):
        product_id = int(item["id"])

        candidates[product_id] = item["image_path"]

        results.append({
            "query_id": query_id,
            "source": query_path.parent.name,
            "method": method,
            "rank": rank,
            "product_id": product_id,
            "similarity": item["similarity"]
        })

candidate_ids = list(candidates)

random.Random(
    f"{SEED}-{query_id}"
).shuffle(candidate_ids)

ratings = {}

with st.form("evaluation_form"):

    for i in range(0, len(candidate_ids), 3):
        columns = st.columns(3)

        for col, product_id in zip(
            columns, candidate_ids[i:i + 3]
        ):
            with col:
                st.image(
                    candidates[product_id],
                    width=160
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
        for record in results:
            record["similar"] = int(
                ratings[record["product_id"]]
                == "Similar"
            )

        updated = pd.concat(
            [previous, pd.DataFrame(results)],
            ignore_index=True
        )

        temp = OUTPUT.with_suffix(".tmp")
        updated.to_csv(temp, index=False)
        temp.replace(OUTPUT)

        st.rerun()
