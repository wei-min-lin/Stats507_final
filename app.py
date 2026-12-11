
import streamlit as st
from PIL import Image
from search import SneakerSearch
from io import BytesIO
import time

st.set_page_config(
    page_title="Sneaker Search",
    page_icon="👟",
    layout="wide"
)

@st.cache_resource
def load_engine():
    return SneakerSearch()

@st.cache_data(show_spinner=False)
def encode_query(image_bytes, method):
    engine = load_engine()

    with Image.open(BytesIO(image_bytes)) as image:
        start = time.perf_counter()
        vector = engine.encode_image(image, method)
        elapsed = time.perf_counter() - start

    return vector, elapsed


def display_results(results):
    if results.empty:
        st.info("No sneakers match this color.")
        return

    for i in range(0, len(results), 3):
        columns = st.columns(3)

        for col, (_, item) in zip(
            columns, results.iloc[i:i + 3].iterrows()
        ):
            with col:
                st.image(
                    item["image_path"],
                    use_container_width=True
                )

                st.markdown(f"**{item['name']}**")
                st.caption(f"Color: {item['color']}")
                st.caption(
                    f"Similarity: {item['similarity']:.4f}"
                )


st.title("Sneaker Search by Example")

st.caption(
    "Find visually similar sneakers using FashionCLIP "
    "and RGB Histogram."
)

engine = load_engine()

with st.sidebar:
    st.header("Search Settings")

    uploaded_file = st.file_uploader(
        "Upload a sneaker image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    colors = ["All"] + sorted(
        engine.catalog["color"].dropna().unique().tolist()
    )

    color = st.selectbox("Catalog color", colors)

    top_k = st.slider(
        "Number of results",
        min_value=3,
        max_value=12,
        value=6,
        step=3
    )

    st.divider()

    st.metric("Catalog size", len(engine.catalog))
    st.caption(f"Device: {engine.device}")


if uploaded_file is None:
    st.info("Upload a sneaker image to start searching.")
    st.stop()

image_bytes = uploaded_file.getvalue()

with Image.open(BytesIO(image_bytes)) as image:
    st.subheader("Query Image")
    st.image(image, width=250)

st.divider()

left, right = st.columns(2)

for col, method, title in [
    (left, "fashionclip", "FashionCLIP"),
    (right, "rgb", "RGB Histogram")
]:
    with col:
        st.subheader(title)

        with st.spinner("Searching..."):
            vector, encoding_time = encode_query(
                image_bytes, method
            )

            start = time.perf_counter()

            results = engine.rank(
                vector,
                method=method,
                color=color,
                top_k=top_k
            )

            ranking_time = time.perf_counter() - start

        st.caption(
            f"Encoding: {encoding_time:.4f}s | "
            f"Ranking: {ranking_time:.4f}s"
        )

        display_results(results)

st.divider()

st.caption(
    "Similarity scores are not directly comparable "
    "between the two feature representations."
)
