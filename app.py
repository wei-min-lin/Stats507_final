
import streamlit as st
from PIL import Image, UnidentifiedImageError
from search_v2 import SneakerSearchV2
from io import BytesIO
import time

st.set_page_config(
    page_title="Sneaker Search",
    page_icon="👟",
    layout="wide"
)


@st.cache_resource
def load_engine():
    return SneakerSearchV2()


@st.cache_data(show_spinner=False, max_entries=128)
def encode_query(image_bytes, method):
    engine = load_engine()

    with Image.open(BytesIO(image_bytes)) as image:
        image = image.convert("RGB")

        start = time.perf_counter()
        vector = engine.encode_image(image, method)
        elapsed = time.perf_counter() - start

    return vector, elapsed


def display_results(results):

    if results.empty:
        st.info("No sneakers match this color.")
        return

    for i in range(0, len(results), 2):

        columns = st.columns(2)

        for col, (index, item) in zip(
            columns, results.iloc[i:i + 2].iterrows()
        ):

            with col:

                st.image(
                    item["image_path"],
                    use_container_width=True
                )

                st.markdown(
                    f"**{index + 1}. {item['name']}**"
                )

                st.caption(f"Color: {item['color']}")

                st.caption(
                    f"Similarity: {item['similarity']:.3f}"
                )


st.title("Sneaker Search by Example")

st.caption(
    "Find visually similar sneakers using FashionCLIP, "
    "LAION CLIP, and RGB Histogram."
)

with st.spinner("Loading search engine..."):
    engine = load_engine()


with st.sidebar:

    st.header("Search Settings")

    uploaded_file = st.file_uploader(
        "Upload a sneaker image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    colors = ["All"] + sorted(
        engine.catalog["color"]
        .dropna()
        .unique()
        .tolist()
    )

    color = st.selectbox(
        "Catalog color",
        colors
    )

    top_k = st.slider(
        "Number of results",
        min_value=3,
        max_value=12,
        value=6,
        step=3
    )

    st.divider()

    st.metric(
        "Catalog size",
        len(engine.catalog)
    )

    if color == "All":
        available = len(engine.catalog)
    else:
        available = int(
            (engine.catalog["color"] == color).sum()
        )

    st.metric(
        "Available products",
        available
    )

    st.caption(f"Device: {engine.device}")

    st.divider()

    st.caption(
        "DATASCI 507 Final Project"
    )

    st.caption(
        "University of Michigan"
    )


if uploaded_file is None:
    st.info("Upload a sneaker image to start searching.")
    st.stop()


image_bytes = uploaded_file.getvalue()

try:

    with Image.open(BytesIO(image_bytes)) as image:

        image = image.convert("RGB")

        st.subheader("Query Image")

        st.image(image, width=250)

except (UnidentifiedImageError, OSError):

    st.error("Unable to open the uploaded image.")
    st.stop()


st.caption(
    f"Selected color: {color} | "
    f"Available products: {available} | "
    f"Top-K: {top_k}"
)

st.divider()


left, middle, right = st.columns(3)

models = [
    (left, "fashionclip", "FashionCLIP",
     "Fashion-specific visual features"),

    (middle, "laion", "LAION CLIP",
     "General-purpose visual features"),

    (right, "rgb", "RGB Histogram",
     "Handcrafted color features")
]


for col, method, title, description in models:

    with col:

        st.subheader(title)

        st.caption(description)

        with st.spinner("Searching..."):

            vector, encoding_time = encode_query(
                image_bytes,
                method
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
            f"Encoding: {encoding_time * 1000:.1f} ms | "
            f"Ranking: {ranking_time * 1000:.2f} ms"
        )

        st.caption(
            f"Showing {len(results)} results"
        )

        display_results(results)


st.divider()

st.caption(
    "Similarity scores are not directly comparable "
    "across different feature representations."
)

st.caption(
    "Query embeddings are cached when changing color "
    "or the number of results. Encoding time refers "
    "to the original encoding operation."
)
