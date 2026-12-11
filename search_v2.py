
from search import SneakerSearch
from build_laion_embeddings import LaionEncoder
import numpy as np


class SneakerSearchV2(SneakerSearch):

    def __init__(self):
        super().__init__()

        self.laion_embeddings = np.load(
            "embeddings/laion_clip.npy"
        )

        assert np.array_equal(
            self.catalog["id"].to_numpy(),
            np.load("embeddings/laion_product_ids.npy")
        )

        assert self.laion_embeddings.shape == (
            len(self.catalog), 512
        )

        self.laion_encoder = None

    def encode_image(self, image, method="fashionclip"):

        if method == "laion":

            if self.laion_encoder is None:
                self.laion_encoder = LaionEncoder()

            return self.laion_encoder.encode(
                [image.convert("RGB")]
            )[0]

        return super().encode_image(image, method)

    def rank(self, query, method="fashionclip",
             color=None, top_k=6):

        if method != "laion":
            return super().rank(
                query, method, color, top_k
            )

        results = self.catalog.copy()

        results["similarity"] = (
            self.laion_embeddings @ query
        )

        if color is not None and color != "All":
            results = results[
                results["color"] == color
            ]

        return results.sort_values(
            "similarity", ascending=False
        ).head(top_k).reset_index(drop=True)
