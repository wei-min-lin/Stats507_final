from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor
from baseline import rgb_histogram
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

MODEL_NAME = "patrickjohncyh/fashion-clip"


class SneakerSearch:

    def __init__(self):

        self.catalog = pd.read_csv("data/catalog.csv")

        self.clip_embeddings = np.load(
            "embeddings/fashionclip.npy"
        )

        self.rgb_embeddings = np.load(
            "embeddings/rgb_histogram.npy"
        )

        ids = self.catalog["id"].to_numpy()

        assert np.array_equal(
            ids, np.load("embeddings/product_ids.npy")
        )

        assert np.array_equal(
            ids, np.load("embeddings/rgb_product_ids.npy")
        )

        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.processor = CLIPImageProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = CLIPModel.from_pretrained(
            MODEL_NAME
        ).to(self.device)

        self.model.eval()

    def encode_image(self, image, method="fashionclip"):

        image = image.convert("RGB")

        if method == "rgb":
            return rgb_histogram(image)

        if method != "fashionclip":
            raise ValueError("Unknown search method")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            outputs = self.model.get_image_features(**inputs)

            features = (
                outputs if isinstance(outputs, torch.Tensor)
                else outputs.pooler_output
            )

            features = F.normalize(features, p=2, dim=1)

        return features.cpu().numpy()[0]

    def rank(self, query, method="fashionclip",
             color=None, top_k=6):

        if method == "fashionclip":
            embeddings = self.clip_embeddings

        elif method == "rgb":
            embeddings = self.rgb_embeddings

        else:
            raise ValueError("Unknown search method")

        scores = embeddings @ query

        results = self.catalog.copy()
        results["similarity"] = scores

        if color is not None and color != "All":
            results = results[results["color"] == color]

        return (
            results.sort_values(
                "similarity", ascending=False
            )
            .head(top_k)
            .reset_index(drop=True)
        )

    def search(self, image, method="fashionclip",
               color=None, top_k=6):

        query = self.encode_image(image, method)

        return self.rank(query, method, color, top_k)


if __name__ == "__main__":

    engine = SneakerSearch()

    with Image.open("query.png") as image:

        for method in ["fashionclip", "rgb"]:

            results = engine.search(
                image,
                method=method,
                top_k=6
            )

            print(f"\n{method.upper()} RESULTS\n")

            print(
                results[
                    ["id", "name", "color", "similarity"]
                ].to_string(index=False)
            )