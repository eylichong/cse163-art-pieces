"""
Esme LiChong
CSE 163 Final Project: Image Features with CLIP

Downloads each painting's image, turns it into a 512-number vector with
OpenAI's CLIP model (loaded through Hugging Face's transformers library),
shrinks those vectors to N_COMPONENTS numbers with PCA, and saves them to
data/image_features.csv so models.py can use them.

Needs an internet connection. The first run downloads the CLIP model
(about 600 MB). Images that fail to download are skipped, and models.py
treats those works as having no image.
"""

from io import BytesIO

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from sklearn.decomposition import PCA
from transformers import CLIPModel, CLIPProcessor

import eda


MODEL_NAME = "openai/clip-vit-base-patch32"
OUTPUT_FILE = "data/image_features.csv"
N_COMPONENTS = 10
BATCH_SIZE = 32


def download_image(url):
    """
    Downloads the image at url and returns it as an RGB picture, or None
    if it can't be downloaded or opened.
    """
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except (requests.RequestException, OSError):
        return None


def embed_batch(images, model, processor):
    """
    Returns one CLIP vector per image in images, scaled to length 1 so
    that only the direction (what the image looks like) matters.
    """
    inputs = processor(images=images, return_tensors="pt")
    with torch.no_grad():
        output = model.vision_model(pixel_values=inputs["pixel_values"])
        vectors = model.visual_projection(output.pooler_output)
    vectors = vectors / vectors.norm(dim=-1, keepdim=True)
    return vectors.numpy()


def embed_images(urls, model, processor):
    """
    Downloads and embeds every image in urls, BATCH_SIZE at a time.
    Returns the urls that worked and a 2D array of their CLIP vectors.
    """
    kept_urls = []
    vectors = []
    for start in range(0, len(urls), BATCH_SIZE):
        images = []
        for url in urls[start:start + BATCH_SIZE]:
            image = download_image(url)
            if image is not None:
                images.append(image)
                kept_urls.append(url)
        if len(images) > 0:
            for vector in embed_batch(images, model, processor):
                vectors.append(vector)
        print("Processed", min(start + BATCH_SIZE, len(urls)), "of",
              len(urls), "images")
    return kept_urls, np.array(vectors)


def reduce_vectors(vectors, n_components):
    """
    Uses PCA to shrink each vector to n_components numbers. Returns the
    reduced vectors and the share of variation each component explains.
    """
    pca = PCA(n_components=n_components, random_state=163)
    reduced = pca.fit_transform(vectors)
    return reduced, pca.explained_variance_ratio_


def to_dataframe(urls, reduced):
    """
    Returns a DataFrame with an image_url column and one column per PCA
    component, named pc1, pc2, and so on.
    """
    result = pd.DataFrame({"image_url": urls})
    for i in range(reduced.shape[1]):
        result["pc" + str(i + 1)] = reduced[:, i]
    return result


def main():
    df = eda.clean(eda.load_data(eda.DATA_FILES))
    urls = list(df["image_url"].dropna().unique())
    print("Found", len(urls), "unique image urls")

    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    kept_urls, vectors = embed_images(urls, model, processor)
    print(len(kept_urls), "of", len(urls), "images downloaded and embedded")
    assert vectors.shape == (len(kept_urls), 512)

    reduced, explained = reduce_vectors(vectors, N_COMPONENTS)
    print("Share of image variation kept by", N_COMPONENTS, "components:",
          round(explained.sum(), 3))

    to_dataframe(kept_urls, reduced).to_csv(OUTPUT_FILE, index=False)
    print("Saved", OUTPUT_FILE)


if __name__ == "__main__":
    main()
