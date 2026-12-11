
# Sneaker Search by Example

DATASCI 507 Final Project

Author: Wei-Min Lin

## Overview

This project builds an image-based sneaker retrieval system that allows users to find visually similar shoes by uploading an image. Users can also filter search results by catalog color.

The main research question is whether fashion-specific fine-tuning improves sneaker image retrieval compared with general-purpose visual representations.

Three methods are compared:

- FashionCLIP: fashion-specific pretrained image encoder
- LAION CLIP: general-purpose pretrained image encoder
- RGB Histogram: handcrafted color-based baseline

All three methods use the same catalog and cosine similarity ranking.

## Dataset

The catalog contains 1,000 products sampled from the Fashion Product Images Small dataset on Hugging Face.

Dataset:
https://huggingface.co/datasets/ashraq/fashion-product-images-small

Pretrained models:

- https://huggingface.co/patrickjohncyh/fashion-clip
- https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K

## Installation

Python 3.12 is recommended.

```bash
git clone https://github.com/wei-min-lin/Stats507_final.git
cd Stats507_final

conda create -n stats507 python=3.12 -y
conda activate stats507

pip install -r requirements.txt
```

## Build the Catalog and Embeddings

```bash
python build_catalog.py
python build_embeddings.py
python baseline.py
python build_laion_embeddings.py
```

Precomputed embeddings are included in the repository. Rebuilding the catalog and embeddings requires downloading the dataset and pretrained model weights.

## Run the Application

```bash
python -m streamlit run app.py
```

The application supports:

- Image upload
- Side-by-side comparison of three retrieval methods
- Catalog color filtering
- Adjustable number of search results
- Cached query embeddings

## Experiments

### Same-Item Retrieval

The experiment uses 200 catalog products and five image transformations, resulting in 1,000 queries and 3,000 retrieval evaluations across three models.

```bash
python evaluate_three_models.py
```

### Perturbation Severity

Five transformation types are evaluated at five severity levels, producing 15,000 retrieval evaluations.

The five repeated zero-perturbation conditions are excluded from the overall non-control performance comparison.

```bash
python evaluate_severity.py
```

### Human Evaluation

A total of 43 external sneaker images are evaluated using a binary shape similarity criterion.

Similarity is based on the overall silhouette, sole, upper structure, and fastening mechanism, independently of color.

The evaluation contains 774 retrieval-result records across three models. Duplicate query-product pairs share the same rating.

```bash
python -m streamlit run human_evaluation.py
python -m streamlit run human_evaluation_v2.py
```

The original human evaluation records and supplementary ratings are preserved in the results directory.

### Color Filtering

The color filter was tested using 43 queries, three models, 28 filter conditions, and four Top-K settings.

All 14,448 recorded functional tests passed.

```bash
python evaluate_color_filter.py
```

## Results

| Metric | FashionCLIP | LAION CLIP | RGB Histogram |
|---|---:|---:|---:|
| Same-item Hit@1 | 98.4% | 99.1% | 21.9% |
| Same-item Hit@6 | 99.9% | 100.0% | 34.1% |
| Severity Hit@1 | 88.1% | 91.1% | 24.5% |
| Severity Hit@6 | 95.3% | 97.4% | 32.0% |
| Severity MRR | 0.911 | 0.937 | 0.282 |
| Human Match@6 | 48.8% | 52.3% | 4.3% |

Severity results exclude the repeated zero-perturbation controls.

Paired bootstrap confidence intervals are calculated using the original product or query as the resampling unit.

Both CLIP-based methods outperform RGB histograms. LAION CLIP performs better under the tested image perturbations, while the human evaluation does not provide sufficient evidence of a difference between the two CLIP models.

## Project Structure

```text
Stats507_final/
├── app.py
├── search.py
├── search_v2.py
├── build_catalog.py
├── build_embeddings.py
├── build_laion_embeddings.py
├── baseline.py
├── evaluate.py
├── evaluate_three_models.py
├── evaluate_severity.py
├── evaluate_color_filter.py
├── human_evaluation.py
├── human_evaluation_v2.py
├── requirements.txt
├── data/
├── embeddings/
├── results/
│   └── v2/
├── figures/
└── Stats507_Final_Report_V4.pdf
```

## Reproducibility

The repository includes catalog metadata, precomputed embeddings, evaluation scripts, saved ratings, experimental results, and figures.

Catalog images can be reconstructed using the dataset-building script.

External retail query images are not redistributed. Experiments requiring these original images cannot be fully rerun without them. The saved evaluation records are included for statistical analysis.

## Limitations

- The catalog contains only 1,000 products.
- The human evaluation uses 43 query images and one evaluator.
- Synthetic image transformations do not represent all real-world image conditions.
- Some catalog images are inconsistent with their metadata.
- Color filtering relies on catalog labels rather than visual color recognition.
- Cross-color shape retrieval quality was not separately evaluated.

## Final Report

[IEEE Conference Report](Stats507_Final_Report_V4.pdf)

## AI Assistance

ChatGPT assisted with code development, debugging, statistical analysis, visualization, literature research, and report preparation.

Experiments were executed locally, and human similarity judgments were performed manually by the author.
