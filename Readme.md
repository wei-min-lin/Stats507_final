# Sneaker Search by Example

**DATASCI 507 – Data Science and Analytics Using Python**  
University of Michigan  
Wei-Min Lin

## Project Overview

This project implements an image-based sneaker retrieval system that allows users to upload a sneaker image and retrieve visually similar products from a catalog of 1,000 items.

The project compares two image representations:

- FashionCLIP pretrained image embeddings
- RGB histogram baseline

Both methods use cosine similarity for image retrieval. An interactive Streamlit application supports image uploads, side-by-side model comparisons, and catalog color filtering.

## Installation

Python 3.12 is recommended.

```bash
conda create -n stats507 python=3.12
conda activate stats507
python -m pip install -r requirements.txt
```

## Reproduce the Project

### 1. Build the product catalog

```bash
python build_catalog.py
```

The catalog is constructed from the Hugging Face Fashion Product Images Small dataset using a fixed random seed.

### 2. Generate image representations

```bash
python build_embeddings.py
python baseline.py
```

### 3. Launch the search application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in a web browser.

### 4. Run automated evaluation

```bash
python evaluate.py
```

The automated experiment uses 200 catalog products and five image transformations, resulting in 1,000 test queries and 2,000 retrieval runs.

### 5. Run human evaluation

```bash
python -m streamlit run human_evaluation.py
```

The human evaluation uses 43 online retail images and compares the top-six retrieval results from both methods.

External query images must be placed in `data/queries/screenshots/`. Existing evaluation records should be backed up before starting a new evaluation.

### 6. Reproduce statistical analysis

```bash
python analyze_results.py
```

This script generates summary statistics, paired bootstrap confidence intervals, catalog noise analysis, and research figures using the saved evaluation records.

### 7. Generate visual retrieval examples

```bash
python make_case_figure.py
```

This step requires the original catalog and query images.

## Results

| Metric | FashionCLIP | RGB Histogram |
|---|---:|---:|
| Hit@1 | 98.40% | 21.90% |
| Hit@6 | 99.90% | 34.10% |
| MRR | 0.9907 | 0.2736 |
| Human Match@6 | 48.84% | 4.26% |
| At least one human-judged match | 95.35% | 25.58% |
| Known non-footwear retrieval rate | 0.00% | 18.60% |

FashionCLIP demonstrated substantially better retrieval performance under the evaluated conditions, while RGB histograms required less computation.

A post-hoc inspection identified two non-footwear images in the catalog. FashionCLIP retrieved neither image in the human evaluation, whereas the RGB baseline retrieved them 48 times.

## Project Structure

| File | Description |
|---|---|
| `build_catalog.py` | Dataset preparation and catalog construction |
| `build_embeddings.py` | FashionCLIP feature extraction |
| `baseline.py` | RGB histogram feature extraction |
| `search.py` | Cosine similarity search |
| `app.py` | Interactive Streamlit application |
| `evaluate.py` | Automated retrieval evaluation |
| `human_evaluation.py` | Blind human evaluation interface |
| `analyze_results.py` | Statistical analysis and visualization |
| `make_case_figure.py` | Qualitative retrieval examples |
| `requirements.txt` | Python package dependencies |
| `results/` | Saved experimental results |
| `figures/` | Research figures |

## Limitations

The automated evaluation measures same-product retrieval under synthetic image transformations rather than general semantic similarity.

Human evaluation is based on 43 online retail images and one evaluator. The catalog contains low-resolution images and known metadata inconsistencies. The catalog noise analysis is exploratory rather than a controlled experiment.

Third-party images are not redistributed in this repository. Rebuilding the catalog and reproducing the original qualitative examples may require obtaining the original images separately.

## Data and Model Sources

- [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
- [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip)

Additional references and experimental details are provided in the final report.

## AI Assistance

ChatGPT assisted with code development, debugging, statistical analysis, visualization, and report preparation. Experiments were executed locally, and human similarity judgments were performed manually by the author.