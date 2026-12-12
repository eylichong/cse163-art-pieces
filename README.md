# What Makes a Million-Dollar Painting?

CSE 163 Final Project, Autumn 2026. Esme LiChong.

Predicts art auction prices from the artist, medium, year made, the painting's image, and its last sale price, using 1,028 repeat auction sales by 9 major artists. The full write-up is in the report PDF on Gradescope.

## Files

| File | What it does |
| --- | --- |
| `eda.py` | Loads the 8 artist CSV files, cleans them (prices, year made, medium groups, years held), prints the summaries in the report, and saves `price_by_artist.png`, `last_sale_vs_price.png`, and `median_by_decade.png`. Answers Question 1. |
| `models.py` | Builds features, trains the artist-median baseline, linear regression, and a random forest tuned with `GridSearchCV`, repeats this on 5 train/test splits, runs grouped permutation importance, and saves `r2_by_model.png`, `feature_importance.png`, and `predicted_vs_actual.png`. Answers Questions 2 and 3. |
| `image_features.py` | Downloads each painting's image, turns it into a CLIP vector with Hugging Face `transformers`, reduces it to 10 numbers with PCA, and saves `data/image_features.csv`. Optional: `models.py` runs without it. |
| `test_eda.py` | Tests for `eda.py` using the small hand-made file `data/test_data/artworks_test.csv`. |
| `test_models.py` | Tests for `models.py` using the same file plus small made-up examples. |
| `data/` | The Kaggle CSV files (one per artist), the test file, and `image_features.csv` once you make it. |
| `requirements.txt` | Libraries to install. |

## Setup

1. Use Python 3.10 or newer.
2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

   `torch` and `transformers` are only needed for `image_features.py`. If you just want to reproduce the EDA and models without images, `pip install pandas numpy matplotlib seaborn scikit-learn` is enough.

3. The data is already in `data/`. It came from the Kaggle dataset [Million Dollar Art Market Dataset: Major artist (2018–2022)](https://www.kaggle.com/datasets/amaboh/masterworks-top-10-1m-artists-20182022). If you download it again, unzip the CSVs into `data/`. The download has the Gerhard Richter file twice (`artworks_gerhard_richter.csv` and `artworks_gerhard_richter1.csv`); only the first is used. Francis Bacon's sales are inside the David Hockney file.

## How to run

Run every command from the root of the repository (the folder this README is in), since the code uses relative paths like `data/...`.

1. Run the tests:

   ```
   python test_eda.py
   python test_models.py
   ```

   Each prints a message saying all tests passed.

2. EDA and Question 1 (about 5 seconds):

   ```
   python eda.py
   ```

3. Image features (optional, needs internet, about 10 to 20 minutes the first time because it downloads the CLIP model and about 1,000 images):

   ```
   python image_features.py
   ```

   This creates `data/image_features.csv`. Some images may fail to download; that is expected and those works are treated as having no image.

4. Models for Questions 2 and 3 (about 1 minute without images, 2 minutes with them):

   ```
   python models.py
   ```

   If `data/image_features.csv` exists, the image feature sets (`+ image` and `+ last sale + image`) are included automatically. Otherwise it prints a note and runs everything else.

All random steps use fixed seeds (`SEEDS` in `models.py`), so the numbers match the report. Plots are saved as PNG files in the repository root.
