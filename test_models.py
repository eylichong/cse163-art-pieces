"""
Esme LiChong
CSE 163 Final Project: tests for models.py

Uses the same small hand-made file as test_eda.py, plus tiny made-up
examples where the right answer is easy to work out by hand.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import eda
import models


TEST_FILES = ["data/test_data/artworks_test.csv"]


def load_test_data():
    """Returns the cleaned test file."""
    return eda.clean(eda.load_data(TEST_FILES))


def test_build_features():
    features, groups, labels, artists = models.build_features(
        load_test_data())
    # 6 works; 4 number columns + 5 artists + 5 mediums
    assert features.shape == (6, 14)
    assert len(groups["artist"]) == 5
    assert groups["medium"] == ["medium_acrylic", "medium_oil",
                                "medium_other", "medium_paper",
                                "medium_unknown"]
    # Head has no year, so it gets the median of the other 5 years: 1975
    assert list(features["year_made"]) == [1982, 1983, 1890, 1968, 1975,
                                           1975]
    assert list(features["year_missing"]) == [0, 0, 0, 0, 1, 0]
    assert list(features["years_held"]) == [33, 5, 33, 38, 0, 1]
    # Untitled has no medium, so it is labeled unknown
    assert features.loc[0, "medium_unknown"] == 1
    assert abs(labels[0] - np.log10(110500000)) < 1e-9
    assert abs(features.loc[5, "log_last_sale"] - np.log10(378)) < 1e-9
    assert artists[2] == "CLAUDE MONET (b. 1840 d. 1926)"


def test_build_features_with_images():
    image_df = pd.DataFrame({
        "image_url": ["https://test/a1.jpg", "https://test/c3.jpg",
                      "https://test/a1.jpg"],
        "pc1": [1.0, -1.0, 1.0],
        "pc2": [0.5, 2.0, 0.5],
    })
    features, groups, labels, artists = models.build_features(
        load_test_data(), image_df)
    # The repeated a1 row must not create an extra row
    assert len(features) == 6
    assert groups["image"] == ["pc1", "pc2"]
    # Works without a matching image get 0 (the average image)
    assert list(features["pc1"]) == [1.0, 0, -1.0, 0, 0, 0]
    assert list(features["pc2"]) == [0.5, 0, 2.0, 0, 0, 0]


def test_feature_sets():
    assert list(models.feature_sets(False)) == [
        "Artist, medium, year", "+ last sale", "Last sale only"]
    assert len(models.feature_sets(True)) == 5
    assert "image" in models.feature_sets(True)["+ image"]


def test_columns_for():
    groups = {"a": ["x1", "x2"], "b": ["x3"]}
    assert models.columns_for(groups, ["a", "b"]) == ["x1", "x2", "x3"]
    assert models.columns_for(groups, ["b"]) == ["x3"]


def test_baseline_predict():
    train_labels = pd.Series([1.0, 3.0, 10.0])
    train_artists = pd.Series(["a", "a", "b"])
    test_artists = pd.Series(["b", "a"])
    guess = models.baseline_predict(train_labels, train_artists,
                                    test_artists)
    # artist a's median is 2, artist b's is 10
    assert list(guess) == [10.0, 2.0]


def test_typical_error_factor():
    y_true = np.array([2.0, 3.0, 4.0])
    y_pred = np.array([2.0, 3.5, 6.0])
    # errors are 0, 0.5, 2 so the median is 0.5 and the factor 10 ** 0.5
    factor = models.typical_error_factor(y_true, y_pred)
    assert abs(factor - 10 ** 0.5) < 1e-9


def test_group_importance():
    # y depends only on x1, so shuffling x2 should change nothing and
    # shuffling x1 should hurt a lot.
    x = pd.DataFrame({"x1": np.arange(20.0), "x2": np.arange(20.0) % 3})
    y = 2 * x["x1"]
    model = LinearRegression()
    model.fit(x, y)
    groups = {"one": ["x1"], "two": ["x2"]}
    result = models.group_importance(model, x, y, groups, ["one", "two"])
    result = result.set_index("group")
    assert abs(result.loc["two", "importance"]) < 1e-9
    assert result.loc["one", "importance"] > 0.5
    assert list(result.index) == ["one", "two"]


def main():
    test_build_features()
    test_build_features_with_images()
    test_feature_sets()
    test_columns_for()
    test_baseline_predict()
    test_typical_error_factor()
    test_group_importance()
    print("All model tests passed!")


if __name__ == "__main__":
    main()
