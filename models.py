"""
Esme LiChong
CSE 163 Final Project: Modeling

Answers Questions 2 and 3. Trains a linear regression and a tuned random
forest to predict log10 sale price, compares them to a baseline that
guesses each artist's median price, measures how much the last sale price
adds, and uses permutation importance to see which features matter most.

If data/image_features.csv exists (made by image_features.py), each
painting's CLIP image features are added as another group of features.
If it does not exist, everything else still runs without them.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

import eda


IMAGE_FILE = "data/image_features.csv"

# The first seed is the main split used for tuning and for the plots.
# The other four are extra splits to check the results aren't a fluke.
SEEDS = [163, 1, 2, 3, 4]

PARAM_GRID = {
    "max_depth": [None, 10],
    "min_samples_leaf": [1, 3, 5],
    "max_features": [1.0, 0.5],
}

BASE_GROUPS = ["artist", "medium", "year made"]
MARKET_GROUPS = ["last sale price", "years held"]


def load_image_features(file):
    """
    Returns the image features DataFrame saved by image_features.py, or
    None if the file hasn't been made yet.
    """
    try:
        return pd.read_csv(file)
    except FileNotFoundError:
        return None


def build_features(df, image_df=None):
    """
    Turns the cleaned DataFrame df into numbers a model can use. Returns
    the features, a dictionary from each feature group's name to its
    columns, the labels (log10 sale price), and each row's artist.

    Missing medium is labeled "unknown". Missing year made is filled with
    the median year, and year_missing marks which rows were filled. If
    image_df is given, its image components are added; rows with no image
    get 0, which is the average image because PCA components are centered.
    """
    data = df.reset_index(drop=True)
    groups = {}

    if image_df is not None:
        image_df = image_df.drop_duplicates("image_url")
        data = data.merge(image_df, on="image_url", how="left")
        image_cols = []
        for col in image_df.columns:
            if col.startswith("pc"):
                image_cols.append(col)
        data[image_cols] = data[image_cols].fillna(0)
        groups["image"] = image_cols

    data["medium"] = data["medium"].fillna("unknown")
    data["year_missing"] = data["year_made"].isna().astype(int)
    data["year_made"] = data["year_made"].fillna(data["year_made"].median())
    data["log_last_sale"] = np.log10(data["last_sale_price"])

    artist_cols = pd.get_dummies(data["artist"], prefix="artist", dtype=int)
    medium_cols = pd.get_dummies(data["medium"], prefix="medium", dtype=int)
    groups["artist"] = list(artist_cols.columns)
    groups["medium"] = list(medium_cols.columns)
    groups["year made"] = ["year_made", "year_missing"]
    groups["last sale price"] = ["log_last_sale"]
    groups["years held"] = ["years_held"]

    features = data[["year_made", "year_missing", "log_last_sale",
                     "years_held"]].join(artist_cols).join(medium_cols)
    if image_df is not None:
        features = features.join(data[groups["image"]])

    labels = np.log10(data["sale_price"])
    return features, groups, labels, data["artist"]


def feature_sets(has_images):
    """
    Returns a dictionary from each feature set's name to the feature
    groups it uses. Information is added one kind at a time.
    """
    sets = {"Artist, medium, year": BASE_GROUPS}
    if has_images:
        sets["+ image"] = BASE_GROUPS + ["image"]
    sets["+ last sale"] = BASE_GROUPS + MARKET_GROUPS
    if has_images:
        sets["+ last sale + image"] = BASE_GROUPS + MARKET_GROUPS + ["image"]
    sets["Last sale only"] = MARKET_GROUPS
    return sets


def columns_for(groups, group_names):
    """Returns all the columns that belong to the groups in group_names."""
    columns = []
    for name in group_names:
        columns = columns + groups[name]
    return columns


def split(features, labels, artists, seed):
    """
    Splits the data 80/20 into training and test sets. The split is
    stratified by artist so every artist appears in both sets.
    """
    return train_test_split(features, labels, artists, test_size=0.2,
                            random_state=seed, stratify=artists)


def baseline_predict(train_labels, train_artists, test_artists):
    """
    Predicts the median training log price of each test row's artist.
    """
    medians = train_labels.groupby(train_artists).median()
    return test_artists.map(medians)


def tune_forest(x_train, y_train):
    """
    Uses 5-fold cross validation on the training set to pick the random
    forest settings in PARAM_GRID. Returns the best settings.
    """
    forest = RandomForestRegressor(n_estimators=200, random_state=163)
    search = GridSearchCV(forest, PARAM_GRID, cv=5, scoring="r2",
                          n_jobs=-1)
    search.fit(x_train, y_train)
    return search.best_params_


def fit_forest(x_train, y_train, params):
    """Fits a random forest with the given settings and returns it."""
    forest = RandomForestRegressor(n_estimators=200, random_state=163,
                                   n_jobs=-1, **params)
    forest.fit(x_train, y_train)
    return forest


def run_experiments(features, groups, labels, artists, sets):
    """
    For every seed in SEEDS and every feature set in sets, trains a linear
    regression and a random forest and records their test R². Also records
    the artist-median baseline. The forest settings are tuned once per
    feature set on the main (first) split and reused for the other splits.

    Returns a DataFrame of results and a dictionary of tuned settings.
    """
    rows = []
    best_params = {}
    for seed in SEEDS:
        x_train, x_test, y_train, y_test, a_train, a_test = split(
            features, labels, artists, seed)

        guess = baseline_predict(y_train, a_train, a_test)
        rows.append({"seed": seed, "features": "Artist median",
                     "model": "Baseline", "r2": r2_score(y_test, guess)})

        for set_name, group_names in sets.items():
            cols = columns_for(groups, group_names)
            if seed == SEEDS[0]:
                best_params[set_name] = tune_forest(x_train[cols], y_train)

            linear = LinearRegression()
            linear.fit(x_train[cols], y_train)
            rows.append({"seed": seed, "features": set_name,
                         "model": "Linear regression",
                         "r2": r2_score(y_test, linear.predict(x_test[cols]))})

            forest = fit_forest(x_train[cols], y_train, best_params[set_name])
            rows.append({"seed": seed, "features": set_name,
                         "model": "Random forest",
                         "r2": r2_score(y_test, forest.predict(x_test[cols]))})
    return pd.DataFrame(rows), best_params


def summarize(results):
    """
    Returns the test R² on the main split plus the mean and standard
    deviation across all splits, for each feature set and model.
    """
    main = results[results["seed"] == SEEDS[0]]
    main = main.set_index(["features", "model"])["r2"]
    grouped = results.groupby(["features", "model"])["r2"]
    summary = pd.DataFrame({"main_split_r2": main,
                            "mean_r2": grouped.mean(),
                            "std_r2": grouped.std()})
    return summary.sort_values("mean_r2", ascending=False).round(3)


def group_importance(model, x_test, y_test, groups, group_names,
                     repeats=20):
    """
    Permutation importance by feature group: shuffles all the columns of
    one group together (so the 9 artist columns move as one feature) and
    measures how much test R² drops. Bigger drops mean the model relies
    on that group more. Averages over repeats shuffles.
    """
    cols = columns_for(groups, group_names)
    base = r2_score(y_test, model.predict(x_test[cols]))
    rows = []
    for name in group_names:
        drops = []
        for i in range(repeats):
            shuffled = x_test[cols].copy()
            new_order = x_test[groups[name]].sample(frac=1, random_state=i)
            shuffled[groups[name]] = new_order.values
            drops.append(base - r2_score(y_test, model.predict(shuffled)))
        rows.append({"group": name, "importance": np.mean(drops),
                     "std": np.std(drops)})
    result = pd.DataFrame(rows)
    return result.sort_values("importance", ascending=False)


def typical_error_factor(y_true, y_pred):
    """
    Returns the median factor a prediction is off by. Since labels are
    log10 prices, an error of 0.3 means the guess was off by 10 ** 0.3,
    about 2 times, in either direction.
    """
    return 10 ** np.median(np.abs(y_true - y_pred))


def plot_r2(summary, baseline_r2):
    """
    Saves a bar chart of mean test R² for each feature set and model,
    with error bars for the standard deviation across splits and a dashed
    line for the artist-median baseline.
    """
    models = summary.reset_index()
    models = models[models["model"] != "Baseline"]
    set_names = list(models[models["model"] == "Linear regression"]
                     .sort_values("mean_r2")["features"])
    positions = np.arange(len(set_names))
    width = 0.38

    plt.figure(figsize=(10, 5))
    colors = {"Linear regression": "#9bc1ee", "Random forest": "#2a78d6"}
    offsets = {"Linear regression": -width / 2, "Random forest": width / 2}
    for model in ["Linear regression", "Random forest"]:
        rows = models[models["model"] == model].set_index("features")
        rows = rows.loc[set_names]
        plt.bar(positions + offsets[model], rows["mean_r2"], width,
                yerr=rows["std_r2"], capsize=4, label=model,
                color=colors[model])
    plt.axhline(baseline_r2, linestyle="--", color="gray",
                label="Baseline: artist median")
    plt.xticks(positions, set_names)
    plt.ylim(0, 1)
    plt.xlabel("Features used")
    plt.ylabel("Test R² (mean of 5 splits)")
    plt.title("How Well Each Model Predicts Log Sale Price")
    plt.legend(loc="upper left")
    plt.savefig("r2_by_model.png", bbox_inches="tight")
    plt.close()


def plot_importance(no_market, with_market):
    """
    Saves two side-by-side bar charts of permutation importance: one for
    the model without market history and one with it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = [(no_market, "Without last sale price", axes[0]),
              (with_market, "With last sale price", axes[1])]
    for result, title, ax in panels:
        result = result.sort_values("importance")
        ax.barh(result["group"], result["importance"], xerr=result["std"],
                color="#2a78d6", capsize=3)
        ax.set_title(title)
        ax.set_xlabel("Drop in test R² when shuffled")
    fig.suptitle("Which Features the Random Forest Relies On")
    plt.savefig("feature_importance.png", bbox_inches="tight")
    plt.close()


def plot_predicted_vs_actual(y_test, predictions, r2):
    """
    Saves a scatter plot of predicted vs actual sale price for the full
    model on the main test set. Points on the dashed line are perfect.
    """
    actual = 10 ** y_test
    predicted = 10 ** predictions
    plt.figure(figsize=(6, 6))
    plt.scatter(actual, predicted, alpha=0.5, color="#2a78d6")
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    plt.plot([low, high], [low, high], linestyle="--", color="gray",
             label="Perfect prediction")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual sale price (USD, log scale)")
    plt.ylabel("Predicted sale price (USD, log scale)")
    plt.title("Full Model on the Test Set (R² = " + str(round(r2, 2)) + ")")
    plt.legend()
    plt.savefig("predicted_vs_actual.png", bbox_inches="tight")
    plt.close()


def main():
    df = eda.clean(eda.load_data(eda.DATA_FILES)).reset_index(drop=True)
    image_df = load_image_features(IMAGE_FILE)
    has_images = image_df is not None
    if has_images:
        print("Using image features from", IMAGE_FILE)
    else:
        print("No", IMAGE_FILE, "found, so running without image features.")
        print("Run image_features.py first to add them.")

    features, groups, labels, artists = build_features(df, image_df)
    sets = feature_sets(has_images)

    results, best_params = run_experiments(features, groups, labels,
                                           artists, sets)
    summary = summarize(results)
    print("\nTest R² by feature set and model:")
    print(summary)
    print("\nBest random forest settings per feature set:")
    for set_name, params in best_params.items():
        print(" ", set_name, params)

    baseline_r2 = summary.loc[("Artist median", "Baseline"), "mean_r2"]
    plot_r2(summary, baseline_r2)

    # Feature importance and the error factor use the main split.
    x_train, x_test, y_train, y_test, a_train, a_test = split(
        features, labels, artists, SEEDS[0])

    no_market = list(sets["Artist, medium, year"])
    with_market = BASE_GROUPS + MARKET_GROUPS
    if has_images:
        no_market = no_market + ["image"]
        with_market = with_market + ["image"]

    importances = []
    for group_names in [no_market, with_market]:
        cols = columns_for(groups, group_names)
        params = tune_forest(x_train[cols], y_train)
        forest = fit_forest(x_train[cols], y_train, params)
        importance = group_importance(forest, x_test, y_test, groups,
                                      group_names)
        importances.append(importance)
        predictions = forest.predict(x_test[cols])
        print("\nPermutation importance using", group_names)
        print(importance.round(3))
        print("Typical error factor:",
              round(typical_error_factor(y_test, predictions), 2))

    plot_importance(importances[0], importances[1])

    guess = baseline_predict(y_train, a_train, a_test)
    print("\nBaseline typical error factor:",
          round(typical_error_factor(y_test, guess), 2))

    # The last forest fit above is the full model with every feature.
    r2 = r2_score(y_test, predictions)
    plot_predicted_vs_actual(y_test, predictions, r2)

    test_rows = df.loc[y_test.index].copy()
    test_rows["predicted_price"] = (10 ** predictions).round()
    test_rows["ratio"] = test_rows["sale_price"] / test_rows["predicted_price"]
    show = ["title", "artist", "last_sale_price", "sale_price",
            "predicted_price", "ratio"]
    print("\nSold for much more than predicted:")
    print(test_rows.sort_values("ratio", ascending=False)[show]
          .head(5).to_string())
    print("\nSold for much less than predicted:")
    print(test_rows.sort_values("ratio")[show].head(5).to_string())


if __name__ == "__main__":
    main()
