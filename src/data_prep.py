"""
data_prep.py
------------
Loading, cleaning, splitting and encoding the PropertyFinder Egypt 2026 dataset.

Two stages:
  1. clean_dataset()  - row-level cleaning that learns nothing from the data
                        (date range, impossible price per m2). Done once, before the split.
  2. Preprocessor     - everything that LEARNS from the data (which towns / districts /
                        compounds are frequent, medians, means and standard deviations).
                        It is fitted on the TRAINING set only and then applied to the test
                        set, so no information from the test set leaks into training.
"""

import numpy as np
import pandas as pd

TARGET = "price_egp"
PRICE_UNIT = 1_000_000.0          # models work with prices in millions of EGP

# Cleaning limits (documented in the README and the report)
MIN_DATE = "2025-01-01"           # drop the handful of old listings (old price level)
MIN_PRICE_PER_M2 = 5_000          # EGP/m2 - below / above these the area or price is mistyped
MAX_PRICE_PER_M2 = 500_000

NUMERIC = ["area_sqm", "bedrooms", "bathrooms"]
BASE_CATEGORICAL = ["property_type", "completion_status", "furnished", "payment_method", "town"]

# How many of the most frequent values keep their own category (the rest -> "Other")
TOP_N = {"town": 20, "district": 50, "compound": 100}

FEATURE_SETS = {
    "basic":    NUMERIC + BASE_CATEGORICAL,                          # town only
    "district": NUMERIC + BASE_CATEGORICAL + ["district"],           # + neighbourhood
    "full":     NUMERIC + BASE_CATEGORICAL + ["district", "compound"],
}


# --------------------------------------------------------------------------- #
# 1. Loading and cleaning
# --------------------------------------------------------------------------- #
def load_dataset(path):
    return pd.read_csv(path)


def clean_dataset(raw):
    """Return (clean DataFrame, list of (step, rows left))."""
    df = raw.copy()
    log = [("Raw rows", len(df))]

    for col in ["property_type", "town", "district", "compound", "completion_status",
                "furnished", "payment_method"]:
        df[col] = df[col].astype(str).str.strip()

    df = df.drop_duplicates()
    log.append(("After removing exact duplicates", len(df)))

    df = df[df["listed_date"] >= MIN_DATE]
    log.append((f"After keeping listings dated {MIN_DATE} or later", len(df)))

    ppm = df[TARGET] / df["area_sqm"]
    df = df[(ppm >= MIN_PRICE_PER_M2) & (ppm <= MAX_PRICE_PER_M2)]
    log.append((f"After {MIN_PRICE_PER_M2:,} <= price/m2 <= {MAX_PRICE_PER_M2:,}", len(df)))

    return df.reset_index(drop=True), log


def train_test_split(df, test_ratio=0.2, seed=42):
    """Shuffle the rows with a fixed seed and split them into train / test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_ratio)
    return df.iloc[idx[n_test:]].reset_index(drop=True), df.iloc[idx[:n_test]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Feature encoding (fit on train only)
# --------------------------------------------------------------------------- #
class Preprocessor:
    """
    Turns cleaned rows into a numeric feature matrix X and a target vector y.

    Parameters
    ----------
    feature_set      : "basic", "district" or "full" (see FEATURE_SETS)
    log_target       : if True the target is log(price in millions), else price in millions
    log_area         : if True the area feature is log(area)
    drop_duplicates  : drop one-hot columns that are identical to an earlier column
                       (e.g. district "Hyde Park" and compound "Hyde Park" mark exactly
                       the same rows). Set False to reproduce the singular-matrix problem.

    Steps:
      1. Rare towns / districts / compounds -> "Other" (TOP_N most frequent kept).
      2. One-hot encode every categorical column, dropping the most frequent category
         of each. Keeping all of them together with the intercept would make X^T X
         singular (the "dummy variable trap").
      3. Drop duplicated columns (optional, see above).
      4. Z-score every column: x' = (x - mean) / std.
    """

    def __init__(self, feature_set="full", log_target=True, log_area=True, drop_duplicates=True):
        self.features = FEATURE_SETS[feature_set]
        self.log_target = log_target
        self.log_area = log_area
        self.drop_duplicates = drop_duplicates

    def _group_rare(self, values, col):
        if col in self.keep_values:
            return values.where(values.isin(self.keep_values[col]), "Other")
        return values

    def _frame(self, df):
        parts = []
        for col in self.features:
            if col in NUMERIC:
                values = df[col].astype(float)
                name = col
                if col == "area_sqm" and self.log_area:
                    values, name = np.log(values), "log_area"
                parts.append(values.rename(name))
            else:
                cat = pd.Categorical(self._group_rare(df[col], col), categories=self.categories[col])
                dummies = pd.get_dummies(cat, prefix=col, prefix_sep="=", drop_first=True, dtype=float)
                dummies.index = df.index
                parts.append(dummies)
        return pd.concat(parts, axis=1)

    def fit(self, train_df):
        self.keep_values = {c: train_df[c].value_counts().index[:k].tolist()
                            for c, k in TOP_N.items() if c in self.features}
        self.categories = {}
        for col in self.features:
            if col not in NUMERIC:
                # most frequent category first, so it becomes the dropped baseline
                self.categories[col] = self._group_rare(train_df[col], col).value_counts().index.tolist()
        data = self._frame(train_df)
        if self.drop_duplicates:
            data = data.loc[:, ~data.T.duplicated()]
        self.feature_names = list(data.columns)
        self.mean = np.array(data.mean(), dtype=float)
        self.std = np.array(data.std(ddof=0), dtype=float)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, df):
        data = self._frame(df)[self.feature_names]
        X = (data.values - self.mean) / self.std
        y = self.encode_target(df[TARGET].values)
        return X, y

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)

    # Target conversions -------------------------------------------------------
    def encode_target(self, price_egp):
        y = np.asarray(price_egp, dtype=float) / PRICE_UNIT
        return np.log(y) if self.log_target else y

    def decode_target(self, y):
        """Model output -> price in EGP (used before computing every metric)."""
        y = np.exp(y) if self.log_target else y
        return y * PRICE_UNIT


def add_bias(X):
    """Prepend a column of ones so that theta[0] acts as the intercept."""
    return np.hstack([np.ones((X.shape[0], 1)), X])
