# House-Price Prediction in Egypt with Linear Regression

IT412 Artificial Intelligence project. This project predicts the asking price of residential
properties in Egypt from 16,515 PropertyFinder listings dated 2025–2026, using
**linear regression trained two ways**. Both training methods are written from scratch with NumPy:

* **Least squares**, the closed-form Normal Equation `θ = (XᵀX)⁻¹ Xᵀy`. It falls back to the
  pseudo-inverse when `XᵀX` is singular.
* **Batch gradient descent**, which repeats `θ := θ − α · (1/m) Xᵀ(Xθ − y)` until `‖gradient‖ < 10⁻⁶`.

Error metrics are also written from scratch: MSE, RMSE, MAE, MAPE, median APE, R² on prices
in EGP and R² on log(price). **CatBoost** appears only as an external library baseline for
comparison. It is not part of the implemented algorithm.

---

## 1. Install and run

Requirements: Python 3.9 or newer.

```bash
pip install -r requirements.txt
python run_experiments.py                  # every experiment, about 3 minutes
python run_experiments.py --no-catboost    # skip the library baseline, about 1 minute
```

All tables and figures in `results/` are regenerated, and the fixed seeds make every number
reproducible. `catboost` is optional. If it is not installed, Experiment 7 is skipped.

**Web interface** (opens in the browser at http://localhost:8501):

```bash
streamlit run app.py
```

Choose the property details and the training method (least squares or gradient descent) and
the app shows the predicted price, the price per m², the typical range and similar real
listings from the data. Two more tabs show the model's results and how it works.

**Predict a single property from the terminal:**

```bash
python predict.py --area 160 --bedrooms 3 --bathrooms 2 --type Apartment \
                  --town "New Cairo City" --district "The 5th Settlement" --compound Mivida
python predict.py --list district          # allowed values of any column
python predict.py --area 300 --type Villa --town "Sheikh Zayed City" --method gd
```

## 2. Project structure

```
house-price-regression/
├── run_experiments.py        # entry point: runs all experiments, writes results/
├── app.py                    # web interface (Streamlit)
├── predict.py                # command-line price prediction for one property
├── requirements.txt
├── data/
│   └── propertyfinder_egypt_2026.csv   # dataset collected by the team (16,533 rows)
├── src/
│   ├── data_prep.py          # cleaning, train/test split, one-hot encoding, z-score
│   ├── models.py             # LeastSquaresRegression, GradientDescentRegression
│   ├── metrics.py            # MSE, RMSE, MAE, MAPE, MedAPE, R² (from scratch)
│   └── plots.py              # every figure
└── results/
    ├── summary.md            # all tables in one readable file
    ├── tables/               # table01 … table11 (CSV)
    └── figures/              # fig01 … fig15 (PNG)
```

## 3. Dataset

The team collected this dataset from the public **"buy" listings on PropertyFinder Egypt**.
Listings are dated January 2025 to March 2026, and 95% of them are from February–March 2026.
The file holds no personal data such as agent names or phone numbers.

| Column | Meaning |
|---|---|
| **price_egp** | asking price in EGP (**target**) |
| property_type | Apartment, Villa, Townhouse, Chalet, Twin House, Duplex, Penthouse, iVilla, Hotel Apartment |
| area_sqm | area in m² |
| bedrooms, bathrooms | counts (0 = studio) |
| town | 61 towns (New Cairo City, Sheikh Zayed City, …) |
| district | 442 districts (The 5th Settlement, …) |
| compound | 1,429 compounds (Mivida, Hyde Park, …) |
| completion_status | completed, completed_primary, off_plan, off_plan_primary |
| furnished | yes / partly / no / unknown |
| payment_method | cash, installments, cash_or_installments |
| listed_date | date of the listing (used for cleaning only) |

**Task:** supervised regression. **Loss:** `J(θ) = 1/(2m) Σ (θᵀxᵢ − yᵢ)²`.
**Main model:** multiple linear regression that predicts **log(price)**.

## 4. Pre-processing (`src/data_prep.py`)

| Step | Rows left |
|---|---|
| Raw file | 16,533 |
| Remove exact duplicates | 16,533 |
| Keep listings dated 2025-01-01 or later | 16,524 |
| Keep 5,000 ≤ price/m² ≤ 500,000 EGP (mistyped price or area) | 16,515 |

Everything that is learned from the data is fitted on the **training set only**:

* The 20 most frequent towns, 50 districts and 100 compounds keep their own category. All other
  values become `Other`.
* One-hot encoding **drops the most frequent category** of each column. Keeping every category
  alongside the intercept would make `XᵀX` singular (the dummy-variable trap).
* **Duplicated columns are removed.** For example, district "Hyde Park" and compound "Hyde Park"
  mark exactly the same rows. Without this step `XᵀX` is singular (see Experiment 6).
* Every feature is z-score normalised so that one learning rate works for all features.
* The target is log(price in million EGP), and area is log(area). Price is heavily right-skewed
  (`fig01`), and the log turns a multiplicative market ("+10% for a pool") into an additive model.
* The data are split 80/20 with seed 42, giving 13,212 training and 3,303 test listings.

## 5. Experiments

| # | Question | Output |
|---|---|---|
| 1 | Simple regression on area only (raw and log-log), LS vs GD | Table 5, `fig02`, `fig03` |
| 2 | Multiple regression: 3 feature sets × raw vs log target, LS vs GD | Tables 5–6, `fig04`–`fig10` |
| 3 | Gradient descent learning rate α ∈ {0.01, 0.1, 0.4, 0.52} | Table 7, `fig11`, `fig12` |
| 4 | Does GD reach the LS solution? | Table 8, `fig13`, `fig14` |
| 5 | Stability over 5 random splits | Table 11 |
| 6 | Failure case: singular `XᵀX` | Table 9 |
| 7 | Library baseline: CatBoost | Table 10, `fig15` |

## 6. Main results (test set, seed 42)

| Model | Features | R² (log) | MAPE | MedAPE | Within ±20% |
|---|---|---|---|---|---|
| Simple: log(Price) ~ log(Area) | 1 | 0.528 | 53.5 % | 37.2 % | 26.8 % |
| Multiple, town only | 40 | 0.737 | 36.8 % | 26.4 % | 38.5 % |
| Multiple, + district | 90 | 0.766 | 34.3 % | 23.9 % | 42.8 % |
| **Multiple, + district + compound (main)** | 179 | **0.803** | **30.3 %** | **20.4 %** | **49.2 %** |
| CatBoost (library baseline) | 10 raw columns | 0.858 | 25.3 % | 17.2 % | 56.5 % |

LS and GD give the same numbers to 5 decimals in every row of Table 5.

**Findings**

1. **Least squares and gradient descent learn the same model.** The largest coefficient difference
   is 6·10⁻⁵. LS takes 15 ms. GD needs about 2,200 iterations and 5 s. That is the expected trade-off:
   LS is exact and fast for a few hundred features, while GD scales to problems where `XᵀX`
   is too large to invert.
2. **The learning rate is bounded by theory.** The largest eigenvalue of `XᵀX/m` gives the limit
   α < 2/λ_max ≈ 0.47. At α = 0.52 the cost explodes, at α = 0.01 it is still far from the optimum
   after 5,000 iterations, and α = 0.4 converges fastest (Table 7, `fig11`).
3. **Location detail matters most.** Adding district and then compound lowers MAPE from 36.8% to 30.3%.
4. **log(Price) beats raw Price.** The raw-price model reaches a slightly higher R² in EGP
   (0.645 vs 0.617), because it minimises the errors on the most expensive villas. But its MAPE is
   51% and it predicts a **negative** price for 147 test listings. The log model can never predict
   a negative price, and its residuals are even across the price range (`fig07` vs `fig09`).
5. **R² in EGP is unstable** (0.68 ± 0.06 over 5 splits), because a few listings cost over 300M EGP.
   R² on log(price) (0.799 ± 0.006) and MAPE (30.1 ± 0.5%) are the reliable measures here.
6. **Failure case (Table 9):** when duplicated district/compound columns are kept, `XᵀX` is singular.
   The naive inverse produces coefficients around 10¹⁶ and useless predictions. The pseudo-inverse
   fallback and gradient descent both still find a correct solution, with the same predictions as
   the main model.
7. **Villas are the hardest type to price** (median error 26% vs 20% for apartments, Table 6), because
   their price depends on land, view and finishing, which the data do not include.
8. **CatBoost is better** (MAPE 25.3% vs 30.3%) because trees can learn interactions such as
   "villa × coastal town" that a single linear model cannot express. Linear regression stays within
   5 percentage points of it while being fully interpretable (Table 8 converts every coefficient into a
   percentage effect, e.g. +1% area → +0.74% price).

**Limitations:** these are asking prices, not sale prices. The data contain no information on
view, floor, building age or finishing quality. Rare towns, districts and compounds are grouped
into "Other". The data cover one snapshot of a fast-moving market.

## 7. Reproducibility

All settings are constants at the top of `run_experiments.py` (`SEED = 42`, `SEEDS`, `TEST_RATIO = 0.2`,
`GD_ALPHA = 0.4`, `GD_MAX_ITERS = 50000`, `GD_TOL = 1e-6`, `LR_ALPHAS`, `CATBOOST_PARAMS`) and
`src/data_prep.py` (`MIN_DATE`, price-per-m² limits, `TOP_N`). Tested with Python 3.13,
NumPy 2.5, pandas 3.0, Matplotlib 3.11 and CatBoost 1.2.

## 8. References (for the report)

* S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson, 2021 (Ch. 19.6, linear regression).
* PropertyFinder Egypt, buy listings, https://www.propertyfinder.eg (data collected by the team, 2026).
* L. Prokhorenkova et al., "CatBoost: unbiased boosting with categorical features", *NeurIPS*, 2018.
* C. R. Harris et al., "Array programming with NumPy", *Nature* 585, 2020.
