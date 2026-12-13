"""
run_experiments.py
------------------
Runs every experiment of the project and writes all tables and figures.

    python run_experiments.py                 # everything (about 3 minutes)
    python run_experiments.py --no-catboost   # skip the CatBoost baseline

Outputs:
    results/tables/*.csv        one CSV per table
    results/figures/*.png       every figure used in the report
    results/summary.md          all tables in one readable file
"""

import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_prep import (load_dataset, clean_dataset, train_test_split, Preprocessor,
                       add_bias, PRICE_UNIT, TARGET, FEATURE_SETS)
from models import LeastSquaresRegression, GradientDescentRegression
from metrics import evaluate
import plots

DATA = os.path.join(ROOT, "data", "propertyfinder_egypt_2026.csv")
FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")

# ---- every setting needed to reproduce the results --------------------------
SEED = 42
SEEDS = [0, 1, 2, 3, 42]        # Experiment 5
TEST_RATIO = 0.2
GD_ALPHA = 0.4                  # main learning rate (stability limit is ~0.47, see Table 6)
GD_MAX_ITERS = 50_000
GD_TOL = 1e-6                   # stop when ||gradient|| < GD_TOL
LR_ALPHAS = [0.01, 0.1, 0.4]    # Experiment 3 (+ one value above the stability limit)
LR_ITERS = 5_000
CATBOOST_PARAMS = dict(iterations=1000, learning_rate=0.08, depth=6, loss_function="RMSE",
                       verbose=0, thread_count=-1, allow_writing_files=False)

USE_CATBOOST = "--no-catboost" not in sys.argv
if USE_CATBOOST:
    try:
        from catboost import CatBoostRegressor
    except ImportError:
        print("catboost is not installed -> Experiment 7 is skipped (pip install catboost)")
        USE_CATBOOST = False

os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
summary = []
T0 = time.perf_counter()


# ---- helpers ------------------------------------------------------------------
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("n/a")
                elif v != 0 and abs(v) < 1e-3:
                    cells.append(f"{v:.2e}")
                elif abs(v) >= 1000:
                    cells.append(f"{v:,.0f}")
                else:
                    cells.append(f"{v:.3f}")
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(df, name, title, note=None, show=None):
    df.to_csv(os.path.join(TAB, name + ".csv"), index=False)
    shown = df if show is None else show
    text = f"\n### {title}\n\n`results/tables/{name}.csv`\n\n" + md_table(shown) + "\n"
    if note:
        text += f"\n{note}\n"
    summary.append(text)
    print(f"\n{title}\n{shown.to_string(index=False)}")


def prepare(train, test, feature_set, log_target, **kw):
    prep = Preprocessor(feature_set, log_target=log_target, log_area=log_target, **kw)
    Xtr, ytr = prep.fit_transform(train)
    Xte, yte = prep.transform(test)
    return prep, add_bias(Xtr), ytr, add_bias(Xte), yte


def fit_both(Xtr, ytr):
    ls = LeastSquaresRegression().fit(Xtr, ytr)
    gd = GradientDescentRegression(GD_ALPHA, GD_MAX_ITERS, GD_TOL).fit(Xtr, ytr)
    return ls, gd


def result_row(model_name, method, model, prep, Xtr, train, Xte, test):
    tr = evaluate(train[TARGET].values, prep.decode_target(model.predict(Xtr)))
    te = evaluate(test[TARGET].values, prep.decode_target(model.predict(Xte)))
    return {"Model": model_name, "Method": method, "Features": Xtr.shape[1] - 1,
            "Train R2": tr["R2"], "Test R2": te["R2"], "Test R2 (log)": te["R2 (log)"],
            "Test MAPE (%)": te["MAPE (%)"], "Test MedAPE (%)": te["MedAPE (%)"],
            "Within 20% (%)": te["Within 20% (%)"], "Test RMSE (EGP)": te["RMSE (EGP)"],
            "Test MAE (EGP)": te["MAE (EGP)"], "Test MSE (M EGP^2)": te["MSE (M EGP^2)"],
            "Predictions <= 0": te["Predictions <= 0"],
            "Fit time (ms)": model.fit_time * 1000,
            "GD iterations": getattr(model, "n_iters_run", 0)}


# =========================================================================== #
# 0. Data
# =========================================================================== #
df, clean_log = clean_dataset(load_dataset(DATA))
train_df, test_df = train_test_split(df, TEST_RATIO, SEED)
y_test = test_df[TARGET].values

save_table(pd.DataFrame(clean_log, columns=["Cleaning step", "Rows"]),
           "table01_cleaning", "Table 1 - Data cleaning steps")

desc = df[[TARGET, "area_sqm", "bedrooms", "bathrooms"]].describe().T
desc = desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].reset_index()
save_table(desc.rename(columns={"index": "Feature"}), "table02_numeric_summary",
           "Table 2 - Numeric columns after cleaning")

types = df["property_type"].value_counts().rename_axis("Property type").reset_index(name="Listings")
med = df.groupby("property_type")[TARGET].median()
ppm = (df[TARGET] / df["area_sqm"]).groupby(df["property_type"]).median()
types["Median price (EGP)"] = types["Property type"].map(med).round(0)
types["Median price per m2 (EGP)"] = types["Property type"].map(ppm).round(0)
save_table(types, "table03_property_types", "Table 3 - Property types")

save_table(pd.DataFrame([{"Set": "Train", "Rows": len(train_df)}, {"Set": "Test", "Rows": len(test_df)}]),
           "table04_split", f"Table 4 - Train/test split (seed = {SEED}, test = {TEST_RATIO:.0%})")

plots.plot_price_distribution(df[TARGET].values / PRICE_UNIT, os.path.join(FIG, "fig01_price_distribution.png"))

rows = []

# =========================================================================== #
# Experiment 1 - Simple linear regression: Price ~ Area
# =========================================================================== #
for log_mode in (False, True):
    prep = Preprocessor("basic", log_target=log_mode, log_area=log_mode)
    prep.features = ["area_sqm"]
    Xtr, ytr = prep.fit_transform(train_df)
    Xte, yte = prep.transform(test_df)
    Xtr, Xte = add_bias(Xtr), add_bias(Xte)
    ls, gd = fit_both(Xtr, ytr)
    name = "Simple: log(Price) ~ log(Area)" if log_mode else "Simple: Price ~ Area"
    for method, m in (("Least squares", ls), ("Gradient descent", gd)):
        rows.append(result_row(name, method, m, prep, Xtr, train_df, Xte, test_df))

    area_line = np.linspace(test_df["area_sqm"].min(), np.percentile(test_df["area_sqm"], 99.5), 200)
    x_line = np.log(area_line) if log_mode else area_line
    X_line = add_bias(((x_line - prep.mean[0]) / prep.std[0]).reshape(-1, 1))
    if log_mode:
        plots.plot_simple_fit_loglog(np.log(test_df["area_sqm"]), yte, x_line,
                                     ls.predict(X_line), gd.predict(X_line),
                                     os.path.join(FIG, "fig03_simple_fit_loglog.png"))
    else:
        plots.plot_simple_fit(test_df["area_sqm"], y_test / PRICE_UNIT, area_line,
                              ls.predict(X_line), gd.predict(X_line),
                              "Simple linear regression: Price vs Area (test set)",
                              os.path.join(FIG, "fig02_simple_fit_price_area.png"))

# =========================================================================== #
# Experiment 2 - Multiple regression: feature sets x target (raw / log)
# =========================================================================== #
FS_LABEL = {"basic": "Multiple (basic: town only)",
            "district": "Multiple (+ district)",
            "full": "Multiple (+ district + compound)"}
main = {}
for fs in ("basic", "district", "full"):
    for log_mode in (False, True):
        prep, Xtr, ytr, Xte, yte = prepare(train_df, test_df, fs, log_mode)
        ls, gd = fit_both(Xtr, ytr)
        name = FS_LABEL[fs] + (", log(Price)" if log_mode else ", Price")
        for method, m in (("Least squares", ls), ("Gradient descent", gd)):
            rows.append(result_row(name, method, m, prep, Xtr, train_df, Xte, test_df))
        main[(fs, log_mode)] = (prep, ls, gd, Xtr, ytr, Xte, yte)
    print(f"  feature set '{fs}' done ({time.perf_counter() - T0:.0f}s)")

results = pd.DataFrame(rows)
short_cols = ["Model", "Method", "Features", "Test R2", "Test R2 (log)", "Test MAPE (%)",
              "Test MedAPE (%)", "Within 20% (%)", "Predictions <= 0", "Fit time (ms)", "GD iterations"]
save_table(results, "table05_model_results",
           "Table 5 - All linear models, least squares vs gradient descent (test set, seed 42)",
           note="Full metrics (train R2, RMSE, MAE, MSE) are in the CSV. R2 (log) is n/a when a "
                "model predicts a price <= 0.",
           show=results[short_cols])

ls_rows = results[(results["Method"] == "Least squares") & results["Model"].str.contains("log")]
plots.plot_model_comparison(["Simple\nlog-log", "Multiple\nbasic", "Multiple\n+ district",
                             "Multiple\n+ district\n+ compound"],
                            ls_rows["Test R2 (log)"].values, ls_rows["Test MAPE (%)"].values,
                            os.path.join(FIG, "fig04_model_comparison.png"),
                            "Adding location detail: log(Price) models, least squares, test set")

# Diagnostics of the main model (full features, log target) and of its raw-price twin
prep, ls, gd, Xtr, ytr, Xte, yte = main[("full", True)]
pred_log_model = prep.decode_target(ls.predict(Xte))
r_main = evaluate(y_test, pred_log_model)
plots.plot_pred_vs_actual(y_test / PRICE_UNIT, pred_log_model / PRICE_UNIT,
                          f"Predicted vs actual - log(Price) model (MAPE = {r_main['MAPE (%)']:.1f}%)",
                          os.path.join(FIG, "fig05_pred_vs_actual_log_model.png"))
prep_raw, ls_raw = main[("full", False)][0], main[("full", False)][1]
pred_raw_model = prep_raw.decode_target(ls_raw.predict(main[("full", False)][5]))
r_raw = evaluate(y_test, pred_raw_model)
plots.plot_pred_vs_actual(y_test / PRICE_UNIT, pred_raw_model / PRICE_UNIT,
                          f"Predicted vs actual - raw Price model (MAPE = {r_raw['MAPE (%)']:.1f}%)",
                          os.path.join(FIG, "fig06_pred_vs_actual_raw_model.png"))

log_res = yte - ls.predict(Xte)
plots.plot_residuals(ls.predict(Xte), log_res, "Predicted log(price in million EGP)",
                     "Residual on log scale", "Residuals of the log(Price) model (test set)",
                     os.path.join(FIG, "fig07_residuals_log_model.png"))
plots.plot_residual_hist(log_res, "Residual on log scale (0.1 ≈ 10% error)",
                         "Distribution of residuals - log(Price) model (test set)",
                         os.path.join(FIG, "fig08_residual_hist_log_model.png"))
plots.plot_residuals(pred_raw_model / PRICE_UNIT, (y_test - pred_raw_model) / PRICE_UNIT,
                     "Predicted price (million EGP)", "Residual (million EGP)",
                     "Residuals of the raw Price model (test set)",
                     os.path.join(FIG, "fig09_residuals_raw_model.png"))

# Where does the main model fail? Error by property type
err = np.abs(y_test - pred_log_model) / y_test * 100
by_type = (pd.DataFrame({"Property type": test_df["property_type"], "err": err})
           .groupby("Property type")["err"].agg(["count", "median", "mean"]).reset_index())
by_type.columns = ["Property type", "Test listings", "MedAPE (%)", "MAPE (%)"]
by_type = by_type.sort_values("MedAPE (%)").reset_index(drop=True)
save_table(by_type, "table06_error_by_type",
           "Table 6 - Error of the main model by property type (test set)")
plots.plot_error_by_group(by_type["Property type"].tolist(), by_type["MedAPE (%)"].values,
                          by_type["Test listings"].values, "Error of the main model by property type",
                          os.path.join(FIG, "fig10_error_by_type.png"))

# =========================================================================== #
# Experiment 3 - Gradient descent learning rate
# =========================================================================== #
m = Xtr.shape[0]
lam_max = np.linalg.eigvalsh(Xtr.T @ Xtr / m).max()
alpha_limit = 2 / lam_max
ls_cost = GradientDescentRegression.cost(Xtr, ytr, ls.theta)
diverge_alpha = round(1.1 * alpha_limit, 2)

lr_rows, histories = [], []
for a in LR_ALPHAS + [diverge_alpha]:
    g = GradientDescentRegression(a, LR_ITERS, tol=0).fit(Xtr, ytr)
    hist = np.asarray(g.cost_history)
    reached = np.where(hist - ls_cost < 1e-6 * ls_cost)[0]
    if g.diverged:
        plots.plot_divergence(hist, a, os.path.join(FIG, "fig12_gd_divergence.png"))
        test_mape, final = float("nan"), float("inf")
    else:
        histories.append((f"α = {a}", hist))
        test_mape, final = evaluate(y_test, prep.decode_target(g.predict(Xte)))["MAPE (%)"], hist[-1]
    lr_rows.append({"Learning rate": a, "Converged": "No (diverged)" if g.diverged else "Yes",
                    f"Train cost after {LR_ITERS} it.": final,
                    "Iterations to reach LS cost": int(reached[0]) if len(reached) else -1,
                    "Test MAPE (%)": test_mape, "Time (s)": g.fit_time})
save_table(pd.DataFrame(lr_rows), "table07_learning_rates",
           "Table 7 - Gradient descent learning rate (main model)",
           note=f"Largest eigenvalue of XᵀX/m = {lam_max:.3f} → stability limit α < 2/λ_max = "
                f"{alpha_limit:.3f}. 'Iterations to reach LS cost' = first iteration whose cost is within "
                f"a relative 1e-6 of the least-squares cost; -1 = not reached in {LR_ITERS} iterations.")
plots.plot_learning_rates(histories, ls_cost, os.path.join(FIG, "fig11_gd_learning_rates.png"))
print(f"  learning rates done ({time.perf_counter() - T0:.0f}s)")

# =========================================================================== #
# Experiment 4 - Does gradient descent reach the least-squares solution?
# =========================================================================== #
g = GradientDescentRegression(GD_ALPHA, 3000, tol=0).fit(Xtr, ytr, record_theta=True)
plots.plot_convergence_to_ls([np.linalg.norm(t - ls.theta) for t in g.theta_history],
                             os.path.join(FIG, "fig13_gd_distance_to_ls.png"))


def readable_effect(feature, theta, std):
    beta = theta / std                                  # undo the z-score
    if feature == "log_area":
        return f"+1% area -> {beta:+.2f}% price"
    if feature in ("bedrooms", "bathrooms"):
        return f"+1 {feature[:-1]} -> {100 * (np.exp(beta) - 1):+.1f}% price"
    return f"{100 * (np.exp(beta) - 1):+.1f}% vs baseline"


coef = pd.DataFrame({"Feature": ["Intercept"] + prep.feature_names,
                     "Least squares": ls.theta, "Gradient descent": gd.theta})
coef["Abs difference"] = (coef["Least squares"] - coef["Gradient descent"]).abs()
coef["Effect in original units"] = ["-"] + [readable_effect(f, t, s) for f, t, s in
                                           zip(prep.feature_names, ls.theta[1:], prep.std)]
top = coef.iloc[1:].reindex(coef.iloc[1:]["Least squares"].abs().sort_values(ascending=False).index)
baselines = ", ".join(f"{c} = {v[0]}" for c, v in prep.categories.items())
save_table(coef, "table08_coefficients",
           f"Table 8 - Coefficients of the main model (top 25 of {len(coef) - 1} by size)",
           note=f"Max |θ_LS − θ_GD| = {coef['Abs difference'].max():.2e}. Dropped baseline categories: "
                f"{baselines}. Every coefficient multiplies a z-scored feature; the last column "
                f"converts it back to real units.",
           show=pd.concat([coef.iloc[:1], top.head(25)]))
plots.plot_coefficients(top["Feature"].head(15).tolist(), top["Least squares"].head(15).values,
                        top["Gradient descent"].head(15).values,
                        "Coefficient on log(price) per +1 std of the feature",
                        os.path.join(FIG, "fig14_coefficients.png"))

# =========================================================================== #
# Experiment 6 - Failure case: a singular XᵀX matrix
# =========================================================================== #
sing_rows = []
p_dup, A_dup, b_dup, B_dup, _ = prepare(train_df, test_df, "full", True, drop_duplicates=False)
rank = np.linalg.matrix_rank(A_dup)
for label, model in [("Naive inverse (XᵀX)⁻¹", LeastSquaresRegression(safe=False)),
                     ("Safe least squares (pinv fallback)", LeastSquaresRegression(safe=True)),
                     ("Gradient descent", GradientDescentRegression(GD_ALPHA, GD_MAX_ITERS, GD_TOL))]:
    try:
        model.fit(A_dup, b_dup)
        with np.errstate(over="ignore", invalid="ignore"):
            r = evaluate(y_test, p_dup.decode_target(model.predict(B_dup)))
        mape_v, r2_v, max_theta = r["MAPE (%)"], r["R2 (log)"], np.abs(model.theta).max()
        status = "ran"
    except np.linalg.LinAlgError as e:
        mape_v = r2_v = max_theta = float("nan")
        status = f"error: {e}"
    sing_rows.append({"Method": label, "Status": status, "Test MAPE (%)": mape_v,
                      "Test R2 (log)": r2_v, "Largest |θ|": max_theta})
sing_rows.append({"Method": "Least squares after dropping duplicated columns (used everywhere else)",
                  "Status": "ran", "Test MAPE (%)": r_main["MAPE (%)"],
                  "Test R2 (log)": r_main["R2 (log)"], "Largest |θ|": np.abs(ls.theta).max()})
save_table(pd.DataFrame(sing_rows), "table09_singular_matrix",
           "Table 9 - Failure case: district and compound columns that duplicate each other",
           note=f"Without dropping duplicated one-hot columns the design matrix has {A_dup.shape[1]} "
                f"columns but rank {rank}, so XᵀX is singular (condition number "
                f"{np.linalg.cond(A_dup.T @ A_dup):.1e}).")
print(f"  singular-matrix experiment done ({time.perf_counter() - T0:.0f}s)")

# =========================================================================== #
# Experiment 7 - Library baseline: CatBoost (not written by the team)
# =========================================================================== #
CB_COLS = ["area_sqm", "bedrooms", "bathrooms", "property_type", "completion_status", "furnished",
           "payment_method", "town", "district", "compound"]
CB_CAT = CB_COLS[3:]


def catboost_fit_predict(train, test, seed):
    model = CatBoostRegressor(random_seed=seed, **CATBOOST_PARAMS)
    t = time.perf_counter()
    model.fit(train[CB_COLS], np.log(train[TARGET].values / PRICE_UNIT), cat_features=CB_CAT)
    return np.exp(model.predict(test[CB_COLS])) * PRICE_UNIT, time.perf_counter() - t


if USE_CATBOOST:
    cb_pred, cb_time = catboost_fit_predict(train_df, test_df, SEED)
    r_cb = evaluate(y_test, cb_pred)
    comp = []
    for name, r, t in [("Linear regression - least squares (ours)", r_main, ls.fit_time),
                       ("Linear regression - gradient descent (ours)",
                        evaluate(y_test, prep.decode_target(gd.predict(Xte))), gd.fit_time),
                       ("CatBoost (library baseline)", r_cb, cb_time)]:
        comp.append({"Model": name, "Test R2": r["R2"], "Test R2 (log)": r["R2 (log)"],
                     "Test MAPE (%)": r["MAPE (%)"], "Test MedAPE (%)": r["MedAPE (%)"],
                     "Within 20% (%)": r["Within 20% (%)"], "Fit time (s)": t})
    save_table(pd.DataFrame(comp), "table10_catboost_baseline",
               "Table 10 - Our linear regression vs a CatBoost baseline (same split, same columns)",
               note="CatBoost (gradient-boosted decision trees) is an external library and is used "
                    f"only as a reference point. Parameters: {CATBOOST_PARAMS}; not tuned on the test set.")
    plots.plot_model_comparison(["Linear regression\n(least squares)", "Linear regression\n(gradient descent)",
                                 "CatBoost\n(library)"],
                                [c["Test R2 (log)"] for c in comp], [c["Test MAPE (%)"] for c in comp],
                                os.path.join(FIG, "fig15_linear_vs_catboost.png"),
                                "Our linear regression vs a CatBoost baseline (test set)")
    print(f"  CatBoost done ({time.perf_counter() - T0:.0f}s)")

# =========================================================================== #
# Experiment 5 - Stability over 5 random splits
# =========================================================================== #
seed_rows = []
for s in SEEDS:
    tr, te = train_test_split(df, TEST_RATIO, s)
    for log_mode in (False, True):
        p, A, b, B, _ = prepare(tr, te, "full", log_mode)
        candidates = [("Linear LS", LeastSquaresRegression().fit(A, b))]
        if log_mode:
            candidates.append(("Linear GD", GradientDescentRegression(GD_ALPHA, GD_MAX_ITERS, GD_TOL).fit(A, b)))
        for method, mdl in candidates:
            r = evaluate(te[TARGET].values, p.decode_target(mdl.predict(B)))
            seed_rows.append({"Seed": s, "Model": f"{method}, {'log(Price)' if log_mode else 'Price'}",
                              "Test R2": r["R2"], "Test R2 (log)": r["R2 (log)"],
                              "Test MAPE (%)": r["MAPE (%)"]})
    if USE_CATBOOST:
        r = evaluate(te[TARGET].values, catboost_fit_predict(tr, te, s)[0])
        seed_rows.append({"Seed": s, "Model": "CatBoost, log(Price)", "Test R2": r["R2"],
                          "Test R2 (log)": r["R2 (log)"], "Test MAPE (%)": r["MAPE (%)"]})
    print(f"  seed {s} done ({time.perf_counter() - T0:.0f}s)")
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(os.path.join(TAB, "table11_seed_stability_all_runs.csv"), index=False)
agg = seeds.groupby("Model", sort=False).agg(
    **{"R2 mean": ("Test R2", "mean"), "R2 std": ("Test R2", "std"),
       "R2 (log) mean": ("Test R2 (log)", "mean"), "R2 (log) std": ("Test R2 (log)", "std"),
       "MAPE mean (%)": ("Test MAPE (%)", "mean"), "MAPE std": ("Test MAPE (%)", "std")}).reset_index()
save_table(agg, "table11_seed_stability", f"Table 11 - Mean and std over {len(SEEDS)} random splits",
           note=f"Seeds: {SEEDS}. Every run uses the full feature set.")

# =========================================================================== #
with open(os.path.join(ROOT, "results", "summary.md"), "w", encoding="utf-8") as f:
    f.write("# Results summary (generated by run_experiments.py)\n\n")
    f.write(f"Dataset: `data/propertyfinder_egypt_2026.csv`. Seed = {SEED}, test ratio = {TEST_RATIO}, "
            f"GD α = {GD_ALPHA}, max iterations = {GD_MAX_ITERS}, stop when ||gradient|| < {GD_TOL}.\n")
    f.write(f"\nMain model = multiple linear regression on log(Price) with the full feature set "
            f"({len(prep.feature_names)} features + intercept).\n")
    f.write("\n".join(summary))
print(f"\nDone in {time.perf_counter() - T0:.0f}s. Tables: results/tables, figures: results/figures, "
      f"summary: results/summary.md")
