"""
app.py
------
Web interface for the house-price model.

    pip install -r requirements.txt
    streamlit run app.py

Opens in the browser (http://localhost:8501). The model is our own linear regression
(least squares or gradient descent from src/models.py), trained on the dataset when the
app starts.
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_prep import (load_dataset, clean_dataset, train_test_split, Preprocessor, add_bias,
                       TARGET)
from models import LeastSquaresRegression, GradientDescentRegression
from metrics import evaluate

DATA = os.path.join(ROOT, "data", "propertyfinder_egypt_2026.csv")
FIG = os.path.join(ROOT, "results", "figures")

LABELS = {
    "completed": "Ready (resale)", "completed_primary": "Ready (from developer)",
    "off_plan": "Off-plan (resale)", "off_plan_primary": "Off-plan (from developer)",
    "unknown": "Unknown", "yes": "Furnished", "partly": "Partly furnished", "no": "Not furnished",
    "cash": "Cash", "installments": "Installments", "cash_or_installments": "Cash or installments",
}
METHODS = {"Least squares (Normal Equation)": "ls", "Gradient descent": "gd"}

st.set_page_config(page_title="Egypt House-Price Predictor", layout="wide")


# --------------------------------------------------------------------------- #
# Data and model (cached: trained once per method)
# --------------------------------------------------------------------------- #
@st.cache_data
def get_data():
    df, _ = clean_dataset(load_dataset(DATA))
    return df


@st.cache_resource
def get_model(method):
    df = get_data()

    # Honest error estimate: train on 80%, measure on the held-out 20%
    train, test = train_test_split(df, 0.2, 42)
    p_eval = Preprocessor("full")
    Xtr, ytr = p_eval.fit_transform(train)
    Xte, _ = p_eval.transform(test)
    m_eval = LeastSquaresRegression().fit(add_bias(Xtr), ytr)
    errors = evaluate(test[TARGET].values, p_eval.decode_target(m_eval.predict(add_bias(Xte))))

    # Final model: all the data
    prep = Preprocessor("full")
    X, y = prep.fit_transform(df)
    model = (LeastSquaresRegression() if method == "ls"
             else GradientDescentRegression(0.4, 50_000, 1e-6)).fit(add_bias(X), y)
    return prep, model, errors


def options_by_frequency(series):
    return series.value_counts().index.tolist()


def egp(x):
    return f"{x:,.0f} EGP"


df = get_data()

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Egypt House-Price Predictor")
st.caption("Linear regression written from scratch (least squares + gradient descent) · "
           f"trained on {len(df):,} PropertyFinder Egypt listings, 2025–2026")

tab_predict, tab_results, tab_how = st.tabs(["Predict a price", "Model results", "How it works"])

# --------------------------------------------------------------------------- #
# Tab 1 - prediction
# --------------------------------------------------------------------------- #
with tab_predict:
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Property details")
        method_label = st.radio("Training method", list(METHODS), horizontal=True)

        c1, c2 = st.columns(2)
        prop_type = c1.selectbox("Property type", options_by_frequency(df["property_type"]))
        area = c2.number_input("Area (m²)", min_value=20, max_value=3000, value=160, step=10)
        bedrooms = c1.number_input("Bedrooms", min_value=0, max_value=8, value=3)
        bathrooms = c2.number_input("Bathrooms", min_value=0, max_value=8, value=2)

        town = st.selectbox("Town", options_by_frequency(df["town"]))
        town_rows = df[df["town"] == town]
        district = st.selectbox("District", options_by_frequency(town_rows["district"]))
        district_rows = town_rows[town_rows["district"] == district]
        compound = st.selectbox("Compound", options_by_frequency(district_rows["compound"]))

        c3, c4, c5 = st.columns(3)
        status = c3.selectbox("Delivery", options_by_frequency(df["completion_status"]),
                              format_func=LABELS.get)
        furnished = c4.selectbox("Furnishing", ["no", "partly", "yes", "unknown"],
                                 format_func=LABELS.get)
        payment = c5.selectbox("Payment", options_by_frequency(df["payment_method"]),
                               format_func=LABELS.get)

    with right:
        st.subheader("Predicted price")
        method = METHODS[method_label]
        with st.spinner("Training the model..." if method == "gd" else "Loading the model..."):
            prep, model, errors = get_model(method)

        listing = pd.DataFrame([{
            "property_type": prop_type, "area_sqm": float(area), "bedrooms": bedrooms,
            "bathrooms": bathrooms, "town": town, "district": district, "compound": compound,
            "completion_status": status, "furnished": furnished, "payment_method": payment,
            TARGET: 1.0}])
        x_new, _ = prep.transform(listing)
        price = float(prep.decode_target(model.predict(add_bias(x_new)))[0])
        medape = errors["MedAPE (%)"] / 100

        st.metric("Estimated price", egp(price))
        m1, m2 = st.columns(2)
        m1.metric("Price per m²", egp(price / area))
        m2.metric("Typical range", f"{price * (1 - medape) / 1e6:,.1f} – {price * (1 + medape) / 1e6:,.1f} M")
        st.caption(f"Range = ± the model's median error on unseen listings ({medape:.0%}). "
                   f"About {errors['Within 20% (%)']:.0f}% of test predictions fall within ±20% of the real price.")

        if method == "gd":
            st.caption(f"Gradient descent converged in {model.n_iters_run:,} iterations "
                       f"(α = {model.learning_rate}).")

        notes = [f"{col} '{val}' has few listings, so the model treats it as 'Other'."
                 for col, val in [("town", town), ("district", district), ("compound", compound)]
                 if col in prep.keep_values and val not in prep.keep_values[col]]
        for n in notes:
            st.info(n)

        # Similar real listings, as a sanity check
        st.subheader("Similar listings in the data")
        similar = df[(df["town"] == town) & (df["property_type"] == prop_type)
                     & df["area_sqm"].between(area * 0.75, area * 1.25)]
        place = town
        if (similar["district"] == district).sum() >= 3:
            similar = similar[similar["district"] == district]
            place = f"{district}, {town}"
        if len(similar):
            st.write(f"{len(similar)} {prop_type.lower()} listings in {place}, {int(area * 0.75)}–"
                     f"{int(area * 1.25)} m² · median asking price **{egp(similar[TARGET].median())}**")
            show = (similar.sort_values("listed_date", ascending=False)
                    [["district", "compound", "area_sqm", "bedrooms", "bathrooms", TARGET]].head(8))
            show.columns = ["District", "Compound", "Area (m²)", "Beds", "Baths", "Price (EGP)"]
            st.dataframe(show.style.format({"Price (EGP)": "{:,.0f}", "Area (m²)": "{:,.0f}"}),
                         hide_index=True, use_container_width=True)
        else:
            st.write("No similar listings in the data for this town, type and size.")

# --------------------------------------------------------------------------- #
# Tab 2 - results
# --------------------------------------------------------------------------- #
with tab_results:
    _, _, errors = get_model("ls")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAPE (test)", f"{errors['MAPE (%)']:.1f}%")
    k2.metric("Median error (test)", f"{errors['MedAPE (%)']:.1f}%")
    k3.metric("R² on log(price)", f"{errors['R2 (log)']:.3f}")
    k4.metric("Within ±20%", f"{errors['Within 20% (%)']:.0f}%")

    figures = [
        ("fig02_simple_fit_price_area.png", "Simple regression on area: least squares and gradient descent give the same line"),
        ("fig05_pred_vs_actual_log_model.png", "Predicted vs actual prices of the main model (test set)"),
        ("fig04_model_comparison.png", "Adding district and compound lowers the error"),
        ("fig11_gd_learning_rates.png", "Gradient descent: effect of the learning rate"),
        ("fig15_linear_vs_catboost.png", "Our linear regression vs the CatBoost library baseline"),
        ("fig10_error_by_type.png", "Error by property type: villas are the hardest"),
    ]
    if not os.path.exists(os.path.join(FIG, figures[0][0])):
        st.warning("Figures not found. Run `python run_experiments.py` first.")
    else:
        for i in range(0, len(figures), 2):
            cols = st.columns(2)
            for col, (name, caption) in zip(cols, figures[i:i + 2]):
                col.image(os.path.join(FIG, name), caption=caption, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 3 - how it works
# --------------------------------------------------------------------------- #
with tab_how:
    st.markdown("""
**Model.** Multiple linear regression on log(price): `log(price) = θᵀx`, with 179 features
(log area, bedrooms, bathrooms and one-hot encoded type, town, district, compound, delivery,
furnishing, payment), all z-score normalised.

**Least squares** solves the Normal Equation `(XᵀX) θ = Xᵀy` in one step. If `XᵀX` is singular
it falls back to the pseudo-inverse.

**Gradient descent** starts at `θ = 0` and repeats `θ := θ − α · (1/m) Xᵀ(Xθ − y)` until the
gradient norm is below 10⁻⁶. With α = 0.4 it reaches the same θ as least squares.

Both are implemented in `src/models.py` using NumPy only. No machine-learning library is used
for the model. CatBoost appears only as a comparison in the results.

**Limits.** These are asking prices, not sale prices. The data have no view, floor, age or
finishing quality, so villas are predicted less accurately than apartments.
""")
