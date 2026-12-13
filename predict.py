"""
predict.py
----------
Predict the price of one property with the main model
(multiple linear regression on log(price), full feature set, least squares).

The model is trained on the whole cleaned dataset in a few milliseconds, then applied
to the property described on the command line.

Examples
    python predict.py --area 160 --bedrooms 3 --bathrooms 2 --type Apartment \
                      --town "New Cairo City" --district "The 5th Settlement" --compound Mivida

    python predict.py --area 300 --bedrooms 4 --bathrooms 4 --type Villa \
                      --town "Sheikh Zayed City" --status off_plan --payment installments

    python predict.py --list town            # show the allowed values of a column
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_prep import load_dataset, clean_dataset, train_test_split, Preprocessor, add_bias, TARGET
from models import LeastSquaresRegression, GradientDescentRegression
from metrics import evaluate

DATA = os.path.join(ROOT, "data", "propertyfinder_egypt_2026.csv")

parser = argparse.ArgumentParser(description="Predict an Egyptian property price (EGP).")
parser.add_argument("--area", type=float, help="area in m2")
parser.add_argument("--bedrooms", type=int, default=3)
parser.add_argument("--bathrooms", type=int, default=2)
parser.add_argument("--type", default="Apartment", dest="property_type")
parser.add_argument("--town", default="New Cairo City")
parser.add_argument("--district", default="unknown")
parser.add_argument("--compound", default="unknown")
parser.add_argument("--status", default="completed", dest="completion_status")
parser.add_argument("--furnished", default="no")
parser.add_argument("--payment", default="cash", dest="payment_method")
parser.add_argument("--method", choices=["ls", "gd"], default="ls",
                    help="least squares (default) or gradient descent")
parser.add_argument("--list", metavar="COLUMN",
                    help="print the values a column can take and exit (e.g. --list district)")
args = parser.parse_args()

df, _ = clean_dataset(load_dataset(DATA))

if args.list:
    print(df[args.list].value_counts().to_string())
    sys.exit(0)
if args.area is None:
    parser.error("--area is required")

# Error measured on the standard test split, so the printed range is honest
train, test = train_test_split(df, 0.2, 42)
prep_eval = Preprocessor("full")
Xtr, ytr = prep_eval.fit_transform(train)
Xte, _ = prep_eval.transform(test)
test_errors = evaluate(test[TARGET].values,
                       prep_eval.decode_target(LeastSquaresRegression().fit(add_bias(Xtr), ytr)
                                               .predict(add_bias(Xte))))

# Final model: trained on all the data
prep = Preprocessor("full")
X, y = prep.fit_transform(df)
X = add_bias(X)
model = (LeastSquaresRegression() if args.method == "ls"
         else GradientDescentRegression(0.4, 50_000, 1e-6)).fit(X, y)

listing = {k: getattr(args, k) for k in ["property_type", "town", "district", "compound",
                                          "completion_status", "furnished", "payment_method"]}
listing.update({"area_sqm": args.area, "bedrooms": args.bedrooms, "bathrooms": args.bathrooms,
                TARGET: 1.0})
for col in ["property_type", "completion_status", "furnished", "payment_method"]:
    if listing[col] not in prep.categories[col]:
        parser.error(f"unknown {col} '{listing[col]}'. Allowed: {', '.join(prep.categories[col])}")

row = pd.DataFrame([listing])
x_new, _ = prep.transform(row)
price = float(prep.decode_target(model.predict(add_bias(x_new)))[0])
medape = test_errors["MedAPE (%)"] / 100

notes = []
for col in ["town", "district", "compound"]:
    if col in prep.keep_values and listing[col] not in prep.keep_values[col]:
        notes.append(f"{col} '{listing[col]}' is not among the frequent values -> treated as 'Other'")

print("\n=== House-price prediction (linear regression, log target) ===")
for k in ["property_type", "area_sqm", "bedrooms", "bathrooms", "town", "district", "compound",
          "completion_status", "furnished", "payment_method"]:
    print(f"  {k:18s}: {listing[k]}")
print(f"\n  Method            : {'least squares' if args.method == 'ls' else 'gradient descent'}")
print(f"  Predicted price   : {price:,.0f} EGP")
print(f"  Price per m2      : {price / args.area:,.0f} EGP")
print(f"  Typical range     : {price * (1 - medape):,.0f} - {price * (1 + medape):,.0f} EGP"
      f"  (± median test error {medape:.0%})")
for n in notes:
    print("  Note:", n)
