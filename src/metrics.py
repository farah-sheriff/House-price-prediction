"""
metrics.py
----------
Error metrics written from scratch. Inputs are prices in EGP.

    MSE    = (1/m) * sum (y - y_hat)^2          reported in (million EGP)^2
    RMSE   = sqrt(MSE)                          reported in EGP
    MAE    = (1/m) * sum |y - y_hat|            reported in EGP
    MAPE   = (100/m) * sum |y - y_hat| / y      mean percentage error
    MedAPE = median of |y - y_hat| / y * 100    typical percentage error (robust to outliers)
    Within 20% = share of listings predicted within +-20% of the real price
    R^2    = 1 - SS_res / SS_tot,  SS_res = sum (y - y_hat)^2,  SS_tot = sum (y - mean(y))^2

R^2 is reported twice:
  * on prices in EGP    - dominated by the few very expensive villas
  * on log(price)       - treats a 10% error the same for a cheap flat and a costly villa
"""

import numpy as np


def mse(y, y_hat):
    return np.mean((y - y_hat) ** 2)


def rmse(y, y_hat):
    return np.sqrt(mse(y, y_hat))


def mae(y, y_hat):
    return np.mean(np.abs(y - y_hat))


def ape(y, y_hat):
    return np.abs(y - y_hat) / y


def r2_score(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot


def evaluate(y_egp, y_hat_egp):
    y_egp = np.asarray(y_egp, dtype=float)
    y_hat_egp = np.asarray(y_hat_egp, dtype=float)
    errors = ape(y_egp, y_hat_egp)
    n_nonpositive = int(np.sum(y_hat_egp <= 0))
    # log(price) is undefined for a prediction <= 0, so R2 (log) is then reported as NaN
    r2_log = r2_score(np.log(y_egp), np.log(y_hat_egp)) if n_nonpositive == 0 else float("nan")
    return {
        "MSE (M EGP^2)": mse(y_egp / 1e6, y_hat_egp / 1e6),
        "RMSE (EGP)": rmse(y_egp, y_hat_egp),
        "MAE (EGP)": mae(y_egp, y_hat_egp),
        "MAPE (%)": 100 * np.mean(errors),
        "MedAPE (%)": 100 * np.median(errors),
        "Within 20% (%)": 100 * np.mean(errors <= 0.2),
        "R2": r2_score(y_egp, y_hat_egp),
        "R2 (log)": r2_log,
        "Predictions <= 0": n_nonpositive,
    }
