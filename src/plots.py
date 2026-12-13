"""
plots.py
--------
All figures for the report. Every function saves one PNG into results/figures/.
Prices are passed in millions of EGP.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical palette (fixed order, never cycled)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID, POINT = "#191919", "#666666", "#e6e6e6", "#9aa3ad"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def plot_price_distribution(price_m, path):
    """Two panels: raw price is heavily right-skewed, log(price) is close to symmetric."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(price_m, bins=80, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[0].set_xlabel("Price (million EGP)")
    axes[0].set_title("Price")
    axes[1].hist(np.log(price_m), bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[1].set_xlabel("log(Price in million EGP)")
    axes[1].set_title("log(Price)")
    for ax in axes:
        ax.set_ylabel("Number of listings")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Distribution of the target before and after the log transform", color=INK, fontsize=11)
    _save(fig, path)


def plot_error_by_group(groups, medape, counts, title, path):
    order = np.argsort(medape)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(groups) + 1.2))
    y = np.arange(len(groups))
    ax.barh(y, np.asarray(medape)[order], color=BLUE, height=0.6)
    for yi, i in zip(y, order):
        ax.text(medape[i] + 0.4, yi, f"{medape[i]:.1f}%  (n={counts[i]})", va="center", color=INK, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(np.asarray(groups)[order])
    ax.set_xlabel("Median absolute percentage error on the test set (%)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(medape) * 1.35)
    _save(fig, path)


def plot_simple_fit(area, price_m, line_area, line_ls, line_gd, title, path):
    """Scatter of area vs price with the LS and GD regression lines."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(area, price_m, s=6, alpha=0.25, color=POINT, label="Test data", linewidths=0)
    ax.plot(line_area, line_ls, color=BLUE, label="Least squares")
    ax.plot(line_area, line_gd, color=ORANGE, linestyle="--", label="Gradient descent")
    ax.set_xlabel("Area (m²)")
    ax.set_ylabel("Price (million EGP)")
    ax.set_ylim(0, np.percentile(price_m, 99.5))
    ax.set_title(title)
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_simple_fit_loglog(log_area, log_price, line_x, line_ls, line_gd, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(log_area, log_price, s=6, alpha=0.25, color=POINT, label="Test data", linewidths=0)
    ax.plot(line_x, line_ls, color=BLUE, label="Least squares")
    ax.plot(line_x, line_gd, color=ORANGE, linestyle="--", label="Gradient descent")
    ax.set_xlabel("log(Area in m²)")
    ax.set_ylabel("log(Price in million EGP)")
    ax.set_title("Simple regression on log scales: log(Price) vs log(Area)")
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_pred_vs_actual(y_m, y_hat_m, title, path):
    fig, ax = plt.subplots(figsize=(5.8, 5.5))
    ax.scatter(y_m, np.clip(y_hat_m, 1e-2, None), s=6, alpha=0.25, color=BLUE, linewidths=0)
    lo, hi = 0.3, max(y_m.max(), y_hat_m.max()) * 1.1
    ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1.2, linestyle="--", label="Perfect prediction (ŷ = y)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual price (million EGP, log scale)")
    ax.set_ylabel("Predicted price (million EGP, log scale)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_residuals(y_hat, residual, xlabel, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_hat, residual, s=6, alpha=0.25, color=BLUE, linewidths=0)
    ax.axhline(0, color=INK_2, linewidth=1.2, linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, path)


def plot_residual_hist(residual, xlabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(residual, bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=INK_2, linewidth=1.2, linestyle="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of listings")
    ax.set_title(title)
    _save(fig, path)


def plot_learning_rates(histories, ls_cost, path):
    """histories: list of (label, cost_history) for the converging runs."""
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (label, hist), c in zip(histories, colors):
        gap = np.asarray(hist) - ls_cost
        # stop each curve once it reaches floating-point precision (gap ~ 1e-16 is just rounding noise)
        below = np.where(gap < 1e-13)[0]
        end = below[0] + 1 if len(below) else len(gap)
        ax.plot(np.arange(end), np.maximum(gap[:end], 1e-13), color=c, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("J(θ) − J(θ_LS)   (gap to optimum, log scale)")
    ax.set_title("Gradient descent: effect of the learning rate α")
    ax.legend(loc="upper right")
    _save(fig, path)


def plot_divergence(hist, alpha, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(len(hist)), hist, color=ORANGE)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training cost J(θ)  (log scale)")
    ax.set_title(f"Gradient descent with α = {alpha}: the cost explodes (divergence)")
    _save(fig, path)


def plot_convergence_to_ls(distances, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(len(distances)), distances, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("‖θ_GD − θ_LS‖  (log scale)")
    ax.set_title("Gradient descent parameters approach the least-squares solution")
    _save(fig, path)


def plot_coefficients(names, theta_ls, theta_gd, xlabel, path):
    y = np.arange(len(names))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(names) + 1.3))
    ax.barh(y - h / 2, theta_ls, height=h, color=BLUE, label="Least squares")
    ax.barh(y + h / 2, theta_gd, height=h, color=ORANGE, label="Gradient descent")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_title("Learned coefficients: least squares vs gradient descent")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_model_comparison(labels, r2_values, mape_values, path, title):
    """Two side-by-side panels (one measure each, never a dual axis)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, vals, ylabel, fmt in [(axes[0], r2_values, "Test R² on log(price) (higher is better)", "{:.3f}"),
                                  (axes[1], mape_values, "Test MAPE % (lower is better)", "{:.1f}")]:
        bars = ax.bar(labels, vals, color=BLUE, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                    color=INK, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(title, color=INK, fontsize=11)
    _save(fig, path)
