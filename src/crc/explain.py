"""SHAP helpers: linear explainer, summary plots and TP/FP/FN waterfalls."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from .plots import DPI  # noqa: E402


def linear_shap(pipeline, step, X_train, X_test):
    """LinearExplainer on the scaled data of an uncalibrated scaler+linear pipeline.

    Returns (explainer, shap_values, X_test_scaled).
    """
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps[step]
    background = scaler.transform(X_train)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.LinearExplainer(model, masker)
    X_test_scaled = scaler.transform(X_test)
    return explainer, explainer.shap_values(X_test_scaled), X_test_scaled


def importance_table(shap_values, feature_names):
    """Mean |SHAP| per feature, descending."""
    return (pd.DataFrame({"feature": feature_names,
                          "shap_mean_abs": np.abs(shap_values).mean(axis=0)})
            .sort_values("shap_mean_abs", ascending=False).reset_index(drop=True))


def summary_plots(shap_values, X, feature_names, name, out_dir, max_display=10):
    """Beeswarm and mean-|SHAP| bar plots."""
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False,
                      max_display=max_display)
    plt.title(f"SHAP Beeswarm - {name}\n(Right = higher tumor probability | "
              "Color = feature value)", fontsize=10)
    plt.tight_layout(); plt.savefig(out_dir / "shap_beeswarm.png", dpi=DPI, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar",
                      show=False, max_display=max_display)
    plt.title(f"SHAP Mean |Value| - {name}", fontsize=11)
    plt.tight_layout(); plt.savefig(out_dir / "shap_bar.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def dependence_grid(X, shap_values, feature_names, features, color, name, path,
                    ncols=3, xlabel_suffix=" (Z-score)"):
    """Scatter of feature value vs SHAP value for the given features."""
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows + 1), squeeze=False)
    axes = axes.flatten()
    for ax, feat in zip(axes, features):
        j = feature_names.index(feat)
        ax.scatter(X[:, j], shap_values[:, j], c=color, cmap="coolwarm",
                   alpha=0.7, edgecolor="k", s=40)
        ax.axhline(0, color="gray", lw=0.6, ls="--")
        ax.set_xlabel(f"{feat}{xlabel_suffix}"); ax.set_ylabel("SHAP value")
        ax.set_title(f"Dependence: {feat}"); ax.grid(alpha=0.3)
    for ax in axes[len(features):]:
        ax.axis("off")
    fig.suptitle(f"SHAP Dependence Plots - {name}", fontsize=12)
    plt.tight_layout(); plt.savefig(path, dpi=DPI, bbox_inches="tight"); plt.close()


def pick_cases(y_true, y_pred, rank_proba, fallback=False):
    """Test positions of the most confident TP, most confident FP and lowest-proba FN.

    With fallback, an empty TP/FP group falls back to the highest-proba positive/negative.
    """
    def extreme(mask, kind):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return None
        sub = rank_proba[idx]
        return int(idx[np.argmax(sub)] if kind == "max" else idx[np.argmin(sub)])

    cases = {
        "TP": extreme((y_true == 1) & (y_pred == 1), "max"),
        "FP": extreme((y_true == 0) & (y_pred == 1), "max"),
        "FN": extreme((y_true == 1) & (y_pred == 0), "min"),
    }
    if fallback:
        if cases["TP"] is None:
            cases["TP"] = extreme(y_true == 1, "max")
        if cases["FP"] is None:
            cases["FP"] = extreme(y_true == 0, "max")
    return cases


CASE_LABELS = {
    "TP": "Correct tumor detection",
    "FP": "False alarm",
    "FN": "Missed tumor (clinical blind spot)",
}


def waterfall(explanation, tag, name, subtitle, path):
    """Single-case waterfall plot."""
    plt.figure(figsize=(10, 6.5))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(f"SHAP Waterfall ({tag}) - {name}\n{CASE_LABELS[tag]} | {subtitle}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=DPI, bbox_inches="tight"); plt.close()
